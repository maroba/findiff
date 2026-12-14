"""
This module contains class for solving Partial Differential Equations (PDE)
with Dirichlet, Neumann and Robin Boundary Conditions.
"""


import numbers
import warnings

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve


class PDE:
    """
    Representation of a partial differential equation.
    """

    def __init__(self, lhs, rhs, bcs):
        """
        Initializes the PDE.

        You need to specify the left hand side (lhs) in terms of derivatives
        as well as the right hand side in terms of an array.

        Parameters
        ----------
        lhs: FinDiff object or combination of FinDiff objects
            the left hand side of the PDE
        rhs: numpy.ndarray
            the right hand side of the PDE
        bcs: BoundaryConditions
            the boundary conditions for the PDE

        """
        self.lhs = lhs
        self.rhs = rhs
        self.bcs = bcs
        self._L = None

    def solve(self, solver=None, **solver_options):
        """
        Solves the PDE.

        Parameters
        ----------
        solver : str, callable, or None
            Which linear solver to use.

            - ``None`` or ``'direct'``: use ``scipy.sparse.linalg.spsolve``
              (default, backward compatible).
            - ``'cg'``: Conjugate Gradient (requires symmetric positive
              definite system). Note that the rows of the boundary
              conditions usually make the system non-symmetric; a
              warning is issued then.
            - ``'gmres'``: Generalized Minimal Residual (general systems).
            - ``'bicgstab'``: BiConjugate Gradient Stabilized (general
              non-symmetric systems).
            - ``'lgmres'``: LGMRES variant of GMRES.
            - ``'minres'``: Minimal Residual (symmetric indefinite systems).
            - A callable with signature ``f(A, b, **kw) -> x`` or
              ``f(A, b, **kw) -> (x, info)``.  If the callable returns a
              2-tuple the second element is treated as a convergence flag
              (0 = success).

        \\*\\*solver_options
            Additional keyword arguments passed to the iterative solver.
            Common options include:

            - ``rtol`` (float): Relative convergence tolerance. The older
              name ``tol`` is translated for the installed SciPy version.
            - ``maxiter`` (int): Maximum number of iterations.
            - ``x0`` (ndarray): Initial guess for the solution.
            - ``preconditioner`` (str or LinearOperator): If ``'ilu'``,
              an incomplete LU preconditioner is built automatically.
              Otherwise pass a ``scipy.sparse.linalg.LinearOperator``
              to use as the preconditioner ``M``.

        Returns
        -------
        out : numpy.ndarray
            Array with the solution of the PDE.

        Raises
        ------
        RuntimeError
            If an iterative solver fails to converge.
        ValueError
            If an unknown solver name is given or if solver_options are
            passed with the direct solver.
        """

        shape = tuple(self.bcs.shape)
        if getattr(self.bcs, "is_time_dependent", False):
            raise ValueError(
                "Time-dependent boundary conditions are only supported by "
                "TimeDependentPDE."
            )
        rhs = np.asarray(self.rhs)
        if rhs.ndim == 0:
            rhs = np.full(shape, rhs)
        elif rhs.shape != shape:
            raise ValueError(
                f"The right hand side has shape {rhs.shape}, but the grid of "
                f"the boundary conditions has shape {shape}."
            )
        if self._L is None:
            self._L = self.lhs.matrix(shape)  # expensive operation, so cache it

        L = sparse.lil_matrix(self._L)
        # Boundary values may require a wider dtype; keep the caller's rhs intact.
        f = np.array(
            rhs, dtype=np.result_type(rhs.dtype, self.bcs.rhs.dtype, float), copy=True
        ).reshape(-1, 1)

        nz = list(self.bcs.row_inds())

        L[nz, :] = self.bcs.lhs[nz, :]
        f[nz] = np.array(self.bcs.rhs[nz].toarray()).reshape(-1, 1)

        L = sparse.csr_matrix(L)

        # Direct solver (default, backward compatible)
        if solver is None or solver == 'direct':
            if solver_options:
                raise ValueError(
                    "solver_options are not supported with the direct solver"
                )
            return spsolve(L, f).reshape(shape)

        # Iterative solvers need f as a 1D array
        f_flat = np.asarray(f).ravel()

        # Handle preconditioner shorthand
        preconditioner = solver_options.pop('preconditioner', None)
        if isinstance(preconditioner, str):
            solver_options['M'] = _make_preconditioner(L, preconditioner)
            if isinstance(solver, str):
                _set_initial_guess(solver_options, f_flat)
        elif preconditioner is not None:
            solver_options['M'] = preconditioner

        if callable(solver):
            result = solver(L, f_flat, **solver_options)
            if isinstance(result, tuple):
                x, info = result
                if info != 0:
                    raise RuntimeError(
                        f"Custom solver did not converge (info={info})"
                    )
            else:
                x = result
            return x.reshape(shape)

        if isinstance(solver, str):
            x = _solve_iteratively(
                solver, self._get_iterative_solver(solver), L, f_flat, solver_options
            )
            return x.reshape(shape)

        raise ValueError(
            f"solver must be None, 'direct', a solver name string, "
            f"or a callable, got {type(solver)}"
        )

    @staticmethod
    def _get_iterative_solver(name):
        """Resolve a solver name to a scipy function.

        Parameters
        ----------
        name : str

        Returns
        -------
        callable
        """
        from scipy.sparse.linalg import (
            cg, gmres, bicgstab, lgmres, minres,
        )
        solvers = {
            'cg': cg,
            'gmres': gmres,
            'bicgstab': bicgstab,
            'lgmres': lgmres,
            'minres': minres,
        }
        if name not in solvers:
            raise ValueError(
                f"Unknown solver '{name}'. "
                f"Supported: {sorted(solvers.keys())}"
            )
        return solvers[name]


def _make_preconditioner(A, name):
    """Builds a preconditioner for the sparse matrix A from its name."""
    if name != 'ilu':
        raise ValueError(
            f"Unknown preconditioner '{name}'. Use 'ilu' or pass a "
            f"scipy.sparse.linalg.LinearOperator."
        )
    from scipy.sparse.linalg import LinearOperator, spilu

    # The rows of the boundary conditions have entries of order one, while
    # the rows of the differential operator scale with a negative power of
    # the grid spacing. On such a badly scaled matrix the incomplete
    # factorization is useless on medium-sized grids and breaks down on
    # finer ones ("Factor is exactly singular"). So scale all rows to unit
    # maximum first: (D A)^-1 D = A^-1.
    A = sparse.csr_matrix(A)
    row_max = np.asarray(abs(A).max(axis=1).todense()).ravel()
    scale = 1.0 / np.where(row_max > 0, row_max, 1.0)
    ilu = spilu(sparse.csc_matrix(sparse.diags(scale) @ A))
    real_factors = A.dtype.kind != "c"

    def apply(v):
        return _solve_factorized(ilu, scale * v, real_factors)

    dtype = None if real_factors else A.dtype
    return LinearOperator(A.shape, matvec=apply, dtype=dtype)


def _set_initial_guess(options, b):
    """Starts the iteration from the preconditioned right hand side.

    The right hand side often vanishes except in the rows of the boundary
    conditions, and these rows are solved exactly in the first iteration.
    Starting from zero, BiCGSTAB then breaks down, because the residual
    becomes orthogonal to the initial one.
    """
    if "x0" not in options:
        options["x0"] = options["M"].matvec(b)


_MAX_RESTARTS = 5
_SYMMETRIC_SOLVERS = ("cg", "minres")


def _is_hermitian(A, rtol=1.0e-10):
    A = sparse.csr_matrix(A)
    asymmetry = abs(A - A.getH())
    return asymmetry.nnz == 0 or asymmetry.max() <= rtol * abs(A).max()


def _solve_iteratively(name, solve_func, A, b, options):
    """Runs a SciPy Krylov solver and turns its status into exceptions."""
    if name in _SYMMETRIC_SOLVERS and not _is_hermitian(A):
        warnings.warn(
            f"Solver '{name}' requires a symmetric matrix, but the matrix of "
            f"this problem is not symmetric (the rows of the boundary "
            f"conditions usually break the symmetry of the operator). The "
            f"result may be wrong. Use 'gmres' or 'bicgstab' instead.",
            RuntimeWarning,
            stacklevel=3,
        )
    options = _translate_tolerance(solve_func, options)
    x0 = options.get("x0")
    residual = np.linalg.norm(b if x0 is None else b - A @ x0)
    for _ in range(_MAX_RESTARTS + 1):
        x, info = solve_func(A, b, **options)
        if info >= 0:
            break
        # A breakdown of the recurrence happens in particular with a very
        # good preconditioner and is cured by restarting from the current
        # iterate. Only do so if that iterate is an improvement: after a
        # divergence the solver must not be trusted any further.
        with np.errstate(all="ignore"):
            new_residual = np.linalg.norm(b - A @ x)
        if not new_residual < residual:
            break
        residual = new_residual
        options = dict(options, x0=x)
    if info > 0:
        raise RuntimeError(
            f"Solver '{name}' did not converge within "
            f"the maximum number of iterations"
        )
    elif info < 0:
        raise RuntimeError(
            f"Solver '{name}' encountered an illegal input "
            f"or breakdown (info={info})"
        )
    return x


def _solve_factorized(factorization, b, real_factors):
    """Solves with a SuperLU factorization, also for real factors and complex b."""
    if real_factors and np.iscomplexobj(b):
        return factorization.solve(b.real.copy()) + 1j * factorization.solve(b.imag.copy())
    return factorization.solve(b)


def _translate_tolerance(solve_func, options):
    """Renames the tolerance keyword to the one the SciPy solver understands.

    SciPy 1.12 renamed ``tol`` to ``rtol`` and later removed ``tol``.
    """
    import inspect

    if "tol" in options and "rtol" in options:
        raise ValueError("Pass only one of `rtol` and `tol`.")
    try:
        params = inspect.signature(solve_func).parameters
    except (TypeError, ValueError):
        return options
    options = dict(options)
    for given, wanted in (("tol", "rtol"), ("rtol", "tol")):
        if given in options and given not in params and wanted in params:
            options[wanted] = options.pop(given)
    return options


class BoundaryConditions:
    """
    Represents boundary conditions for a PDE.

    Supports Dirichlet, Neumann and Robin (mixed) boundary conditions.

    Dirichlet:
        ``bc[index] = value``

    Neumann:
        ``bc[index] = (diff_operator, value)``

    Robin (:math:`\\alpha u + \\beta \\partial u / \\partial n = g`):
        ``bc[index] = (alpha, diff_operator, beta, value)``

    For :class:`~findiff.TimeDependentPDE`, any ``value`` may also be a
    callable ``g(t)`` returning a scalar or an array (of the shape of the
    selected boundary points or of the whole grid), e.g.
    ``bc[0] = lambda t: np.sin(t)``.

    Alternatively, Robin BCs can be specified using the operator-tuple
    form ``bc[index] = (alpha * Identity() + beta * diff_operator, value)``.
    """

    def __init__(self, shape):
        """
        Initializes the BoundaryCondition object.

        The BoundaryCondition objects needs information about the
        grid on which to solve the PDE, specifically the shape
        of the (equidistant) grid.

        Parameters
        ----------
        shape: tuple of ints
            the number of grid points in each dimension

        """

        if isinstance(shape, numbers.Integral):
            shape = (shape,)
        shape = tuple(int(n) for n in shape)
        self.shape = shape
        siz = int(np.prod(shape))
        self.long_indices = np.arange(siz).reshape(shape)
        self.lhs = sparse.lil_matrix((siz, siz))
        self.rhs = sparse.lil_matrix((siz, 1))
        # time-dependent values: list of (flat row indices, callable g(t))
        self._time_dependent = []

    def __setitem__(self, key, value):
        """
        Sets the boundary condition for specific grid points.

        Parameters
        ----------
        key: int, tuple of ints or slices
            where (on what grid points) to apply the boundary condition.
            Specified by the indices (or slices) of the grid point(s).

        value:
            The boundary condition to apply.

            - **Dirichlet**: a scalar or array — ``bc[idx] = g``. An array
              either has the shape of the selected grid points (or can be
              broadcast to it), or the shape of the whole grid, in which
              case the values at the selected points are used.
            - **Neumann**: a 2-tuple ``(diff_op, g)`` — ``bc[idx] = (Diff(0, dx), g)``
            - **Robin**: a 4-tuple ``(alpha, diff_op, beta, g)`` representing
              :math:`\\alpha u + \\beta \\frac{\\partial u}{\\partial n} = g`.

            For time-dependent problems, ``g`` may be a callable ``g(t)``.
        """
        from findiff.operators import Identity

        lng_inds = self.long_indices[key]
        selection_shape = np.shape(lng_inds)
        # Always address the grid points by a flat list of row indices. That
        # works for points, edges, faces and boolean masks alike.
        flat_inds = np.atleast_1d(lng_inds).reshape(-1)
        # a new assignment overrides earlier time-dependent values on these rows
        self._time_dependent = [
            (rows[~np.isin(rows, flat_inds)], func)
            for rows, func in self._time_dependent
        ]
        self._time_dependent = [(r, f) for r, f in self._time_dependent if len(r)]

        if isinstance(value, tuple) and len(value) == 4:
            # Robin BC: (alpha, diff_op, beta, rhs_value)
            alpha, diff_op, beta, rhs_value = value
            robin_op = alpha * Identity() + beta * diff_op
            self._set_lhs_rows(flat_inds, robin_op.matrix(self.shape))
            value = rhs_value
        elif isinstance(value, tuple) and len(value) == 2:
            # Neumann BC: (diff_op, rhs_value)
            op, value = value
            if not hasattr(op, "matrix"):
                raise TypeError(
                    "A boundary condition given as a 2-tuple must be "
                    "(operator, value), got %r as operator." % (op,)
                )
            self._set_lhs_rows(flat_inds, op.matrix(self.shape))
        elif isinstance(value, tuple):
            raise ValueError(
                "A boundary condition must be a value (Dirichlet), a 2-tuple "
                "(operator, value) or a 4-tuple (alpha, operator, beta, value), "
                "got a tuple of length %d. Pass several boundary values as "
                "an array." % len(value)
            )
        else:
            # Dirichlet BC: scalar or array
            self.lhs[flat_inds, :] = 0
            self.lhs[flat_inds, flat_inds] = 1

        if callable(value):
            self._time_dependent.append((flat_inds, value))
            self.rhs[flat_inds, 0] = 0
        else:
            values = self._values_on_selection(value, selection_shape, flat_inds)
            if np.iscomplexobj(values) and self.rhs.dtype.kind != "c":
                self.rhs = self.rhs.astype(complex).tolil()
            self.rhs[flat_inds, 0] = values

    def _set_lhs_rows(self, flat_inds, matrix):
        matrix = sparse.csr_matrix(matrix)
        if matrix.dtype.kind == "c" and self.lhs.dtype.kind != "c":
            self.lhs = self.lhs.astype(complex).tolil()
        self.lhs[flat_inds, :] = matrix[flat_inds, :]

    def _values_on_selection(self, value, selection_shape, flat_inds):
        """Returns one boundary value for each of the selected grid points.

        The value may be a scalar, an array on the whole grid (the selected
        points are picked from it) or an array that can be broadcast to the
        shape of the selection.
        """
        values = np.asarray(value)
        if values.dtype.kind not in "biufc":
            raise TypeError(
                "Boundary values must be numbers or arrays of numbers, got %r."
                % (value,)
            )
        if values.size == 1:
            return np.full(len(flat_inds), values.reshape(-1)[0])
        grid_size = self.long_indices.size
        if values.shape == self.shape or (
            values.size == grid_size and len(flat_inds) != grid_size
        ):
            return values.reshape(-1)[flat_inds]
        try:
            return np.broadcast_to(values, selection_shape).reshape(-1)
        except ValueError:
            raise ValueError(
                f"Boundary values of shape {values.shape} fit neither the "
                f"selected grid points (shape {tuple(selection_shape)}) nor "
                f"the grid (shape {self.shape})."
            ) from None

    def row_inds(self):
        nz_rows, nz_cols = self.lhs.nonzero()
        return nz_rows

    @property
    def is_time_dependent(self):
        """True if any boundary value is a callable of time."""
        return len(self._time_dependent) > 0

    def values_at(self, rows, t):
        """Returns the boundary values for the flat row indices `rows` at time `t`."""
        rows = np.asarray(rows, dtype=int)
        values = np.asarray(self.rhs.tocsr()[rows].toarray()).ravel()
        values = values.astype(np.result_type(values.dtype, float))
        if not self._time_dependent:
            return values
        position = {row: i for i, row in enumerate(rows)}
        for td_rows, func in self._time_dependent:
            g = np.asarray(func(t))
            if g.dtype.kind not in "biufc":
                raise TypeError(
                    "Time-dependent boundary values must be numbers or arrays "
                    f"of numbers, got {g.dtype}."
                )
            if np.iscomplexobj(g) and not np.iscomplexobj(values):
                values = values.astype(complex)
            if g.size == 1:
                g = np.full(len(td_rows), g.reshape(-1)[0])
            elif g.size == len(td_rows):
                g = g.reshape(-1)
            elif g.shape == tuple(self.shape):
                g = g.reshape(-1)[td_rows]
            else:
                raise ValueError(
                    f"Time-dependent boundary value returned shape {g.shape}, "
                    f"expected a scalar, {len(td_rows)} values or the grid shape "
                    f"{tuple(self.shape)}."
                )
            for row, v in zip(td_rows, g):
                if row in position:
                    values[position[row]] = v
        return values
