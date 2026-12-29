"""
This module contains class for solving Partial Differential Equations (PDE)
with Dirichlet, Neumann and Robin Boundary Conditions.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, Union, overload

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from findiff.cells import CellBoundaryConditions
    from findiff.operators import Expression
    from findiff.systems import BlockOperator

    Shape = Union[int, Sequence[int]]


_Solution = TypeVar("_Solution")


class PDE(Generic[_Solution]):
    """
    Representation of a partial differential equation.
    """

    @overload
    def __init__(
        self: PDE[np.ndarray],
        lhs: Expression,
        rhs: ArrayLike,
        bcs: BoundaryConditions | CellBoundaryConditions,
    ) -> None: ...

    @overload
    def __init__(
        self: PDE[tuple[np.ndarray, ...]],
        lhs: BlockOperator,
        rhs: Sequence[ArrayLike],
        bcs: Sequence[BoundaryConditions | None],
    ) -> None: ...

    def __init__(self, lhs: Any, rhs: Any, bcs: Any) -> None:
        """
        Initializes the PDE.

        You need to specify the left hand side (lhs) in terms of derivatives
        as well as the right hand side in terms of an array.

        Parameters
        ----------
        lhs: FinDiff object or combination of FinDiff objects
            the left hand side of the PDE, or a
            :class:`~findiff.BlockOperator` for a system of equations in
            several fields
        rhs: numpy.ndarray
            the right hand side of the PDE; for a system, one array (or
            number) per equation
        bcs: BoundaryConditions
            the boundary conditions for the PDE; for a system, one
            BoundaryConditions (or None) per field

        For a system, :meth:`solve` returns a tuple with one array per
        field. The boundary conditions of field *i* replace the rows of
        equation *i* at their points, so equation *i* must live on the
        points of field *i*.

        .. versionchanged:: 0.17.0
            Systems of equations with a :class:`~findiff.BlockOperator`.
        """
        self.lhs = lhs
        self.rhs = rhs
        self.bcs = bcs
        self._L = None
        self._L_state = None

    def __repr__(self):
        if isinstance(self.bcs, (list, tuple)):
            shapes = [None if bc is None else tuple(bc.shape) for bc in self.bcs]
            return "PDE(%s, grid shapes %r)" % (self.lhs, shapes)
        return "PDE(%s, grid shape %r)" % (self.lhs, tuple(self.bcs.shape))

    def solve(
        self,
        solver: str | Callable | None = None,
        *,
        pin: tuple[Any, ...] | list[tuple[Any, ...]] | None = None,
        matrix_free: bool = False,
        correct: int | None = None,
        **solver_options: Any,
    ) -> _Solution:
        """
        Solves the PDE.

        Parameters
        ----------
        solver : str, callable, or None
            Which linear solver to use.

            - ``None`` or ``'direct'``: sparse LU factorization
              (``scipy.sparse.linalg.splu``, the default).
            - ``'cg'``: Conjugate Gradient (requires symmetric positive
              definite system). Note that the rows of the boundary
              conditions usually make the system non-symmetric; a
              warning is issued then.
            - ``'gmres'``: Generalized Minimal Residual (general systems).
            - ``'bicgstab'``: BiConjugate Gradient Stabilized (general
              non-symmetric systems).
            - ``'lgmres'``: LGMRES variant of GMRES.
            - ``'minres'``: Minimal Residual (symmetric indefinite systems).
            - ``'multigrid'``: geometric multigrid cycles (see
              :class:`~findiff.Multigrid`), for elliptic problems such as
              the Poisson equation; its cost grows linearly with the number
              of grid points. Takes ``rtol``, ``maxiter``, ``x0`` and the
              options of :class:`~findiff.Multigrid` (``smoother``,
              ``presmooth``, ``postsmooth``, ``omega``, ``cycle``,
              ``coarsest``). For operators of accuracy orders above 2,
              whose one-sided boundary stencils the smoothers cannot
              smooth, the cycles are built from the operator of order 2
              and precondition GMRES for the system of the given order.
            - ``'fft'``: the fast Fourier and sine transforms (see
              :class:`~findiff.FastPoisson`), for operators with constant
              coefficients on equidistant grids that are periodic or have
              Dirichlet conditions on whole faces, with stencils of width 3
              along the axes with Dirichlet conditions (``acc=2``). Exact up
              to rounding errors, with :math:`O(N \\log N)` operations; a
              ``ValueError`` explains why another operator is not suited.
            - A callable with signature ``f(A, b, **kw) -> x`` or
              ``f(A, b, **kw) -> (x, info)``.  If the callable returns a
              2-tuple the second element is treated as a convergence flag
              (0 = success).

        pin : tuple or list of tuples, optional
            Fixes the value of the solution at one point, for problems whose
            solution is only determined up to a constant, such as the
            pressure of incompressible flow or the Poisson equation with
            Neumann conditions on the whole boundary. Give
            ``(index, value)`` for a single PDE and ``(field, index, value)``
            for a system, where ``field`` is the number of the field and
            ``index`` the grid index of the point (an int on a 1D grid, a
            tuple otherwise). The condition replaces the equation of that
            point, which is redundant in such problems; the point must not
            carry a boundary condition. A list of such tuples pins several
            points.
        matrix_free : bool
            If True, the iterative solver applies the operator directly
            instead of its matrix, which is never assembled (see
            :meth:`~findiff.operators.Expression.aslinearoperator`); the
            rows of the boundary conditions are kept as a sparse matrix.
            Needs an iterative solver (``'gmres'``, ``'bicgstab'``, ...) and
            no preconditioner other than a ``LinearOperator``. Saves the
            memory of the matrix on very large grids; each iteration costs
            about as much as an application of the operator.

            .. versionadded:: 0.17.0
        correct : int, optional
            Defect correction to the accuracy order ``correct``: the system
            is solved with the operator as given, of accuracy order
            :math:`p`, and the solution is corrected with the residual of
            the operator of order ``correct`` (each derivative of the
            expression at that order), :math:`u \\leftarrow u + A_p^{-1}(f -
            A_q u)`. This one correction raises the order of the solution
            from :math:`p` to :math:`\\min(q, p + 2)`, from 2 to 4 and
            from 4 to 6, so ``correct=p + 2`` is the choice; a higher
            ``correct`` gains no more. The limit comes from the one-sided
            stencils next to a boundary, where the error of the first
            solution is not smooth. On a grid that is periodic along all
            axes, the order is :math:`\\min(q, 2p)`. The system of order
            :math:`p`, which is sparser and easier to solve, is factorized
            once with the direct solver and used twice; the matrix of order
            :math:`q` is only multiplied with. Boundary conditions keep their
            own order.

            .. versionadded:: 0.17.0

        \\*\\*solver_options
            Additional keyword arguments passed to the iterative solver.
            Common options include:

            - ``rtol`` (float): Relative convergence tolerance. The older
              name ``tol`` is translated for the installed SciPy version.
            - ``maxiter`` (int): Maximum number of iterations.
            - ``x0`` (ndarray): Initial guess for the solution, with the
              shape of the grid (e.g. an earlier result of ``solve``) or
              flattened.
            - ``preconditioner`` (str or LinearOperator): If ``'ilu'``,
              an incomplete LU preconditioner is built automatically; if
              ``'multigrid'``, one multigrid V-cycle (built from the
              operator of order 2 if that of the problem has a higher one);
              if ``'fft'``, the fast solver for the operator with the
              coefficients averaged over the grid (for variable coefficients,
              higher orders or other boundary conditions).
              Otherwise pass a ``scipy.sparse.linalg.LinearOperator``
              to use as the preconditioner ``M``. ``'cg'`` and ``'minres'``
              need a symmetric preconditioner, which ``'ilu'`` is not.

        Returns
        -------
        out : numpy.ndarray
            Array with the solution of the PDE; for a system, a tuple with
            one array per field. Multigrid is not available for systems.

        Raises
        ------
        RuntimeError
            If an iterative solver fails to converge.
        ValueError
            If an unknown solver name is given or if solver_options are
            passed with the direct solver.

        Warns
        -----
        RuntimeWarning
            If the linear system is singular or nearly singular, i.e. the
            problem has no unique solution, typically because boundary
            conditions are missing (direct solver only).
        """

        from findiff.systems import BlockOperator

        if correct is not None and matrix_free:
            raise ValueError(
                "correct is not available with matrix_free=True; solve with the "
                "matrix, or with an operator of the higher order directly."
            )
        if isinstance(self.lhs, BlockOperator):
            if correct is not None:
                raise ValueError("correct is not available for systems of PDEs.")
            from findiff.cells import _reject_cell_conditions

            _reject_cell_conditions(self.bcs, "A system of PDEs (BlockOperator)")
            if matrix_free:
                raise ValueError(
                    "matrix_free is not available for systems of PDEs; the "
                    "matrix of a BlockOperator is assembled block by block."
                )
            return self._solve_system(solver, pin, solver_options)  # type: ignore[return-value]

        from findiff.cells import CellBoundaryConditions

        if isinstance(self.bcs, CellBoundaryConditions):
            return self._solve_cells(  # type: ignore[return-value]
                solver, pin, matrix_free, correct, solver_options
            )

        shape = tuple(self.bcs.shape)
        if getattr(self.bcs, "is_time_dependent", False):
            raise ValueError(
                "Time-dependent boundary conditions are only supported by "
                "TimeDependentPDE."
            )
        _check_linear(self.lhs)
        rhs = np.asarray(self.rhs)
        if rhs.ndim == 0:
            rhs = np.full(shape, rhs)
        elif rhs.shape != shape:
            raise ValueError(
                f"The right hand side has shape {rhs.shape}, but the grid of "
                f"the boundary conditions has shape {shape}."
            )
        if matrix_free:
            return _solve_matrix_free(  # type: ignore[return-value]
                self.lhs, rhs, self.bcs, shape, solver, pin, solver_options
            )
        state = _operator_state(self.lhs)
        if (
            self._L is None
            or getattr(self, "_L_shape", None) != shape
            or not _same_state(self._L_state, state)
        ):
            self._L = self.lhs._square_matrix(shape, "A PDE")
            self._L_shape = shape
            self._L_state = state

        # Boundary values may require a wider dtype; keep the caller's rhs intact.
        f_flat = np.array(
            rhs, dtype=np.result_type(rhs.dtype, self.bcs.rhs.dtype, float), copy=True
        ).reshape(-1)

        # Replace the rows of the boundary points by the boundary conditions.
        rows = np.asarray(self.bcs.row_inds(), dtype=int)
        L = _with_boundary_rows(self._L, self.bcs.lhs, rows)
        if len(rows):
            f_flat[rows] = np.asarray(self.bcs.rhs.tocsr()[rows].toarray()).reshape(-1)
        high = None
        if correct is not None:
            high = _higher_order_operator(self.lhs, correct)
            high = _with_boundary_rows(
                high._square_matrix(shape, "A PDE"), self.bcs.lhs, rows
            )
        if solver == "fft":
            if high is None:
                return _solve_with_fft(  # type: ignore[return-value]
                    L, f_flat, shape, rows, pin, solver_options
                )
            if pin is not None:
                raise ValueError(
                    "pin is not available with solver='fft' and correct; a "
                    "periodic problem needs no correction, since the FFT solver "
                    "takes any accuracy order on periodic axes."
                )
            x = _defect_correction(
                high,
                f_flat,
                lambda b, first: _solve_with_fft(
                    L, b, shape, rows, None, dict(solver_options)
                ).reshape(-1),
            )
            return x.reshape(shape)  # type: ignore[return-value]
        pinned = None
        if pin is not None:
            if high is not None:
                high, _ = _apply_pins(
                    high, f_flat.copy(), pin, [shape], [0], rows, False
                )
            L, f_flat = _apply_pins(L, f_flat, pin, [shape], [0], rows, False)
            pinned = _pin_rows(pin, [shape], [0], rows, False)[0]

        if solver_options.get("x0") is not None:
            x0 = np.asarray(solver_options["x0"])
            if x0.shape not in (shape, f_flat.shape):
                raise ValueError(
                    f"The initial guess x0 has shape {x0.shape}, but the grid "
                    f"has shape {shape}."
                )
            solver_options["x0"] = x0.reshape(-1)

        def approximation(A):
            return _second_order_matrix(self.lhs, self.bcs, shape, rows, A, pinned)

        def singular_message(condition):
            return _singular_system_message(condition, L, self.lhs, self.bcs)

        if high is not None:
            if solver is None or solver == "direct":
                if solver_options:
                    raise ValueError(
                        "solver_options are not supported with the direct solver"
                    )
                solve_low, condition = _direct_solver(L)
                if condition is not None:
                    warnings.warn(
                        singular_message(condition), RuntimeWarning, stacklevel=2
                    )

                def low_order(b, first):
                    return solve_low(b)

            else:

                def low_order(b, first):
                    options = dict(solver_options)
                    if not first:
                        options.pop("x0", None)
                    return _solve_linear_system(
                        L,
                        b,
                        solver,
                        options,
                        singular_message=singular_message,
                        shape=shape,
                        rows=rows,
                        approximation=approximation,
                        stacklevel=4,
                        pinned=pinned,
                    )

            x = _defect_correction(high, f_flat, low_order)
            return x.reshape(shape)  # type: ignore[return-value]

        x = _solve_linear_system(
            L,
            f_flat,
            solver,
            solver_options,
            singular_message=singular_message,
            shape=shape,
            rows=rows,
            approximation=approximation,
            pinned=pinned,
        )
        return x.reshape(shape)  # type: ignore[return-value]

    def _solve_cells(self, solver, pin, matrix_free, correct, solver_options):
        """Solves a PDE on a cell-centered grid with conditions on the faces
        (CellBoundaryConditions): the ghost cells are eliminated, and the
        equation holds in every cell."""
        if matrix_free or correct is not None:
            raise ValueError(
                "matrix_free and correct are not available with CellBoundaryConditions."
            )
        if solver in ("fft", "multigrid") or solver_options.get("preconditioner") in (
            "fft",
            "multigrid",
        ):
            raise ValueError(
                "The FFT and multigrid solvers are built for grids of nodes; with "
                "CellBoundaryConditions, use the direct solver or an iterative "
                "solver (with the 'ilu' preconditioner)."
            )
        bcs = self.bcs
        shape = tuple(bcs.shape)
        _check_linear(self.lhs)
        rhs = np.asarray(self.rhs)
        if rhs.ndim == 0:
            rhs = np.full(shape, rhs)
        elif rhs.shape != shape:
            raise ValueError(
                f"The right hand side has shape {rhs.shape}, but the grid of the "
                f"boundary conditions has shape {shape}."
            )
        A, offset = bcs.matrix(self.lhs)
        f_flat = np.array(
            rhs, dtype=np.result_type(rhs.dtype, offset.dtype, float), copy=True
        ).reshape(-1)
        f_flat -= offset
        rows = np.zeros(0, dtype=int)
        if pin is not None:
            A, f_flat = _apply_pins(A, f_flat, pin, [shape], [0], rows, False)
        if solver_options.get("x0") is not None:
            x0 = np.asarray(solver_options["x0"])
            if x0.shape not in (shape, f_flat.shape):
                raise ValueError(
                    f"The initial guess x0 has shape {x0.shape}, but the grid "
                    f"has shape {shape}."
                )
            solver_options["x0"] = x0.reshape(-1)

        def singular_message(condition):
            size = (
                "nearly singular (estimated condition number %.0e)" % condition
                if np.isfinite(condition)
                else "singular"
            )
            return (
                "The linear system of this PDE is %s, so its solution is not "
                "unique and the result is not reliable. Each non-periodic axis "
                "needs conditions on both faces. With Neumann conditions on all "
                "faces, the solution is determined up to a constant only; fix "
                "it with pin=(index, value)." % size
            )

        x = _solve_linear_system(
            A, f_flat, solver, solver_options, singular_message, shape=shape, rows=rows
        )
        return x.reshape(shape)

    def _solve_system(self, solver, pin, solver_options):
        """Solves a system of PDEs with a BlockOperator on the left hand side;
        returns one array per field."""
        from findiff.systems import _system_parts

        L, f_flat, shapes, offsets, rows = _system_parts(self.lhs, self.rhs, self.bcs)
        if pin is not None:
            L, f_flat = _apply_pins(L, f_flat, pin, shapes, offsets, rows, True)
        if solver == "multigrid" or solver_options.get("preconditioner") == "multigrid":
            raise ValueError(
                "Multigrid is not available for systems of PDEs; use the direct "
                "solver, an iterative solver or the 'ilu' preconditioner."
            )
        if solver == "fft" or solver_options.get("preconditioner") == "fft":
            raise ValueError(
                "The FFT solver is not available for systems of PDEs; use the "
                "direct solver, or an iterative solver with the 'ilu' "
                "preconditioner."
            )
        x0 = solver_options.get("x0")
        if x0 is not None:
            if isinstance(x0, (list, tuple)):
                if len(x0) != len(shapes):
                    raise ValueError(
                        "The initial guess x0 has %d fields, but the system has %d."
                        % (len(x0), len(shapes))
                    )
                x0 = np.concatenate([np.asarray(part).reshape(-1) for part in x0])
            x0 = np.asarray(x0).reshape(-1)
            if x0.shape != f_flat.shape:
                raise ValueError(
                    "The initial guess x0 has %d values, but the system has %d "
                    "unknowns." % (x0.size, f_flat.size)
                )
            solver_options["x0"] = x0
        x = _solve_linear_system(
            L,
            f_flat,
            solver,
            solver_options,
            singular_message=lambda condition: _singular_system_message(
                condition, L, None, None
            ),
            stacklevel=4,
        )
        return tuple(
            x[start:stop].reshape(shape)
            for shape, start, stop in zip(shapes, offsets[:-1], offsets[1:])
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
            bicgstab,
            cg,
            gmres,
            lgmres,
            minres,
        )

        solvers = {
            "cg": cg,
            "gmres": gmres,
            "bicgstab": bicgstab,
            "lgmres": lgmres,
            "minres": minres,
        }
        if name not in solvers:
            raise ValueError(
                f"Unknown solver '{name}'. Supported: {sorted(solvers.keys())}"
            )
        return solvers[name]


def _solve_linear_system(
    L,
    f_flat,
    solver,
    solver_options,
    singular_message,
    shape=None,
    rows=None,
    approximation=None,
    stacklevel=3,
    pinned=None,
):
    """Solves L x = f with the given solver (see PDE.solve). `rows` are the
    rows of the boundary conditions and `pinned` those of pinned points."""
    # for multigrid, a pinned point is a point with a Dirichlet condition
    fixed = rows
    if pinned is not None and len(pinned) and rows is not None:
        fixed = np.union1d(np.asarray(rows, dtype=int), pinned)
    # Direct solver (default, backward compatible)
    if solver is None or solver == "direct":
        if solver_options:
            raise ValueError("solver_options are not supported with the direct solver")
        x, condition = _solve_directly(L, f_flat)
        if condition is not None:
            warnings.warn(
                singular_message(condition), RuntimeWarning, stacklevel=stacklevel
            )
        return x

    if solver == "multigrid":
        from findiff.multigrid import _build

        options = dict(solver_options)
        if "tol" in options:
            if "rtol" in options:
                raise ValueError("Pass only one of `rtol` and `tol`.")
            options["rtol"] = options.pop("tol")
        known = ("rtol", "maxiter", "x0")
        multigrid = _build(
            L,
            shape,
            fixed,
            {k: v for k, v in options.items() if k not in known},
            approximation,
        )
        return multigrid.solve(
            f_flat,
            x0=options.get("x0"),
            rtol=options.get("rtol", 1e-8),
            maxiter=options.get("maxiter"),
        )

    # Handle preconditioner shorthand
    preconditioner = solver_options.pop("preconditioner", None)
    if isinstance(preconditioner, str):
        solver_options["M"] = _make_preconditioner(
            L,
            preconditioner,
            shape=shape,
            rows=fixed if preconditioner == "multigrid" else rows,
            approximation=approximation,
        )
        if isinstance(solver, str):
            _set_initial_guess(solver_options, f_flat)
    elif preconditioner is not None:
        solver_options["M"] = preconditioner

    if callable(solver):
        result = solver(L, f_flat, **solver_options)
        if isinstance(result, tuple):
            x, info = result
            if info != 0:
                raise RuntimeError(f"Custom solver did not converge (info={info})")
        else:
            x = result
        return np.asarray(x)

    if isinstance(solver, str):
        return _solve_iteratively(
            solver, PDE._get_iterative_solver(solver), L, f_flat, solver_options
        )

    raise ValueError(
        f"solver must be None, 'direct', a solver name string, "
        f"or a callable, got {type(solver)}"
    )


def _solve_matrix_free(lhs, rhs, bcs, shape, solver, pin, solver_options):
    """PDE.solve(matrix_free=True): a Krylov solver with the operator
    applied directly."""
    from scipy.sparse.linalg import LinearOperator

    from findiff.matrix_free import _Adjoint

    if solver is None or solver in ("direct", "multigrid", "fft"):
        raise ValueError(
            "matrix_free=True needs an iterative solver such as 'gmres', "
            "'bicgstab' or 'cg' (or a callable), got %r." % (solver,)
        )
    preconditioner = solver_options.get("preconditioner")
    if isinstance(preconditioner, str):
        raise ValueError(
            "The preconditioner %r is built from the matrix, which "
            "matrix_free=True does not assemble; pass a "
            "scipy.sparse.linalg.LinearOperator instead." % (preconditioner,)
        )
    out = lhs.output_shape(shape)
    if out != shape:
        raise ValueError(
            "A PDE needs an operator that returns an array of the same shape as "
            "its input, but this operator maps arrays of shape %r to shape %r."
            % (shape, out)
        )
    size = int(np.prod(shape))
    rows = np.asarray(bcs.row_inds(), dtype=int)
    constraints = sparse.csr_matrix(bcs.lhs)[rows]
    values = list(np.asarray(bcs.rhs.tocsr()[rows].toarray()).reshape(-1))
    if pin is not None:
        pinned, pin_values = _pin_rows(pin, [shape], [0], rows, False)
        constraints = sparse.vstack(
            [
                constraints,
                sparse.csr_matrix(
                    (np.ones(len(pinned)), (np.arange(len(pinned)), pinned)),
                    shape=(len(pinned), size),
                ),
            ],
            format="csr",
        )
        rows = np.concatenate([rows, pinned])
        values += list(pin_values)
    adjoint = _Adjoint(lhs)
    # Without a preconditioner, the rows of the boundary conditions are
    # scaled to the size of the diagonal of the operator, here at the middle
    # of the grid, as an unscaled condition next to a second derivative of
    # order 1/h^2 slows down the Krylov solvers a lot. The solution is the
    # same. A preconditioner gets the rows as they are.
    delta = np.zeros(shape)
    middle = tuple(n // 2 for n in shape)
    delta[middle] = 1
    scale = np.ones(len(rows))
    if preconditioner is None and len(rows):
        diagonal = abs(np.asarray(lhs(delta))[middle]) or 1.0
        row_max = np.asarray(abs(constraints).max(axis=1).todense()).reshape(-1)
        scale = diagonal / np.where(row_max > 0, row_max, 1.0)
        constraints = sparse.csr_matrix(sparse.diags(scale) @ constraints)
    dtype = np.result_type(np.asarray(lhs(delta)).dtype, rhs.dtype, *values, float)
    f_flat = np.array(rhs, dtype=dtype, copy=True).reshape(-1)
    f_flat[rows] = scale * np.asarray(values, dtype=dtype)
    dtype = np.result_type(f_flat.dtype, constraints.dtype)
    constraints_h = sparse.csr_matrix(constraints.conj().T)

    def matvec(v):
        v = np.reshape(v, -1)
        result = np.asarray(lhs(v.reshape(shape)), dtype=dtype).reshape(-1)
        result[rows] = constraints @ v
        return result

    def rmatvec(w):
        w = np.asarray(np.reshape(w, -1), dtype=dtype)
        interior = w.copy()
        interior[rows] = 0
        return (
            np.asarray(adjoint(interior.reshape(shape))).reshape(-1)
            + constraints_h @ (w[rows])
        )

    A = LinearOperator((size, size), matvec=matvec, rmatvec=rmatvec, dtype=dtype)
    options = dict(solver_options)
    if options.get("x0") is not None:
        x0 = np.asarray(options["x0"])
        if x0.shape not in (shape, (size,)):
            raise ValueError(
                f"The initial guess x0 has shape {x0.shape}, but the grid "
                f"has shape {shape}."
            )
        options["x0"] = x0.reshape(-1)
    x = _solve_linear_system(A, f_flat, solver, options, singular_message=None)
    return x.reshape(shape)


def _solve_with_fft(L, f_flat, shape, rows, pin, solver_options):
    """PDE.solve(solver='fft')."""
    from findiff.fast_poisson import _fft_solve

    if solver_options:
        raise ValueError(
            "solver='fft' solves the system directly and takes no options, got %s."
            % ", ".join(sorted(solver_options))
        )
    solver, x = _fft_solve(L, f_flat, shape, rows, stacklevel=4)
    if pin is not None:
        spectral = solver.spectral
        constant = (
            all(kind == "periodic" for kind in solver.kinds)
            and spectral.zero.sum() == 1
            and spectral.zero.flat[0]
        )
        if not constant:
            raise ValueError(
                "With solver='fft', pin fixes the constant of a periodic problem "
                "that is determined up to a constant only; this problem is not of "
                "that kind."
            )
        pins = pin if isinstance(pin, list) else [pin]
        if len(pins) != 1 or not isinstance(pins[0], tuple) or len(pins[0]) != 2:
            raise ValueError(
                "With solver='fft', pin must be a single tuple (index, value), got "
                "%r." % (pin,)
            )
        index, value = pins[0]
        try:
            current = x.reshape(shape)[index]
        except (IndexError, TypeError):
            raise ValueError(
                "The pinned point %r is not a point of the grid of shape %r."
                % (index, shape)
            ) from None
        if np.ndim(current) != 0:
            raise ValueError(
                "The pinned point %r is not a single point of the grid." % (index,)
            )
        x = x + (value - current)
    return x.reshape(shape)


def _apply_pins(L, f_flat, pin, shapes, offsets, bc_rows, system):
    """Replaces the equations of the pinned points by the conditions that
    fix their values."""
    rows_arr, values = _pin_rows(pin, shapes, offsets, bc_rows, system)
    pinned = sparse.csr_matrix(
        (np.ones(len(rows_arr)), (rows_arr, rows_arr)), shape=L.shape
    )
    L = _with_boundary_rows(L, pinned, rows_arr)
    f_flat = f_flat.astype(np.result_type(f_flat.dtype, *values), copy=True)
    f_flat[rows_arr] = values
    return L, f_flat


def _pin_rows(pin, shapes, offsets, bc_rows, system):
    """The rows of the pinned points and their values."""
    pins = pin if isinstance(pin, list) else [pin]
    size = 3 if system else 2
    example = "(field, index, value)" if system else "(index, value)"
    bc_rows = set(np.asarray(bc_rows, dtype=int).tolist())
    rows, values = [], []
    for entry in pins:
        if not isinstance(entry, tuple) or len(entry) != size:
            raise ValueError(
                "pin must be a tuple %s or a list of such tuples, got %r."
                % (example, entry)
            )
        if system:
            field, index, value = entry
            if not isinstance(field, numbers.Integral) or not (
                0 <= field < len(shapes)
            ):
                raise ValueError(
                    "pin names field %r, but the system has the fields 0 to %d."
                    % (field, len(shapes) - 1)
                )
        else:
            field = 0
            index, value = entry
        shape = shapes[field]
        index = (index,) if isinstance(index, numbers.Integral) else tuple(index)
        try:
            if len(index) != len(shape):
                raise ValueError
            point = tuple(int(i) + n if i < 0 else int(i) for i, n in zip(index, shape))
            flat = int(np.ravel_multi_index(point, shape))
        except (TypeError, ValueError):
            raise ValueError(
                "pin gives the index %r, which is not a point of the grid of "
                "shape %r." % (index, shape)
            ) from None
        row = int(offsets[field]) + flat
        if row in bc_rows:
            raise ValueError(
                "The pinned point %r has a boundary condition. Pin a point "
                "whose equation is redundant, usually one inside the domain." % (index,)
            )
        rows.append(row)
        values.append(value)
    return np.array(rows, dtype=int), values


def _check_linear(lhs):
    from findiff.nonlinear import _is_linear_operator
    from findiff.operators import Expression

    if _is_linear_operator(lhs):
        return
    raise TypeError(
        "PDE solves linear problems, but the left hand side %s is not a linear "
        "findiff operator. For nonlinear problems use NonlinearPDE, which "
        "solves them with Newton's method."
        % (type(lhs).__name__ if not isinstance(lhs, Expression) else lhs,)
    )


# A factorization whose smallest pivot is below this fraction of the largest
# one is examined more closely, and a matrix with a condition number above
# the limit is reported as singular. Well-posed problems stay far away from
# both: the pivot ratio of a fourth derivative on 5000 points is 3e-5 and
# its condition number 3e13, while missing boundary conditions give pivot
# ratios below 1e-13 and condition numbers above 1e17.
_SUSPICIOUS_PIVOT_RATIO = 1.0e-10
_SINGULAR_CONDITION = 1.0e15


def _solve_directly(A, b):
    """Solves A x = b with a sparse LU factorization.

    Returns the solution and ``None``, or, if the matrix is singular to
    working precision, the solution (which is not reliable then) and the
    estimated condition number.
    """
    solve, condition = _direct_solver(A)
    return solve(b), condition


def _direct_solver(A):
    """A function that solves A x = b with the sparse LU factorization of A,
    and ``None`` or, if A is singular to working precision, the estimated
    condition number."""
    from scipy.sparse.linalg import LinearOperator, onenormest, splu

    A = sparse.csr_matrix(A)
    # Scale the rows to unit maximum, so that the size of the pivots and the
    # condition number do not depend on the grid spacing: (D A) x = D b.
    row_max = np.asarray(abs(A).max(axis=1).todense()).ravel()
    scale = 1.0 / np.where(row_max > 0, row_max, 1.0)
    scaled = sparse.csc_matrix(sparse.diags(scale) @ A)
    real_factors = scaled.dtype.kind != "c"
    try:
        lu = splu(scaled)
    except RuntimeError:  # exactly singular

        def solve_singular(b):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MatrixRankWarning)
                return np.asarray(spsolve(A, b))

        return solve_singular, np.inf

    def solve(b):
        return _solve_factorized(lu, scale * b, real_factors)

    pivots = np.abs(lu.U.diagonal())
    largest = pivots.max()
    if largest > 0 and pivots.min() >= _SUSPICIOUS_PIVOT_RATIO * largest:
        return solve, None
    inverse = LinearOperator(
        scaled.shape,
        matvec=lu.solve,
        rmatvec=lambda v: lu.solve(v, "H"),
        dtype=scaled.dtype,
    )
    with np.errstate(all="ignore"):
        condition = abs(scaled).sum(axis=0).max() * onenormest(inverse)
    if not condition < _SINGULAR_CONDITION:
        return solve, condition
    return solve, None


def _singular_system_message(condition, A, operator, bcs):
    """Explains a singular system, naming the most likely cause."""
    if np.isfinite(condition):
        size = "nearly singular (estimated condition number %.0e)" % condition
    else:
        size = "singular"
    message = (
        "The linear system of this PDE is %s, so its solution is not unique "
        "and the result is not reliable. " % size
    )
    if operator is None:
        return message + (
            "Check the equations and the boundary conditions of each field; a "
            "field that only appears with derivatives needs its value fixed at "
            "one grid point."
        )
    missing, total = _unconstrained_boundary_points(operator, bcs)
    if missing:
        return message + (
            "%d of the %d grid points on the boundary %s no boundary "
            "condition." % (missing, total, "has" if missing == 1 else "have")
        )
    ones = np.ones(A.shape[1])
    if abs(A @ ones).max() <= 1.0e-8 * abs(A).max():
        return message + (
            "The equation and the boundary conditions only contain "
            "derivatives, so the solution is only determined up to a "
            "constant. Fix the value at one grid point."
        )
    return message + "Check the equation and the boundary conditions."


def _unconstrained_boundary_points(operator, bcs):
    """Counts the boundary points without boundary condition.

    Only the boundaries along axes with a non-periodic derivative count.
    Returns the number of such points without condition and their total.
    """
    shape = tuple(bcs.shape)
    on_boundary = np.zeros(shape, dtype=bool)
    for axis in _nonperiodic_axes(operator):
        if axis < len(shape):
            index = [slice(None)] * len(shape)
            for end in (0, -1):
                index[axis] = end
                on_boundary[tuple(index)] = True
    constrained = np.zeros(on_boundary.size, dtype=bool)
    constrained[np.asarray(bcs.row_inds(), dtype=int)] = True
    boundary = on_boundary.reshape(-1)
    return int(np.count_nonzero(boundary & ~constrained)), int(
        np.count_nonzero(boundary)
    )


def _nonperiodic_axes(expr):
    """The axes along which the expression has a non-periodic derivative."""
    from findiff.operators import Diff

    axes = set()
    if isinstance(expr, Diff):
        grid_axis = expr.axis
        if grid_axis is None or not getattr(grid_axis, "periodic", False):
            axes.add(expr.dim)
    for child in getattr(expr, "children", []):
        axes |= _nonperiodic_axes(child)
    return axes


def _with_boundary_rows(L, bc_lhs, rows):
    """The matrix L with the rows `rows` replaced by those of the boundary
    conditions. This is done with sparse masks, which is much faster than
    assigning rows of a matrix in LIL format."""
    keep = np.ones(L.shape[0])
    keep[rows] = 0
    return sparse.csr_matrix(
        sparse.diags(keep) @ sparse.csr_matrix(L)
        + sparse.diags(1 - keep) @ sparse.csr_matrix(bc_lhs)
    )


def _second_order_operator(lhs):
    """A copy of the operator with accuracy order 2, or None if it cannot be
    made."""
    import copy

    try:
        low = copy.deepcopy(lhs)
        low.set_accuracy(2)
    except Exception:
        # operators that do not take an accuracy order, such as compact
        # schemes; then there is no approximation, and the error about the
        # matrix stands
        return None
    return low


def _higher_order_operator(lhs, acc):
    """A copy of the operator with all derivatives at the accuracy order
    `acc`."""
    import copy

    if isinstance(acc, bool) or not isinstance(acc, numbers.Integral):
        raise ValueError(f"correct must be an even accuracy order, got {acc!r}.")
    leaves = lhs._diff_leaves()
    if not leaves:
        raise ValueError(
            "correct needs an operator with derivatives (Diff), whose accuracy "
            f"order can be raised; {lhs} has none."
        )
    if any(leaf.scheme is not None for leaf in leaves):
        raise ValueError(
            "correct is not available for compact schemes, whose order is set by "
            "the scheme; use a compact scheme of higher order instead."
        )
    high = max(leaf.acc for leaf in leaves)
    if acc % 2 or acc <= high:
        raise ValueError(
            f"correct must be an even accuracy order higher than that of the "
            f"operator ({high}), got {acc}."
        )
    operator = copy.deepcopy(lhs)
    try:
        # through the whole expression: parts with a fixed accuracy order,
        # such as DivGrad, refuse, and raising only the order of the
        # derivatives inside them would gain nothing
        operator.set_accuracy(int(acc))
    except (NotImplementedError, TypeError) as error:
        raise ValueError(
            "correct is not available for this operator, a part of which has "
            "a fixed accuracy order (%s) Create the operator with the higher "
            "order instead." % error
        ) from None
    return operator


def _defect_correction(high, f, solve_low):
    """Solves the system of low order and corrects the solution once with
    the residual of the system `high` of higher order,
    x <- x + low^-1 (f - high x). `solve_low(b, first)` solves the system of
    low order. More corrections would not raise the order further, and for
    orders far apart the iteration diverges (the one-sided boundary stencils
    differ too much)."""
    x = solve_low(f, True)
    return x + solve_low(f - high @ x, False)


def _second_order_matrix(lhs, bcs, shape, rows, A, pinned=None):
    """The matrix of the problem with the operator of accuracy order 2 and the
    same boundary conditions and pinned points, as an approximation of A for
    multigrid; None if there is none, or if it is A itself."""
    low = _second_order_operator(lhs)
    if low is None:
        return None
    matrix = _with_boundary_rows(low._square_matrix(shape, "A PDE"), bcs.lhs, rows)
    if pinned is not None and len(pinned):
        ones = sparse.csr_matrix(
            (np.ones(len(pinned)), (pinned, pinned)), shape=matrix.shape
        )
        matrix = _with_boundary_rows(matrix, ones, pinned)
    if (matrix != A).nnz == 0:
        return None
    return matrix


def _make_preconditioner(A, name, shape=None, rows=None, approximation=None):
    """Builds a preconditioner for the sparse matrix A from its name.
    `approximation(A)` gives a matrix of accuracy order 2 for multigrid, if
    the operator of A has a higher order."""
    if name == "multigrid" and shape is not None:
        from findiff.multigrid import _build

        return _build(A, shape, rows, {}, approximation).aslinearoperator()
    if name == "fft":
        if shape is None:
            raise ValueError(
                "The FFT preconditioner is not available for this problem."
            )
        from findiff.fast_poisson import _fft_preconditioner

        return _fft_preconditioner(A, shape, rows if rows is not None else [])
    if name != "ilu":
        raise ValueError(
            f"Unknown preconditioner '{name}'. Use 'ilu', 'multigrid', 'fft' or "
            f"pass a scipy.sparse.linalg.LinearOperator."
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
    from scipy.sparse.linalg import LinearOperator

    if isinstance(A, LinearOperator):
        # without a matrix: compare A v with its adjoint applied to v
        v = np.random.default_rng(0).standard_normal(A.shape[1])
        forward = A.matvec(v)
        return bool(
            np.linalg.norm(forward - A.rmatvec(v))
            <= 1e3 * rtol * max(np.linalg.norm(forward), 1e-300)
        )
    A = sparse.csr_matrix(A)
    asymmetry = abs(A - A.getH())
    return asymmetry.nnz == 0 or asymmetry.max() <= rtol * abs(A).max()


def _is_symmetric_preconditioner(M, size, rtol=1.0e-8):
    """Whether <u, M w> = <M u, w> for two random vectors."""
    from scipy.sparse.linalg import aslinearoperator

    M = aslinearoperator(M)
    rng = np.random.default_rng(0)
    u, w = rng.standard_normal(size), rng.standard_normal(size)
    Mu, Mw = M.matvec(u), M.matvec(w)
    difference = abs(np.vdot(u, Mw) - np.vdot(Mu, w))
    return bool(difference <= rtol * np.linalg.norm(Mu) * np.linalg.norm(w))


def _operator_state(operator):
    """What tells whether the matrix of an operator is still valid: the
    parts of the expression with the accuracy orders, grids and schemes of
    its derivatives and the values of its coefficients.

    The state holds the parts, grids and schemes themselves, to be compared
    by identity. Their ids alone would not do: once a grid is replaced by
    `set_grid` and gone, a later one can get its id. Coefficient arrays are
    copied, since they can change in place."""
    state = []
    seen = set()

    def collect(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        value = getattr(node, "value", None)
        if isinstance(value, np.ndarray):
            value = value.copy()
        state.append(
            (
                getattr(node, "acc", None),
                value,
                node,
                getattr(node, "_axis", None),
                getattr(node, "scheme", None),
            )
        )
        for child in getattr(node, "children", ()):
            collect(child)

    collect(operator)
    return state


def _same_state(old, new):
    """Whether two states of an operator (see _operator_state) are the same."""
    if old is None or len(old) != len(new):
        return False
    for (acc, value, *parts), (new_acc, new_value, *new_parts) in zip(old, new):
        if acc != new_acc or any(a is not b for a, b in zip(parts, new_parts)):
            return False
        if isinstance(value, np.ndarray) or isinstance(new_value, np.ndarray):
            if (
                type(value) is not type(new_value)
                or value.shape != new_value.shape
                or value.dtype != new_value.dtype
                or value.tobytes() != new_value.tobytes()
            ):
                return False
        elif value is not new_value:
            try:
                if not bool(value == new_value):
                    return False
            except (TypeError, ValueError):
                return False
    return True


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
    options = dict(_translate_tolerance(solve_func, options))
    x0 = options.get("x0")
    scale = 1.0
    if name == "bicgstab":
        # SciPy tests for a breakdown with an absolute threshold, which a
        # small right-hand side meets although nothing is wrong: solve for
        # the right-hand side of norm 1
        norm = np.linalg.norm(b)
        if np.isfinite(norm) and norm > 0:
            scale = norm
            b = b / scale
            if x0 is not None:
                x0 = options["x0"] = np.asarray(x0) / scale
            if options.get("atol"):
                options["atol"] = options["atol"] / scale
            callback = options.get("callback")
            if callback is not None:
                options["callback"] = lambda xk: callback(scale * xk)
    preconditioner = options.get("M")
    if name == "minres" and preconditioner is not None:
        # MINRES takes a positive definite preconditioner only. The ones
        # that approximate the inverse of a negative definite matrix, like
        # that of a Laplacian, are negative definite: then solve the same
        # system with the opposite signs, (-A) x = -b with -M.
        from scipy.sparse.linalg import aslinearoperator

        preconditioner = aslinearoperator(preconditioner)
        start = b if x0 is None else b - A @ np.asarray(x0)
        if np.vdot(start, preconditioner.matvec(start)).real < 0:
            A, b, preconditioner = -A, -b, -preconditioner
            options["M"] = preconditioner
    residual = np.linalg.norm(b if x0 is None else b - A @ x0)
    for _ in range(_MAX_RESTARTS + 1):
        try:
            x, info = solve_func(A, b, **options)
        except ValueError as error:
            if name != "minres" or preconditioner is None:
                raise
            # SciPy says 'indefinite preconditioner' or 'non-symmetric matrix'
            raise ValueError(
                "Solver 'minres' cannot use this preconditioner (SciPy reports: "
                f"{error}). MINRES needs a symmetric preconditioner that is "
                "positive definite, or negative definite like the matrix of a "
                "Laplacian. The built-in preconditioners approximate the "
                "inverse of the matrix, so they are indefinite for an "
                "indefinite matrix, as for the Helmholtz equation, and 'ilu' is "
                "not symmetric. Use 'gmres' or 'bicgstab' with this "
                "preconditioner, or 'minres' without one."
            ) from None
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
    unsymmetric = (
        name in _SYMMETRIC_SOLVERS
        and preconditioner is not None
        and not _is_symmetric_preconditioner(preconditioner, A.shape[0])
    )
    hint = (
        f". The preconditioner is not symmetric, which '{name}' needs; an "
        "incomplete LU factorization ('ilu') is not. Use 'gmres' or 'bicgstab' "
        "with it, or the preconditioner 'multigrid' or 'fft'."
    )
    if info > 0:
        raise RuntimeError(
            f"Solver '{name}' did not converge within the maximum number of "
            "iterations" + (hint if unsymmetric else "")
        )
    elif info < 0:
        raise RuntimeError(
            f"Solver '{name}' encountered an illegal input or breakdown (info={info})"
        )
    if unsymmetric:
        # With such a preconditioner the solver measures the residual in a
        # norm that is none, and can report convergence far from the
        # solution: compare with the residual itself.
        norm = np.linalg.norm(b)
        tolerance = options.get("rtol", options.get("tol", 1.0e-5))
        with np.errstate(all="ignore"):
            final = np.linalg.norm(b - A @ x)
        if norm > 0 and not final <= np.sqrt(tolerance) * norm:
            raise RuntimeError(
                f"Solver '{name}' reported convergence, but the residual is "
                f"{final / norm:.3g} times the right-hand side" + hint
            )
    return x if scale == 1.0 else x * scale


def _solve_factorized(factorization, b, real_factors):
    """Solves with a SuperLU factorization, also for real factors and complex b."""
    if real_factors and np.iscomplexobj(b):
        return factorization.solve(b.real.copy()) + 1j * factorization.solve(
            b.imag.copy()
        )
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
    if "tol" in options and "rtol" in params:
        # also where SciPy still accepts ``tol`` but warns about it
        options["rtol"] = options.pop("tol")
    elif "rtol" in options and "rtol" not in params and "tol" in params:
        options["tol"] = options.pop("rtol")
    return options


def _restricted(func, keep):
    """The time-dependent boundary values `func(t)` for the points that
    are left (`keep`) after other conditions replaced some of them."""

    def values(t):
        g = np.asarray(func(t))
        if g.size == len(keep) and g.size > 1:
            return g.reshape(-1)[keep]
        return g

    return values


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

    def __init__(self, shape: Shape) -> None:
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
        # which grid points have a boundary condition
        self._has_condition = np.zeros(siz, dtype=bool)
        # time-dependent values: list of (flat row indices, callable g(t))
        self._time_dependent = []

    def __repr__(self):
        return "BoundaryConditions(shape=%r): conditions on %d of %d grid points" % (
            self.shape,
            np.count_nonzero(self._has_condition),
            self._has_condition.size,
        )

    def set_boundary(self, value: Any) -> None:
        """Sets a Dirichlet condition on all points of the boundary of the grid.

        This is a shortcut for assigning *value* to every face of the grid,
        e.g. in 2D for ``bc[0, :] = bc[-1, :] = bc[:, 0] = bc[:, -1] = value``.

        Parameters
        ----------
        value:
            A scalar, an array with the shape of the whole grid (its values
            at the boundary points are used) or, for
            :class:`~findiff.TimeDependentPDE`, a callable ``g(t)``
            returning one of these.
        """
        if isinstance(value, tuple):
            raise TypeError(
                "set_boundary sets Dirichlet conditions. Conditions on "
                "derivatives depend on the direction of the boundary; set "
                "them for each face, e.g. bc[0, :] = (Diff(0, dx), value)."
            )
        on_boundary = np.zeros(self.shape, dtype=bool)
        for axis in range(len(self.shape)):
            index = [slice(None)] * len(self.shape)
            for end in (0, -1):
                index[axis] = end
                on_boundary[tuple(index)] = True
        self[on_boundary] = value

    def __setitem__(self, key: Any, value: Any) -> None:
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
        self._has_condition[flat_inds] = True
        # a new assignment overrides earlier time-dependent values on these rows
        remaining = []
        for rows, func in self._time_dependent:
            keep = ~np.isin(rows, flat_inds)
            if keep.all():
                remaining.append((rows, func))
            elif keep.any():
                remaining.append((rows[keep], _restricted(func, keep)))
        self._time_dependent = remaining

        if isinstance(value, tuple) and len(value) == 4:
            # Robin BC: (alpha, diff_op, beta, rhs_value)
            alpha, diff_op, beta, rhs_value = value
            if not hasattr(diff_op, "matrix"):
                raise ValueError(
                    "A boundary condition given as a 4-tuple must be (alpha, "
                    "operator, beta, value), got %r as operator. Pass several "
                    "boundary values as an array." % (diff_op,)
                )
            if np.ndim(alpha) == 0 and np.ndim(beta) == 0:
                robin_op = alpha * Identity() + beta * diff_op
                matrix = robin_op.matrix(self.shape)
            else:
                # coefficients with one value for each of the selected points
                size = self.long_indices.size
                weights = []
                for coefficient in (alpha, beta):
                    values = self._values_on_selection(
                        coefficient, selection_shape, flat_inds
                    )
                    on_grid = np.zeros(size, dtype=np.result_type(values, float))
                    on_grid[flat_inds] = values
                    weights.append(sparse.diags(on_grid, format="csr"))
                matrix = weights[0] + weights[1] @ sparse.csr_matrix(
                    diff_op.matrix(self.shape)
                )
            self._set_lhs_rows(flat_inds, matrix)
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
            # Dirichlet BC: scalar or array. The rows of the LIL matrix are
            # written directly, which is much faster than fancy indexing.
            one = self.lhs.dtype.type(1)
            for row in flat_inds.tolist():
                self.lhs.rows[row] = [row]
                self.lhs.data[row] = [one]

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
        matrix = matrix.astype(self.lhs.dtype)
        matrix.sum_duplicates()
        matrix.sort_indices()
        # Write the rows of the LIL matrix directly, which is much faster
        # than fancy indexing.
        indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
        for row in flat_inds.tolist():
            start, stop = indptr[row], indptr[row + 1]
            values = data[start:stop]
            nonzero = values != 0
            self.lhs.rows[row] = indices[start:stop][nonzero].tolist()
            self.lhs.data[row] = values[nonzero].tolist()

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
        # An array on the whole grid has the shape of the grid, or is flat.
        # Another shape with as many entries, such as the transposed grid,
        # has its values at other points and must not be reshaped.
        if values.shape == self.shape or (
            values.shape == (grid_size,) and len(flat_inds) != grid_size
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

    def row_inds(self) -> np.ndarray:
        """The flat indices of the grid points that have a boundary condition."""
        # Rows that were written into ``lhs`` directly count as well.
        has_entries = np.diff(sparse.csr_matrix(self.lhs).indptr) > 0
        return np.flatnonzero(self._has_condition | has_entries)

    @property
    def is_time_dependent(self) -> bool:
        """True if any boundary value is a callable of time."""
        return len(self._time_dependent) > 0

    def values_at(self, rows: ArrayLike, t: float) -> np.ndarray:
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
