"""Nonlinear problems: Newton's method with Jacobians from findiff operators.

:class:`NonlinearPDE` solves boundary value problems ``L(u) = f`` whose
operator ``L`` is nonlinear, for example ``u'' + exp(u)``. The implicit
methods of :class:`~findiff.TimeDependentPDE` use the same machinery for
nonlinear operators.

The Jacobian of ``L`` comes from one of three sources:

- a function ``jacobian(u)`` that returns it as a findiff operator (for
  example ``d2 + np.exp(u) * Identity()``) or as a matrix;
- finite differences of ``L`` with the columns grouped by a sparsity pattern
  (Curtis, Powell and Reid), so that a few evaluations of ``L`` give the
  whole matrix. The pattern is a findiff operator or a matrix passed as
  ``sparsity``, or it is found by perturbing each unknown once;
- the operator itself, if it is linear.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from findiff.pde import BoundaryConditions

# Without a sparsity pattern, the pattern of the Jacobian is found by
# perturbing each unknown once. Above this number of unknowns, that takes
# too long and a pattern or the Jacobian has to be given.
_DETECTION_LIMIT = 20000


def _is_expression(obj):
    from findiff.operators import Expression

    return isinstance(obj, Expression)


def _is_linear_operator(obj):
    """Whether obj is a linear findiff operator, one that has a matrix."""
    if not _is_expression(obj) or not obj._is_linear():
        return False
    from findiff.weno import _Reconstruction

    def nodes(expr):
        yield expr
        for child in getattr(expr, "children", []):
            yield from nodes(child)

    return not any(isinstance(node, _Reconstruction) for node in nodes(obj))


def _takes_time(func):
    """Whether a function is called as f(u, t) rather than f(u): true for
    functions with at least two positional parameters without defaults."""
    if _is_expression(func) or isinstance(func, np.ufunc):
        return False
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    required = [
        p
        for p in parameters
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is p.empty
    ]
    return len(required) >= 2


def _with_time(func):
    """The function as f(u, t), whether it takes the time or not."""
    if _takes_time(func):
        return func
    return lambda u, t: func(u)


def _as_matrix(value, shape, what):
    """A Jacobian or sparsity pattern given as an operator, a sparse matrix
    or an array, as a CSR matrix of size N x N."""
    size = int(np.prod(shape))
    if _is_expression(value):
        matrix = value.matrix(shape)
    elif sparse.issparse(value):
        matrix = value
    else:
        matrix = np.asarray(value)
        if matrix.dtype.kind not in "biufc" or matrix.ndim != 2:
            raise TypeError(
                "%s must be a findiff operator, a sparse matrix or a 2D array, "
                "got %r." % (what, type(value).__name__)
            )
    matrix = sparse.csr_matrix(matrix)
    if matrix.shape != (size, size):
        raise ValueError(
            "%s has shape %r, but the grid with shape %r needs a matrix of "
            "shape %r." % (what, matrix.shape, tuple(shape), (size, size))
        )
    return matrix


def _coloring(pattern):
    """Groups the columns of a sparsity pattern so that no two columns of a
    group have an entry in the same row (greedy coloring of the column
    intersection graph). Returns the color of each column."""
    pattern = sparse.csc_matrix(pattern, dtype=bool).astype(np.int8)
    graph = sparse.csr_matrix(pattern.T @ pattern)
    n = pattern.shape[1]
    colors = np.full(n, -1)
    for j in range(n):
        neighbors = graph.indices[graph.indptr[j] : graph.indptr[j + 1]]
        used = set(colors[neighbors].tolist())
        color = 0
        while color in used:
            color += 1
        colors[j] = color
    return colors


class _Jacobian:
    """The Jacobian of `func(u, t)`, as a CSR matrix of size N x N.

    `jacobian` is a function of u (and t) that returns it as an operator or
    a matrix; without it, the Jacobian is approximated by finite differences
    with the columns grouped by the sparsity pattern `sparsity`, or by the
    pattern found by perturbing each unknown once.
    """

    def __init__(self, func, shape, jacobian=None, sparsity=None):
        self.func = func
        self.shape = tuple(shape)
        self.size = int(np.prod(self.shape))
        if jacobian is not None and (
            _is_expression(jacobian)
            or sparse.issparse(jacobian)
            or isinstance(jacobian, np.ndarray)
        ):
            # a fixed Jacobian: Newton's method becomes the chord method
            fixed = _as_matrix(jacobian, self.shape, "The Jacobian")
            jacobian = lambda u: fixed  # noqa: E731
        if jacobian is not None and not callable(jacobian):
            raise TypeError(
                "`jacobian` must be a function of the solution that returns "
                "the Jacobian, or a fixed operator or matrix, got %r."
                % (type(jacobian).__name__,)
            )
        self.jacobian = None if jacobian is None else _with_time(jacobian)
        self._pattern = None
        if jacobian is None and sparsity is not None:
            # The pattern is usually the linear part of the operator, and the
            # nonlinear terms, like u**2, add to the diagonal of the Jacobian,
            # which the stencil of the linear part may lack, as that of a
            # centered first derivative does. So the diagonal always belongs
            # to the pattern.
            self._set_pattern(
                _as_matrix(sparsity, self.shape, "The sparsity pattern"),
                diagonal=True,
            )

    def __call__(self, u, t=None):
        if self.jacobian is not None:
            return _as_matrix(self.jacobian(u, t), self.shape, "The Jacobian")
        return self._finite_differences(u, t)

    def _set_pattern(self, pattern, diagonal=False):
        pattern = sparse.coo_matrix(pattern)
        keep = pattern.data != 0
        rows, cols = pattern.row[keep], pattern.col[keep]
        if diagonal:
            points = np.arange(pattern.shape[0])
            structure = sparse.csr_matrix(
                (
                    np.ones(len(rows) + len(points)),
                    (np.concatenate([rows, points]), np.concatenate([cols, points])),
                ),
                shape=pattern.shape,
            ).tocoo()
            rows, cols = structure.row, structure.col
        self._rows, self._cols = rows, cols
        colors = _coloring(
            sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=pattern.shape)
        )
        entry_colors = colors[cols]
        self._groups = [
            (np.nonzero(colors == c)[0], np.nonzero(entry_colors == c)[0])
            for c in range(colors.max() + 1 if len(colors) else 0)
        ]
        self._pattern = True

    def _detect_pattern(self, u, t):
        if self.size > _DETECTION_LIMIT:
            raise ValueError(
                "Finding the sparsity of the Jacobian of %d unknowns would take "
                "%d evaluations of the operator. Pass the Jacobian as "
                "`jacobian=`, or an operator with the same stencils as "
                "`sparsity=`, e.g. the linear part of the operator."
                % (self.size, self.size)
            )
        rng = np.random.default_rng(0)
        u = np.asarray(u, dtype=float if not np.iscomplexobj(u) else complex)
        scale = max(1.0, float(np.abs(u).max()) if u.size else 1.0)
        base_point = u + 1e-3 * scale * rng.uniform(0.5, 1.0, u.shape)
        base = np.asarray(self.func(base_point, t)).reshape(-1)
        rows, cols = [], []
        flat = base_point.reshape(-1)
        for j in range(self.size):
            step = 1e-6 * max(1.0, abs(flat[j]))
            point = flat.copy()
            point[j] += step
            change = np.asarray(self.func(point.reshape(self.shape), t)).reshape(-1)
            nonzero = np.nonzero(change != base)[0]
            rows.append(nonzero)
            cols.append(np.full(len(nonzero), j))
        rows = np.concatenate(rows) if rows else np.zeros(0, dtype=int)
        cols = np.concatenate(cols) if cols else np.zeros(0, dtype=int)
        self._set_pattern(
            sparse.csr_matrix(
                (np.ones(len(rows)), (rows, cols)), shape=(self.size, self.size)
            )
        )

    def _finite_differences(self, u, t):
        if self._pattern is None:
            self._detect_pattern(u, t)
        u = np.asarray(u)
        flat = u.reshape(-1)
        base = np.asarray(self.func(u, t)).reshape(-1)
        dtype = np.result_type(base.dtype, flat.dtype, float)
        steps = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(flat))
        values = np.zeros(len(self._rows), dtype=dtype)
        for columns, entries in self._groups:
            point = flat.astype(dtype, copy=True)
            point[columns] += steps[columns]
            change = np.asarray(self.func(point.reshape(self.shape), t)).reshape(-1)
            change = change - base
            values[entries] = change[self._rows[entries]] / steps[self._cols[entries]]
        return sparse.csr_matrix(
            (values, (self._rows, self._cols)), shape=(self.size, self.size)
        )


def _linear_solver(solver, options, shape=None, rows=None):
    """A function (A, b) -> x for the Newton steps, with the solvers of
    :meth:`PDE.solve`. `shape` and `rows` (of the boundary conditions) are
    needed for multigrid."""
    from findiff.pde import (
        PDE,
        _make_preconditioner,
        _set_initial_guess,
        _solve_directly,
        _solve_iteratively,
    )

    options = dict(options)
    if solver is None or solver == "direct":
        if options:
            raise ValueError("solver_options are not supported with the direct solver")

        def solve(A, b):
            x, condition = _solve_directly(A, b)
            if condition is not None:
                warnings.warn(
                    "The Jacobian is singular or nearly singular (condition "
                    "number %.1e): Newton's method may fail. This happens "
                    "near a turning point of the solution, or if boundary "
                    "conditions are missing." % condition,
                    RuntimeWarning,
                    stacklevel=4,
                )
            return x

        return solve

    if solver == "multigrid" or options.get("preconditioner") == "multigrid":
        if shape is None:
            raise ValueError("Multigrid is not available for this problem.")
    if solver == "multigrid":
        from findiff.multigrid import _multigrid_solver

        return _multigrid_solver(shape, rows, options)

    if not (isinstance(solver, str) or callable(solver)):
        raise ValueError(
            "solver must be None, 'direct', a solver name string, or a "
            "callable, got %r." % (type(solver),)
        )
    if isinstance(solver, str):
        solve_func = PDE._get_iterative_solver(solver)

    def solve(A, b):
        opts = dict(options)
        opts.pop("x0", None)
        preconditioner = opts.pop("preconditioner", None)
        if isinstance(preconditioner, str):
            opts["M"] = _make_preconditioner(A, preconditioner, shape=shape, rows=rows)
            if isinstance(solver, str):
                _set_initial_guess(opts, b)
        elif preconditioner is not None:
            opts["M"] = preconditioner
        if callable(solver):
            result = solver(A, b, **opts)
            if isinstance(result, tuple):
                x, info = result
                if info != 0:
                    raise RuntimeError(
                        "Custom solver did not converge (info=%r)" % (info,)
                    )
                return x
            return result
        return _solve_iteratively(solver, solve_func, A, b, opts)

    return solve


def _inject_rows(A, rows_matrix, rows):
    keep = np.ones(A.shape[0])
    keep[rows] = 0
    return sparse.csr_matrix(
        sparse.diags(keep) @ A + sparse.diags(1 - keep) @ sparse.csr_matrix(rows_matrix)
    )


def _newton(residual, jacobian, u0, bc_lhs, bc_rows, bc_values, solve, tol, maxiter):
    """Newton's method with backtracking for residual(u) = 0, where the
    rows `bc_rows` are replaced by the boundary conditions
    bc_lhs @ u = bc_values. Returns the solution and the norms of the
    residuals, one for each iterate."""
    shape = u0.shape
    has_bcs = len(bc_rows) > 0
    if has_bcs:
        bc_full = sparse.csr_matrix(bc_lhs)
        bc_part = bc_full[bc_rows]

    def full_residual(u):
        r = np.asarray(residual(u)).reshape(-1)
        if has_bcs:
            r = r.astype(np.result_type(r.dtype, bc_values.dtype), copy=True)
            r[bc_rows] = bc_part @ u.reshape(-1) - bc_values
        return r

    def norm(r):
        if not np.all(np.isfinite(r)):
            return np.inf
        largest = float(np.abs(r).max()) if r.size else 0.0
        if largest == 0:
            return 0.0
        # scaled, so that the squares of large residuals do not overflow
        return largest * float(np.linalg.norm(r / largest))

    u = np.array(u0, dtype=np.result_type(u0.dtype, float), copy=True)
    r = full_residual(u)
    norms = [norm(r)]
    if not np.isfinite(norms[0]):
        raise ValueError(
            "The residual at the initial guess is not finite; choose another "
            "initial guess."
        )
    for _ in range(maxiter):
        if norms[-1] == 0:
            return u, norms
        J = jacobian(u)
        if has_bcs:
            J = _inject_rows(J, bc_full, bc_rows)
        step = np.asarray(solve(sparse.csc_matrix(J), -r)).reshape(shape)
        # backtracking: halve the step until the residual decreases
        damping = 1.0
        while True:
            trial = u + damping * step
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                r_trial = full_residual(trial)
            n_trial = norm(r_trial)
            if n_trial <= (1 - 1e-4 * damping) * norms[-1] or damping < 1e-3:
                break
            damping /= 2
        if not np.isfinite(n_trial):
            raise RuntimeError(
                "Newton's method failed: the residual is not finite after the "
                "step. Choose a better initial guess."
            )
        u, r = trial, r_trial
        norms.append(n_trial)
        scale = max(1.0, float(np.abs(u).max()))
        if damping * float(np.abs(step).max()) <= tol * scale:
            return u, norms
    raise RuntimeError(
        "Newton's method did not converge in %d iterations; the norm of the "
        "residual is %.3e (initially %.3e). Choose a better initial guess, "
        "increase `maxiter`, or check the Jacobian." % (maxiter, norms[-1], norms[0])
    )


class NonlinearPDE:
    r"""A nonlinear boundary value problem :math:`L(u) = f`, solved with
    Newton's method.

    Parameters
    ----------
    lhs : callable or Expression
        The nonlinear operator *L*: a function that maps the solution array
        to an array of the same shape, built from findiff operators, for
        example ``lambda u: d2(u) + np.exp(u)``. A findiff operator works
        too.
    rhs : array or number
        The right hand side *f*.
    bcs : BoundaryConditions
        The boundary conditions; their rows replace the equations at the
        boundary points, as for :class:`~findiff.PDE`.
    jacobian : callable, optional
        A function of the solution that returns the Jacobian of *L*: a
        findiff operator such as ``d2 + np.exp(u) * Identity()``, a sparse
        matrix or an array. A fixed operator or matrix is used in every
        step (the chord method, which converges more slowly). Without it,
        the Jacobian is approximated by finite differences of *L*.
    sparsity : Expression or matrix, optional
        For the finite difference Jacobian: an operator or a matrix whose
        nonzero entries include those of the Jacobian, typically the linear
        part of *L*. The diagonal always counts as part of the pattern, so
        terms like ``u**2`` or ``np.exp(u)`` need no entries of their own.
        Then a few evaluations of *L* give the whole Jacobian. Without it,
        the pattern is found once by perturbing each unknown (up to 20000
        unknowns).

    Attributes
    ----------
    residual_norms : list of float
        After :meth:`solve`: the norm of the residual at each iterate, from
        the initial guess to the solution.

    Examples
    --------
    The Bratu problem :math:`u'' + e^u = 0` with :math:`u(0) = u(1) = 0`:

        >>> import numpy as np
        >>> from findiff import BoundaryConditions, Diff, Identity, NonlinearPDE
        >>> x = np.linspace(0, 1, 101)
        >>> d2 = Diff(0, x[1] - x[0]) ** 2
        >>> bc = BoundaryConditions(x.shape)
        >>> bc[0], bc[-1] = 0, 0
        >>> pde = NonlinearPDE(lambda u: d2(u) + np.exp(u), 0, bc,
        ...                    jacobian=lambda u: d2 + np.exp(u) * Identity())
        >>> u = pde.solve(np.zeros_like(x))
        >>> round(float(u.max()), 4)
        0.1405
    """

    def __init__(
        self,
        lhs: Callable[[np.ndarray], Any],
        rhs: ArrayLike,
        bcs: BoundaryConditions,
        jacobian: Callable[[np.ndarray], Any] | None = None,
        sparsity: Any = None,
    ) -> None:
        if not callable(lhs):
            raise TypeError(
                "`lhs` must be a function of the solution or a findiff "
                "operator, got %r." % (type(lhs).__name__,)
            )
        from findiff.cells import _reject_cell_conditions

        _reject_cell_conditions(bcs, "NonlinearPDE")
        self.lhs = lhs
        self.rhs = rhs
        self.bcs = bcs
        self.shape = tuple(bcs.shape)
        if jacobian is None and _is_linear_operator(lhs):
            matrix = sparse.csr_matrix(lhs.matrix(self.shape))
            jacobian = lambda u: matrix  # noqa: E731
        self._jacobian = _Jacobian(lambda u, t: lhs(u), self.shape, jacobian, sparsity)
        self.residual_norms: list[float] = []

    def __repr__(self):
        return "NonlinearPDE(grid shape %r)" % (self.shape,)

    def solve(
        self,
        u0: ArrayLike,
        tol: float = 1.0e-10,
        maxiter: int = 50,
        solver: str | Callable | None = None,
        **solver_options: Any,
    ) -> np.ndarray:
        """Solves the problem with Newton's method, starting from `u0`.

        Parameters
        ----------
        u0 : array or number
            The initial guess. Nonlinear problems can have several
            solutions; Newton's method finds the one whose basin of
            attraction contains `u0`.
        tol : float
            Newton's method stops when the last step was smaller than `tol`
            times the largest absolute value of the solution (or `tol`, if
            that is less than 1).
        maxiter : int
            The largest number of Newton steps.
        solver, solver_options
            The linear solver for the Newton steps, as for
            :meth:`PDE.solve <findiff.PDE.solve>`.

        Returns
        -------
        numpy.ndarray
            The solution.

        Raises
        ------
        RuntimeError
            If Newton's method does not converge in `maxiter` steps.
        """
        from findiff.ivp import _bc_rows

        if getattr(self.bcs, "is_time_dependent", False):
            raise ValueError(
                "Time-dependent boundary conditions are only supported by "
                "TimeDependentPDE."
            )
        if (
            isinstance(maxiter, bool)
            or not isinstance(maxiter, (int, np.integer))
            or maxiter < 1
        ):
            raise ValueError(
                "`maxiter` must be a positive integer, got %r." % (maxiter,)
            )
        if not tol > 0:
            raise ValueError("`tol` must be positive, got %r." % (tol,))
        u0 = np.asarray(u0)
        if u0.dtype.kind not in "biufc":
            raise TypeError("u0 must be a numeric array, got dtype %s." % u0.dtype)
        u0 = np.broadcast_to(u0, self.shape) if u0.ndim == 0 else u0
        if u0.shape != self.shape:
            raise ValueError(
                "The initial guess has shape %r, but the grid of the boundary "
                "conditions has shape %r." % (u0.shape, self.shape)
            )
        rhs = np.asarray(self.rhs)
        if rhs.ndim == 0:
            rhs = np.full(self.shape, rhs)
        elif rhs.shape != self.shape:
            raise ValueError(
                "The right hand side has shape %r, but the grid of the boundary "
                "conditions has shape %r." % (rhs.shape, self.shape)
            )
        rows = _bc_rows(self.bcs)
        values = (
            np.asarray(self.bcs.rhs.tocsr()[rows].toarray()).reshape(-1)
            if len(rows)
            else np.zeros(0)
        )
        u, norms = _newton(
            lambda u: np.asarray(self.lhs(u)) - rhs,
            self._jacobian,
            np.asarray(u0),
            self.bcs.lhs,
            rows,
            values,
            _linear_solver(solver, solver_options, self.shape, rows),
            tol,
            int(maxiter),
        )
        self.residual_norms = norms
        return u
