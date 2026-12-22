"""
Method of Lines solver for time-dependent PDEs.

Solves initial-boundary value problems of the form u_t = L(u) + s(t), or
u_tt = L(u) + s(t) for problems of second order in time (e.g. the wave
equation), where L is a spatial differential operator (Expression) and s an
optional source term.
"""

from __future__ import annotations

import itertools
import numbers
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from findiff.operators import Expression
    from findiff.pde import BoundaryConditions
    from findiff.systems import BlockOperator

from findiff.pde import (
    _make_preconditioner,
    _set_initial_guess,
    _solve_factorized,
    _solve_iteratively,
)
from findiff.runge_kutta import _LSRK45, _TABLEAUS, ButcherTableau

_Solution = TypeVar("_Solution")


class MOLSolution(Generic[_Solution]):
    """Container for time-dependent PDE solutions.

    Returned by :meth:`TimeDependentPDE.solve` when ``store_every`` is set.

    Attributes
    ----------
    t : ndarray, shape (nt_stored,)
        Time points at which the solution is stored.
    u : ndarray, shape (nt_stored, \\*spatial_shape)
        Solution snapshots.  ``u[i]`` is the solution at time ``t[i]``.
    v : ndarray or None
        Snapshots of the time derivative :math:`u_t` for problems of second
        order in time, otherwise None. At Dirichlet points, it is the time
        derivative of the boundary values.

    For a system of equations, ``u`` (and ``v``) is a tuple with the
    snapshots of each field, and ``solution[i]`` and ``final`` are tuples
    with one array per field.
    """

    u: _Solution
    v: _Solution | None

    def __init__(self, t: ArrayLike, u: Any, v: Any = None) -> None:
        self.t = np.asarray(t)
        self.u = _as_snapshots(u)
        self.v = None if v is None else _as_snapshots(v)

    def __getitem__(self, idx: Any) -> _Solution:
        """Index into time steps: ``solution[i]`` returns *u* at time ``t[i]``."""
        if isinstance(self.u, tuple):
            return tuple(f[idx] for f in self.u)  # type: ignore[return-value]
        return self.u[idx]  # type: ignore[index, no-any-return]

    @property
    def final(self) -> _Solution:
        """Solution at the final time."""
        return self[-1]


def _as_snapshots(u):
    if isinstance(u, tuple):
        return tuple(np.asarray(f) for f in u)
    return np.asarray(u)


# ---------------------------------------------------------------------------
# Boundary-condition helpers
# ---------------------------------------------------------------------------


def _get_dirichlet_data(bcs):
    """Extract flat indices and values of Dirichlet boundary conditions.

    A row in ``bcs.lhs`` is considered Dirichlet when it contains a single
    non-zero entry equal to 1.0 on the diagonal.

    Returns
    -------
    inds : ndarray of int
    vals : ndarray of float
    """
    nz_rows = np.unique(list(bcs.row_inds()))
    if len(nz_rows) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    lhs_csr = sparse.csr_matrix(bcs.lhs)
    rhs_arr = np.asarray(bcs.rhs.toarray()).ravel()

    dirichlet_inds = []
    dirichlet_vals = []
    for i in nz_rows:
        row_start = lhs_csr.indptr[i]
        row_end = lhs_csr.indptr[i + 1]
        cols = lhs_csr.indices[row_start:row_end]
        data = lhs_csr.data[row_start:row_end]
        if len(cols) == 1 and cols[0] == i and abs(data[0] - 1.0) < 1e-14:
            dirichlet_inds.append(i)
            dirichlet_vals.append(rhs_arr[i])
    return np.array(dirichlet_inds, dtype=int), np.array(dirichlet_vals)


class _BCValues:
    """Boundary values for given flat row indices, evaluated at time t."""

    def __init__(self, bcs, rows):
        self.bcs = bcs
        self.rows = np.asarray(rows, dtype=int)
        self._static = None
        if not getattr(bcs, "is_time_dependent", False):
            self._static = bcs.values_at(self.rows, None)

    def __call__(self, t):
        if self._static is not None:
            return self._static
        return self.bcs.values_at(self.rows, t)


def _make_source(source, shape):
    """Normalizes the source term to None or a callable s(t) -> array of `shape`."""
    if source is None:
        return None
    if callable(source):
        return lambda t: _broadcast_source(source(t), shape)
    values = _broadcast_source(source, shape)
    return lambda t: values


def _broadcast_source(values, shape):
    values = _as_numeric_array(values, "The source term")
    try:
        return np.broadcast_to(values, shape)
    except ValueError:
        raise ValueError(
            f"The source term has shape {values.shape}, which cannot be "
            f"broadcast to the grid shape {tuple(shape)}."
        ) from None


def _as_numeric_array(values, name):
    """Returns values as a float or complex array."""
    arr = np.asarray(values)
    if arr.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}.")
    return arr.astype(np.result_type(arr.dtype, float))


def _apply_dirichlet(u, dirichlet_inds, dirichlet_vals):
    """Overwrite Dirichlet boundary values in *u* (in-place)."""
    if len(dirichlet_inds) == 0:
        return u
    if np.iscomplexobj(dirichlet_vals) and not np.iscomplexobj(u):
        u = u.astype(complex)
    shape = u.shape
    u_flat = u.reshape(-1)
    u_flat[dirichlet_inds] = dirichlet_vals
    return u_flat.reshape(shape)


def _consistent_start(u, bcs, t):
    """The initial values with the values at the boundary points taken
    from the boundary conditions, as far as these determine them."""
    from findiff.integrators import _BoundaryElimination

    try:
        eliminate = _BoundaryElimination(bcs, u.size)
    except ValueError:
        return u
    return eliminate.enforce(u.reshape(-1), t).reshape(u.shape)


def _bc_rows(bcs):
    """Row indices of all boundary-condition equations."""
    return np.unique(np.fromiter(bcs.row_inds(), dtype=int))


def _inject_bc_rows(A, bc_lhs, rows):
    """Replace the rows *rows* of *A* by the same rows of *bc_lhs*.

    Same row-replacement pattern as :meth:`PDE.solve` in ``pde.py``, but done
    with sparse masks instead of a (slow) conversion to LIL format.
    """
    keep = np.ones(A.shape[0])
    keep[rows] = 0
    return sparse.csr_matrix(
        sparse.diags(keep) @ A + sparse.diags(1 - keep) @ sparse.csr_matrix(bc_lhs)
    )


# ---------------------------------------------------------------------------
# Explicit time steppers
# ---------------------------------------------------------------------------


class _ExplicitStepper:
    """Base class for explicit time-stepping methods."""

    def __init__(self, operator, shape, bcs, source=None):
        from findiff.nonlinear import _with_time

        self.operator = operator
        self._operator_at = _with_time(operator)
        self.shape = shape
        self.source = source
        self.dirichlet_inds, _ = _get_dirichlet_data(bcs)
        self._bc_values = _BCValues(bcs, self.dirichlet_inds)

        # Verify all BCs are Dirichlet
        all_bc_rows = np.unique(list(bcs.row_inds()))
        if len(all_bc_rows) != len(self.dirichlet_inds):
            raise ValueError(
                "Explicit methods (forward-euler, ssprk3, rk4) require all boundary "
                "conditions to be Dirichlet. For Neumann or Robin BCs, use "
                "an implicit method (backward-euler, crank-nicolson)."
            )

    def _enforce_bc(self, u, t):
        return _apply_dirichlet(u, self.dirichlet_inds, self._bc_values(t))

    def _rate(self, u, t):
        rate = self._operator_at(u, t)
        if self.source is not None:
            rate = rate + self.source(t)
        return rate

    def step(self, u, t, dt):
        raise NotImplementedError


class _ForwardEulerStepper(_ExplicitStepper):
    r"""Forward Euler: :math:`u^{n+1} = u^n + \Delta t\, (L(u^n) + s(t^n))`."""

    def step(self, u, t, dt):
        u_new = u + dt * self._rate(u, t)
        return self._enforce_bc(u_new, t + dt)


class _RK4Stepper(_ExplicitStepper):
    """Classic fourth-order Runge-Kutta."""

    def step(self, u, t, dt):
        t_half = t + 0.5 * dt
        k1 = self._rate(u, t)
        k2 = self._rate(self._enforce_bc(u + 0.5 * dt * k1, t_half), t_half)
        k3 = self._rate(self._enforce_bc(u + 0.5 * dt * k2, t_half), t_half)
        k4 = self._rate(self._enforce_bc(u + dt * k3, t + dt), t + dt)
        u_new = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self._enforce_bc(u_new, t + dt)


class _SSPRK3Stepper(_ExplicitStepper):
    """The strong-stability-preserving Runge-Kutta method of third order of
    Shu and Osher: a convex combination of forward Euler steps, so that it
    keeps the total variation bounded wherever forward Euler does."""

    def step(self, u, t, dt):
        u1 = self._enforce_bc(u + dt * self._rate(u, t), t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * self._rate(u1, t + dt))
        u2 = self._enforce_bc(u2, t + 0.5 * dt)
        u_new = u / 3 + 2 / 3 * (u2 + dt * self._rate(u2, t + 0.5 * dt))
        return self._enforce_bc(u_new, t + dt)


class _ButcherStepper(_ExplicitStepper):
    """An explicit Runge-Kutta method given by its Butcher tableau."""

    def __init__(self, operator, shape, bcs, source=None, tableau=None):
        super().__init__(operator, shape, bcs, source=source)
        self.tableau = tableau

    def step(self, u, t, dt):
        A, b, c = self.tableau.A, self.tableau.b, self.tableau.c
        rates = []
        for i in range(len(b)):
            y = u
            for j in range(i):
                if A[i, j] != 0:
                    y = y + (dt * A[i, j]) * rates[j]
            if i > 0:
                y = self._enforce_bc(y, t + c[i] * dt)
            rates.append(self._rate(y, t + c[i] * dt))
        u_new = u
        for i in range(len(b)):
            if b[i] != 0:
                u_new = u_new + (dt * b[i]) * rates[i]
        return self._enforce_bc(u_new, t + dt)


class _SSPRK104Stepper(_ExplicitStepper):
    """The SSP method with 10 stages and order 4 of Ketcheson (2008) in its
    low-storage form, with two arrays: nine forward Euler steps of length
    dt / 6 and two convex combinations."""

    # the times of the stages, in units of dt
    _c = (0, 1 / 6, 1 / 3, 1 / 2, 2 / 3, 1 / 3, 1 / 2, 2 / 3, 5 / 6, 1)

    def step(self, u, t, dt):
        c = self._c
        q1 = u
        q2 = u
        for i in range(5):
            q1 = q1 + dt / 6 * self._rate(q1, t + c[i] * dt)
            if i < 4:
                q1 = self._enforce_bc(q1, t + c[i + 1] * dt)
        q2 = q2 / 25 + 9 / 25 * q1
        q1 = self._enforce_bc(15 * q2 - 5 * q1, t + c[5] * dt)
        for i in range(5, 9):
            q1 = self._enforce_bc(
                q1 + dt / 6 * self._rate(q1, t + c[i] * dt), t + c[i + 1] * dt
            )
        u_new = q2 + 3 / 5 * q1 + dt / 10 * self._rate(q1, t + c[9] * dt)
        return self._enforce_bc(u_new, t + dt)


class _LowStorageStepper(_ExplicitStepper):
    """A Runge-Kutta method in the 2N-storage form of Williamson, which keeps
    only two arrays: du = a_i du + dt f(u, t + c_i dt); u = u + b_i du."""

    def __init__(self, operator, shape, bcs, source=None, coefficients=None):
        super().__init__(operator, shape, bcs, source=source)
        self.coefficients = coefficients

    def step(self, u, t, dt):
        a, b, c = self.coefficients
        du = None
        for i in range(len(a)):
            rate = self._rate(u, t + c[i] * dt)
            du = dt * rate if du is None else a[i] * du + dt * rate
            u = u + b[i] * du
            # the stage values belong to the times t + c_{i+1} dt
            u = self._enforce_bc(u, t + (c[i + 1] if i + 1 < len(a) else 1.0) * dt)
        return u


# ---------------------------------------------------------------------------
# Implicit time steppers
# ---------------------------------------------------------------------------


class _ImplicitStepper:
    r"""Base class for implicit time-stepping methods.

    Solves :math:`(I - \theta\,\Delta t\, L)\, u^{n+1}
    = (I + (1-\theta)\,\Delta t\, L)\, u^n` with boundary-condition
    row replacement.
    """

    # Time steps that differ only by round-off (e.g. from np.linspace) reuse
    # the assembled and factorized system.
    _DT_RTOL = 1e-10

    def __init__(
        self, operator, shape, bcs, theta, solver, solver_options, source=None
    ):
        self.shape = shape
        self.bcs = bcs
        self.theta = theta
        self.source = source
        self.solver = solver
        self.solver_options = dict(solver_options)
        self._operator = operator
        self._L_mat = sparse.csr_matrix(
            operator._square_matrix(shape, "A time-dependent PDE")
        )
        self._L_low = None  # the matrix of order 2, for multigrid
        self._bc_rows = _bc_rows(bcs)
        self._bc_values = _BCValues(bcs, self._bc_rows)
        self._cached_dt = None
        self._A = None  # (I - theta*dt*L) with BCs
        self._B = None  # (I + (1-theta)*dt*L)
        self._lu = None  # LU factorization of A for the direct solver
        self._preconditioner = None  # preconditioner built from A by name
        self.mass = None  # the diagonal of the mass matrix of a system, or None

    def step(self, u, t, dt):
        if self._cached_dt is None or not np.isclose(
            dt, self._cached_dt, rtol=self._DT_RTOL, atol=0
        ):
            self._build_system(dt)
            self._cached_dt = dt

        rhs = self._B.dot(u.reshape(-1))
        if self.source is not None:
            s_new = self.source(t + dt).reshape(-1)
            if self.theta < 1.0:
                s_old = self.source(t).reshape(-1)
                rhs = rhs + dt * (self.theta * s_new + (1.0 - self.theta) * s_old)
            else:
                rhs = rhs + dt * s_new
        rhs = self._set_bc_values(rhs, t + dt)

        x = self._solve_linear_system(self._A, rhs)
        return x.reshape(self.shape)

    def _set_bc_values(self, rhs, t):
        values = self._bc_values(t)
        if np.iscomplexobj(values) and not np.iscomplexobj(rhs):
            rhs = rhs.astype(complex)
        rhs[self._bc_rows] = values
        return rhs

    def _build_system(self, dt):
        N = self._L_mat.shape[0]
        if self.mass is None:
            eye = sparse.eye(N, format="csr")
        else:
            eye = sparse.diags(self.mass, format="csr")

        # LHS: I - theta*dt*L, with BC rows replaced
        A = eye - self.theta * dt * self._L_mat
        self._A = _inject_bc_rows(A, self.bcs.lhs, self._bc_rows)
        self._lu = None
        self._preconditioner = None

        # RHS matrix: I + (1-theta)*dt*L
        if self.theta < 1.0:
            self._B = eye + (1.0 - self.theta) * dt * self._L_mat
        else:
            self._B = eye

    def _approximation(self, A):
        """The matrix of the time step with the operator of accuracy order 2,
        for multigrid if the operator has a higher order; None if there is
        none."""
        N = self._L_mat.shape[0]
        if self._L_low is None:
            from findiff.pde import _second_order_operator

            low = _second_order_operator(self._operator)
            if low is None:
                return None
            self._L_low = sparse.csr_matrix(
                low._square_matrix(self.shape, "A time-dependent PDE")
            )
        step = sparse.eye(N, format="csr") - self.theta * self._cached_dt * self._L_low
        matrix = _inject_bc_rows(step, self.bcs.lhs, self._bc_rows)
        if (matrix != A).nnz == 0:
            return None
        return matrix

    def _solve_linear_system(self, A, b):
        if self.solver is None or self.solver == "direct":
            if self._lu is None:
                self._lu = splu(sparse.csc_matrix(A))
            return _solve_factorized(self._lu, b, A.dtype.kind != "c")

        opts = dict(self.solver_options)
        grid = A.shape[0] == int(np.prod(self.shape))

        uses_multigrid = (
            self.solver == "multigrid" or opts.get("preconditioner") == "multigrid"
        )
        if uses_multigrid and not grid:
            raise ValueError(
                "Multigrid is not available for problems of second order in "
                "time; use the direct solver, or 'gmres' with "
                "preconditioner='ilu'."
            )
        uses_fft = self.solver == "fft" or opts.get("preconditioner") == "fft"
        if uses_fft and not grid:
            raise ValueError(
                "The FFT solver is not available for problems of second order "
                "in time; use the direct solver, or 'gmres' with "
                "preconditioner='ilu'."
            )
        if self.solver == "fft":
            if opts:
                raise ValueError(
                    "solver='fft' solves the system directly and takes no options."
                )
            if self._preconditioner is None:
                from findiff.fast_poisson import _MatrixSolver

                self._preconditioner = _MatrixSolver(A, self.shape, self._bc_rows)
            return self._preconditioner.solve(b)
        if self.solver == "multigrid":
            if self._preconditioner is None:
                from findiff.multigrid import _multigrid_solver

                self._preconditioner = _multigrid_solver(
                    self.shape, self._bc_rows, opts, self._approximation
                )
            return self._preconditioner(A, b)

        # Preconditioner shorthand
        preconditioner = opts.pop("preconditioner", None)
        if isinstance(preconditioner, str):
            if self._preconditioner is None:
                self._preconditioner = _make_preconditioner(
                    A,
                    preconditioner,
                    shape=self.shape,
                    rows=self._bc_rows,
                    approximation=self._approximation,
                )
            opts["M"] = self._preconditioner
            if isinstance(self.solver, str):
                _set_initial_guess(opts, b)
        elif preconditioner is not None:
            opts["M"] = preconditioner

        if callable(self.solver):
            result = self.solver(A, b, **opts)
            if isinstance(result, tuple):
                x, info = result
                if info != 0:
                    raise RuntimeError(f"Custom solver did not converge (info={info})")
                return x
            return result

        return _solve_iteratively(
            self.solver, self._get_iterative_solver(self.solver), A, b, opts
        )

    @staticmethod
    def _get_iterative_solver(name):
        from scipy.sparse.linalg import bicgstab, cg, gmres, lgmres, minres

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


class _BackwardEulerStepper(_ImplicitStepper):
    r"""Backward Euler: :math:`(I - \Delta t\, L)\, u^{n+1} = u^n + \Delta t\, s^{n+1}`."""

    def __init__(self, operator, shape, bcs, solver, solver_options, source=None):
        super().__init__(
            operator,
            shape,
            bcs,
            theta=1.0,
            solver=solver,
            solver_options=solver_options,
            source=source,
        )


class _CrankNicolsonStepper(_ImplicitStepper):
    r"""Crank-Nicolson: :math:`(I - \tfrac{1}{2}\Delta t\, L)\, u^{n+1}
    = (I + \tfrac{1}{2}\Delta t\, L)\, u^n`."""

    def __init__(self, operator, shape, bcs, solver, solver_options, source=None):
        super().__init__(
            operator,
            shape,
            bcs,
            theta=0.5,
            solver=solver,
            solver_options=solver_options,
            source=source,
        )


class _NonlinearThetaStepper:
    r"""The theta method for a nonlinear operator: each step solves

    .. math::
        u^{n+1} - \theta\,\Delta t\,(L(u^{n+1}, t^{n+1}) + s^{n+1})
        = u^n + (1 - \theta)\,\Delta t\,(L(u^n, t^n) + s^n)

    with Newton's method, starting from :math:`u^n`. Boundary conditions
    replace the rows of the boundary points, as for linear operators.
    """

    def __init__(
        self,
        operator,
        shape,
        bcs,
        theta,
        solver,
        solver_options,
        source=None,
        jacobian=None,
        sparsity=None,
        newton_tol=1.0e-10,
        newton_maxiter=20,
    ):
        from findiff.nonlinear import _Jacobian, _linear_solver, _with_time

        self.shape = shape
        self.bcs = bcs
        self.theta = theta
        self.source = source
        self._operator_at = _with_time(operator)
        self._jacobian = _Jacobian(self._operator_at, shape, jacobian, sparsity)
        self._bc_rows = _bc_rows(bcs)
        self._solve = _linear_solver(solver, solver_options, shape, self._bc_rows)
        self._bc_values = _BCValues(bcs, self._bc_rows)
        self.newton_tol = newton_tol
        self.newton_maxiter = newton_maxiter
        self.mass = None  # the diagonal of the mass matrix of a system, or None

    def _rate(self, u, t):
        rate = np.asarray(self._operator_at(u, t))
        if self.source is not None:
            rate = rate + self.source(t)
        return rate

    def step(self, u, t, dt):
        from findiff.nonlinear import _newton

        theta, t_new = self.theta, t + dt
        mass = 1.0 if self.mass is None else self.mass.reshape(u.shape)
        known = mass * u
        if theta < 1.0:
            known = known + (1.0 - theta) * dt * self._rate(u, t)
        if self.mass is None:
            eye = sparse.eye(int(np.prod(self.shape)), format="csr")
        else:
            eye = sparse.diags(self.mass, format="csr")

        def residual(w):
            return mass * w - theta * dt * self._rate(w, t_new) - known

        def jacobian(w):
            return eye - theta * dt * self._jacobian(w, t_new)

        values = self._bc_values(t_new)
        try:
            u_new, _ = _newton(
                residual,
                jacobian,
                u,
                self.bcs.lhs,
                self._bc_rows,
                np.asarray(values),
                self._solve,
                self.newton_tol,
                self.newton_maxiter,
            )
        except RuntimeError as err:
            raise RuntimeError(
                "The implicit time step from t = %g to t = %g failed: %s A "
                "smaller time step helps Newton's method." % (t, t_new, err)
            ) from None
        return u_new


# ---------------------------------------------------------------------------
# Multistep methods: steppers with a memory of earlier steps
# ---------------------------------------------------------------------------

# u^{n+1} = u^n + dt sum_j b_j f^{n-j}
_ADAMS_BASHFORTH = {
    2: (3 / 2, -1 / 2),
    3: (23 / 12, -16 / 12, 5 / 12),
    4: (55 / 24, -59 / 24, 37 / 24, -9 / 24),
}

MULTISTEP_METHODS = (
    "ab2",
    "ab3",
    "ab4",
    "bdf2",
    "bdf3",
    "bdf4",
    "bdf5",
    "bdf6",
    "leapfrog",
)


def _bdf_coefficients(order):
    """The coefficients a_0, ..., a_k of the BDF method of order k,
    sum_j a_j u^{n+1-j} = dt f(u^{n+1}), from sum_m (1 - E^{-1})^m / m."""
    from numpy.polynomial import polynomial

    coefficients = np.zeros(order + 1)
    for m in range(1, order + 1):
        coefficients[: m + 1] += polynomial.polypow([1.0, -1.0], m) / m
    return coefficients


class _AdamsBashforthStepper(_ExplicitStepper):
    """Adams-Bashforth of order k; the first k - 1 steps are taken with RK4,
    which is accurate enough for the order of the method."""

    def __init__(self, operator, shape, bcs, source=None, order=2):
        super().__init__(operator, shape, bcs, source=source)
        self.coefficients = _ADAMS_BASHFORTH[order]
        self._rates = []  # the rates of the latest steps, newest first
        self._starter = _RK4Stepper(operator, shape, bcs, source=source)

    def step(self, u, t, dt):
        self._rates.insert(0, self._rate(u, t))
        del self._rates[len(self.coefficients) :]
        if len(self._rates) < len(self.coefficients):
            return self._starter.step(u, t, dt)
        increment = sum(b * f for b, f in zip(self.coefficients, self._rates))
        return self._enforce_bc(u + dt * increment, t + dt)


class _LeapfrogStepper(_ExplicitStepper):
    r"""The leapfrog method :math:`u^{n+1} = u^{n-1} + 2 \Delta t\, f(u^n)`,
    started with RK4, with the optional filter of Robert and Asselin,
    :math:`\bar u^n = u^n + \nu (u^{n+1} - 2 u^n + \bar u^{n-1})`."""

    def __init__(self, operator, shape, bcs, source=None, asselin=0.0):
        super().__init__(operator, shape, bcs, source=source)
        self.asselin = asselin
        self._previous = None
        self._starter = _RK4Stepper(operator, shape, bcs, source=source)

    def step(self, u, t, dt):
        if self._previous is None:
            new = self._starter.step(u, t, dt)
        else:
            new = self._enforce_bc(self._previous + 2 * dt * self._rate(u, t), t + dt)
            if self.asselin:
                u = u + self.asselin * (new - 2 * u + self._previous)
        self._previous = u
        return new


class _BDFStepper:
    r"""The backward differentiation formula of order k,
    :math:`\sum_j a_j u^{n+1-j} = \Delta t\, f(u^{n+1})`.

    Each step is a backward Euler step of length :math:`\Delta t / a_0` from
    :math:`-\sum_{j \ge 1} a_j u^{n+1-j} / a_0`, so that the factorization,
    Newton's method and a mass matrix carry over. The first k - 1 steps are
    taken with backward Euler extrapolated to order k - 1 (with 1, ..., k - 1
    substeps), which keeps the order of the method and its stability for
    stiff problems.
    """

    def __init__(self, make_euler, order):
        self._make_euler = make_euler
        self.order = order
        self.coefficients = _bdf_coefficients(order)
        self._euler = make_euler()
        self._substeppers = {}
        self._history = []  # the latest solutions, newest first

    def step(self, u, t, dt):
        self._history.insert(0, u)
        del self._history[self.order :]
        if len(self._history) < self.order:
            return self._extrapolated(u, t, dt, self.order - 1)
        a = self.coefficients
        start = -sum(a[j] * self._history[j - 1] for j in range(1, len(a))) / a[0]
        h = dt / a[0]
        return self._euler.step(start, t + dt - h, h)

    def _extrapolated(self, u, t, dt, levels):
        """Backward Euler with 1, ..., levels substeps, extrapolated to the
        order `levels` (Aitken-Neville for the harmonic sequence)."""
        table = []
        for n in range(1, levels + 1):
            if n not in self._substeppers:
                self._substeppers[n] = self._make_euler()
            stepper, x = self._substeppers[n], u
            for i in range(n):
                x = stepper.step(x, t + i * dt / n, dt / n)
            table.append(x)
        for i in range(1, levels):
            for j in range(levels - 1, i - 1, -1):
                factor = (j + 1) / (j + 1 - i) - 1
                table[j] = table[j] + (table[j] - table[j - 1]) / factor
        return table[-1]


class _MultistepStability:
    """The stability "function" of a linear multistep method: the largest
    modulus of the roots of its characteristic polynomial rho(x) - z sigma(x),
    which must not exceed 1 (the root condition). The coefficients are given
    from the highest power down."""

    def __init__(self, rho, sigma):
        self.rho = np.asarray(rho, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)

    def __call__(self, z):
        z = np.asarray(z, dtype=complex)
        flat = z.reshape(-1)
        coefficients = self.rho[None, :] - flat[:, None] * self.sigma[None, :]
        lead = coefficients[:, 0]
        degree = len(self.rho) - 1
        result = np.full(len(flat), np.inf)
        regular = np.abs(lead) > 1e-14 * np.abs(coefficients).max(axis=1)
        monic = coefficients[regular, 1:] / lead[regular, None]
        companion = np.zeros((len(monic), degree, degree), dtype=complex)
        companion[:, 0, :] = -monic  # all methods have two steps or more
        companion[:, np.arange(1, degree), np.arange(degree - 1)] = 1
        if len(monic):
            result[regular] = np.abs(np.linalg.eigvals(companion)).max(axis=1)
        if z.ndim == 0:
            return float(result[0])
        return result.reshape(z.shape)


def _multistep_stability(method):
    if method == "leapfrog":
        return _MultistepStability([1.0, 0.0, -1.0], [0.0, 2.0, 0.0])
    order = int(method[-1])
    if method.startswith("ab"):
        rho = np.zeros(order + 1)
        rho[:2] = 1.0, -1.0
        sigma = np.concatenate([[0.0], _ADAMS_BASHFORTH[order]])
        return _MultistepStability(rho, sigma)
    sigma = np.zeros(order + 1)
    sigma[0] = 1.0
    return _MultistepStability(_bdf_coefficients(order), sigma)


# ---------------------------------------------------------------------------
# Time steppers for problems of second order in time: u_tt = L(u) + s(t)
# The state is the pair (u, v) with v = u_t.
# ---------------------------------------------------------------------------


class _VerletStepper(_ExplicitStepper):
    r"""Stoermer-Verlet (velocity form), explicit, second order, symplectic.

    .. math::
        v^{n+1/2} = v^n + \tfrac{\Delta t}{2} a^n, \quad
        u^{n+1} = u^n + \Delta t\, v^{n+1/2}, \quad
        v^{n+1} = v^{n+1/2} + \tfrac{\Delta t}{2} a^{n+1}

    with :math:`a = L(u) + s(t)`. A damping term :math:`-\gamma u_t` is
    integrated exactly in two half steps before and after (Strang
    splitting), which keeps the method of second order and stable for any
    damping.
    """

    damping = None

    def __init__(self, operator, shape, bcs, source=None):
        super().__init__(operator, shape, bcs, source)
        self._last = None  # (t, u, a) to reuse the acceleration of the last step

    def step(self, state, t, dt):
        u, v = state
        if self._last is not None and self._last[0] == t and self._last[1] is u:
            a = self._last[2]
        else:
            a = self._rate(u, t)
        if self.damping is not None:
            decay = np.exp(-0.5 * dt * self.damping)
            v = decay * v
        v_half = v + 0.5 * dt * a
        u_new = self._enforce_bc(u + dt * v_half, t + dt)
        a_new = self._rate(u_new, t + dt)
        v_new = v_half + 0.5 * dt * a_new
        if self.damping is not None:
            v_new = decay * v_new
        self._last = (t + dt, u_new, a_new)
        return u_new, v_new


class _SecondOrderRK4Stepper(_ExplicitStepper):
    """Classic RK4 applied to the first-order system u_t = v,
    v_t = L(u) + s - damping * v."""

    damping = None

    def _acceleration(self, u, v, t):
        a = self._rate(u, t)
        if self.damping is not None:
            a = a - self.damping * v
        return a

    def step(self, state, t, dt):
        u, v = state
        t_half = t + 0.5 * dt
        k1u, k1v = v, self._acceleration(u, v, t)
        u2 = self._enforce_bc(u + 0.5 * dt * k1u, t_half)
        k2u = v + 0.5 * dt * k1v
        k2v = self._acceleration(u2, k2u, t_half)
        u3 = self._enforce_bc(u + 0.5 * dt * k2u, t_half)
        k3u = v + 0.5 * dt * k2v
        k3v = self._acceleration(u3, k3u, t_half)
        u4 = self._enforce_bc(u + dt * k3u, t + dt)
        k4u = v + dt * k3v
        k4v = self._acceleration(u4, k4u, t + dt)
        u_new = u + (dt / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u)
        v_new = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        return self._enforce_bc(u_new, t + dt), v_new


class _SecondOrderImplicitStepper(_ImplicitStepper):
    r"""Theta method applied to the first-order system u_t = v, v_t = L(u) + s.

    For :math:`\theta = 1/2` (Crank-Nicolson) this is equivalent to the
    Newmark method with :math:`\beta = 1/4, \gamma = 1/2` (average
    acceleration): unconditionally stable and energy-conserving.
    Boundary conditions replace the rows of the *u* equations. A damping
    term :math:`-\gamma v` enters the *v* equations.
    """

    damping = None

    def step(self, state, t, dt):
        if self._cached_dt is None or not np.isclose(
            dt, self._cached_dt, rtol=self._DT_RTOL, atol=0
        ):
            self._build_system(dt)
            self._cached_dt = dt

        u, v = state
        N = u.size
        rhs = self._B.dot(np.concatenate([u.reshape(-1), v.reshape(-1)]))
        if self.source is not None:
            s_new = self.source(t + dt).reshape(-1)
            if self.theta < 1.0:
                s_old = self.source(t).reshape(-1)
                s_step = dt * (self.theta * s_new + (1.0 - self.theta) * s_old)
            else:
                s_step = dt * s_new
            if np.iscomplexobj(s_step) and not np.iscomplexobj(rhs):
                rhs = rhs.astype(complex)
            rhs[N:] += s_step
        rhs = self._set_bc_values(rhs, t + dt)

        y = self._solve_linear_system(self._A, rhs)
        return y[:N].reshape(self.shape), y[N:].reshape(self.shape)

    def _build_system(self, dt):
        L = self._L_mat
        N = L.shape[0]
        eye = sparse.eye(N, format="csr")
        th = self.theta

        gamma = (
            sparse.csr_matrix((N, N))
            if self.damping is None
            else sparse.diags(self.damping.reshape(-1), format="csr")
        )
        A = sparse.bmat(
            [[eye, -th * dt * eye], [-th * dt * L, eye + th * dt * gamma]],
            format="csr",
        )
        bc_lhs = sparse.block_diag(
            [sparse.csr_matrix(self.bcs.lhs), sparse.csr_matrix((N, N))],
            format="csr",
        )
        self._A = _inject_bc_rows(A, bc_lhs, self._bc_rows)
        self._lu = None
        self._preconditioner = None
        self._B = sparse.bmat(
            [
                [eye, (1 - th) * dt * eye],
                [(1 - th) * dt * L, eye - (1 - th) * dt * gamma],
            ],
            format="csr",
        )


class _SecondOrderBackwardEulerStepper(_SecondOrderImplicitStepper):
    def __init__(self, operator, shape, bcs, solver, solver_options, source=None):
        super().__init__(
            operator,
            shape,
            bcs,
            theta=1.0,
            solver=solver,
            solver_options=solver_options,
            source=source,
        )


class _SecondOrderCrankNicolsonStepper(_SecondOrderImplicitStepper):
    def __init__(self, operator, shape, bcs, solver, solver_options, source=None):
        super().__init__(
            operator,
            shape,
            bcs,
            theta=0.5,
            solver=solver,
            solver_options=solver_options,
            source=source,
        )


# ---------------------------------------------------------------------------
# Stability check of the spatial operator
# ---------------------------------------------------------------------------


def _is_linear(operator):
    """Whether the operator is linear, so that its eigenvalues decide the
    stability of a time step. Functions other than findiff operators may
    be nonlinear."""
    from findiff.operators import Expression

    return isinstance(operator, Expression) and operator._is_linear()


def _iter_diffs(expr):
    from findiff.operators import Diff

    if isinstance(expr, Diff):
        yield expr
    for child in getattr(expr, "children", []):
        yield from _iter_diffs(child)


def _warn_if_unstable(operator, second_order, shape):
    """Warns if a second derivative in *operator* makes the problem unstable.

    One-sided high-order boundary stencils can give the discrete second
    derivative eigenvalues with positive real part (unstable for any
    time-dependent problem) or complex eigenvalues (unstable for problems of
    second order in time). This is checked on the 1D operator along each
    axis with Dirichlet conditions, on at most `_CHECK_POINTS` grid points.
    """
    from findiff.grids import EquidistantAxis, NonEquidistantAxis
    from findiff.operators import Diff

    for d in _iter_diffs(operator):
        axis = d.axis
        if d.order != 2 or axis is None or axis.periodic or d.dim >= len(shape):
            continue
        if getattr(d, "to", None) is not None:
            continue
        n = min(shape[d.dim], _CHECK_POINTS)
        if isinstance(axis, EquidistantAxis):
            axis_1d = EquidistantAxis(0, axis.spacing)
        elif isinstance(axis, NonEquidistantAxis) and len(axis.coords) <= _CHECK_POINTS:
            axis_1d, n = NonEquidistantAxis(0, axis.coords), len(axis.coords)
        else:
            continue
        if n < 5:
            continue

        d_1d = Diff(
            0,
            axis_1d,
            acc=d.acc,
            scheme=d.scheme,
            boundary=getattr(d, "boundary", "one-sided"),
        )
        d_1d._order = 2
        try:
            ev = np.linalg.eigvals(d_1d.matrix((n,)).toarray()[1:-1, 1:-1])
        except Exception:  # the check must never break a solve
            continue
        scale = np.abs(ev).max()
        growing = ev.real.max() > 1e-6 * scale
        oscillating = second_order and np.abs(ev.imag).max() > 1e-6 * scale
        if growing or oscillating:
            reason = (
                "eigenvalues with positive real part"
                if growing
                else "complex eigenvalues"
            )
            warnings.warn(
                f"The discrete second derivative along axis {d.dim} (acc={d.acc}"
                f"{', compact scheme' if d.scheme is not None else ''}) has {reason} "
                f"due to its boundary stencils, which makes this problem unstable. "
                f"Use Diff(..., boundary='centered') or a lower acc.",
                RuntimeWarning,
                stacklevel=3,
            )
            return


_CHECK_POINTS = 201


# Stability functions R(z) of the methods: a mode with eigenvalue
# lambda is multiplied by R(dt * lambda) in each time step.
_STABILITY_FUNCTIONS = {
    "forward-euler": lambda z: 1 + z,
    "ssprk3": lambda z: 1 + z + z**2 / 2 + z**3 / 6,
    "rk4": lambda z: 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
    "backward-euler": lambda z: 1 / (1 - z),
    "crank-nicolson": lambda z: (1 + z / 2) / (1 - z / 2),
}
_STABILITY_FUNCTIONS.update(
    {method: _multistep_stability(method) for method in MULTISTEP_METHODS}
)
_STABILITY_FUNCTIONS.update(
    {name: tableau.stability_function for name, tableau in _TABLEAUS.items()}
)


# Grids up to this number of unknowns get the complete spectrum for the check
# of the time step; larger ones the symbol of the operator, at up to
# `_SYMBOL_SAMPLES` wavenumbers, or an estimate with ARPACK, which gives up
# after a limited number of iterations (the check must stay cheap). Of more
# than `_MOST_EIGENVALUES` values, only the outermost are kept.
_DENSE_SIZE = 400
_ARPACK_ITERATIONS = 300
_SYMBOL_SAMPLES = 2**20
_MOST_EIGENVALUES = 4096


def _fourier_mode(shape, theta):
    """The Fourier mode exp(i theta . j) on the grid, j being the index."""
    mode = np.ones(shape, dtype=complex)
    for k, (n, angle) in enumerate(zip(shape, theta)):
        phase = np.exp(1j * angle * np.arange(n))
        mode = mode * phase.reshape([-1 if d == k else 1 for d in range(len(shape))])
    return mode


def _mode_response(operator, shape, theta):
    """What the operator makes of a Fourier mode, divided by the mode: at
    each point the symbol of the stencil of that point."""
    mode = _fourier_mode(shape, theta)
    # the real and the imaginary part one after the other: not every operator
    # takes complex arrays
    result = np.asarray(operator(np.ascontiguousarray(mode.real))) + 1j * np.asarray(
        operator(np.ascontiguousarray(mode.imag))
    )
    return result / mode


def _interior(operator, shape, free):
    """The free points whose stencils do not feel the ends of the grid, as a
    mask, and for each axis whether the operator is periodic along it.

    Applied to an impulse in the middle of the grid, the operator shows how
    far its stencils reach along each axis. An impulse at one end of an
    axis is felt at the other end if the axis is periodic. Along the other
    axes, the points closer to an end than the stencils reach are left out:
    their stencils are one-sided.
    """
    centre = tuple(n // 2 for n in shape)

    def touched(position, k):
        """The indices along axis k that feel an impulse at *position*."""
        impulse = np.zeros(shape)
        impulse[position] = 1
        response = np.abs(np.asarray(operator(impulse)))
        hit = response > 1e-12 * response.max()
        return np.nonzero(hit.any(axis=tuple(d for d in range(len(shape)) if d != k)))[
            0
        ]

    mask = free.reshape(shape).copy()
    periodic = []
    for k, n in enumerate(shape):
        along = touched(centre, k)
        reach = int(np.abs(along - centre[k]).max()) if len(along) else 0
        # one-sided stencils at the start of an axis reach further than the
        # ones in the interior, but not across a grid of this size
        first = centre[:k] + (0,) + centre[k + 1 :]
        last = centre[:k] + (n - 1,) + centre[k + 1 :]
        wraps = n > 4 * reach + 2 and bool(
            np.any(touched(first, k) >= n - reach) or np.any(touched(last, k) < reach)
        )
        periodic.append(wraps)
        if not wraps:
            index = [slice(None)] * len(shape)
            for index[k] in (slice(0, reach), slice(n - reach, n)):
                mask[tuple(index)] = False
    return mask, periodic


def _symbol_values(operator, shape, free):
    """The symbol of the operator at the wavenumbers of the grid, for
    operators with constant coefficients on uniform grids.

    Returns ``(values, exact)`` or None if the operator has no symbol.
    *exact* tells that the values are the eigenvalues of the operator:
    that it maps the modes of the grid to multiples of themselves, as on
    periodic grids without Dirichlet points. Otherwise they are the
    eigenvalues it would have on a periodic grid, which is the von Neumann
    analysis of the stencils in the interior. On very large grids, the
    symbol is sampled at `_SYMBOL_SAMPLES` wavenumbers, and of many values
    the outermost are returned (`_outline`).
    """
    from findiff.analysis import symbol

    # as many wavenumbers per axis as grid points, or evenly fewer; an even
    # number keeps the shortest wave, which is often the one that matters
    shrink = min(1.0, (_SYMBOL_SAMPLES / free.size) ** (1 / len(shape)))
    counts = [n if shrink == 1 else max(2, 2 * int(n * shrink / 2)) for n in shape]
    thetas = np.meshgrid(
        *[2 * np.pi * np.arange(m) / m for m in counts], indexing="ij", sparse=True
    )
    try:
        values = np.asarray(symbol(operator, tuple(thetas)), dtype=complex).reshape(-1)
        # the symbol must be what the operator does to a mode of the grid
        check = tuple(2 * np.pi * max(1, n // 3) / n for n in shape)
        expected = complex(symbol(operator, tuple(np.asarray(t) for t in check)))
        response = _mode_response(operator, shape, check)
        interior, _ = _interior(operator, shape, free)
    except Exception:
        return None
    if not np.all(np.isfinite(values)):
        return None
    agrees = np.abs(response - expected) <= 1e-6 * max(np.abs(values).max(), 1e-300)
    if not interior.any() or not agrees[interior].all():
        return None
    return _outline(values), bool(free.all() and agrees.all())


def _frozen_symbols(operator, shape, free):
    """Von Neumann analysis with frozen coefficients, for operators without
    a symbol (coefficient arrays, non-uniform grids).

    The operator is applied to Fourier modes of the grid; the result
    divided by the mode is, at each point, the symbol of the stencil of
    that point. Stable time steps need these values inside the stability
    region of the method, as they need the eigenvalues there. The points
    next to the ends of the grid are left out. Returns the values that can
    limit a time step, or None if there are none.
    """
    try:
        interior, periodic = _interior(operator, shape, free)
        if not interior.any():
            return None
        # a lattice of wavenumbers with the quarter and the half period on
        # it; along periodic axes, the closest ones that fit the grid
        count = {1: 128, 2: 16}.get(len(shape), 8 if len(shape) == 3 else 4)
        lattice = []
        for n, wraps in zip(shape, periodic):
            waves = np.arange(count) / count
            if wraps:
                waves = np.unique(np.round(waves * n)) / n
            lattice.append(2 * np.pi * waves)
        if not np.iscomplexobj(operator(np.zeros(shape))):
            # a real operator: half of the lattice tells all
            lattice[0] = lattice[0][lattice[0] <= np.pi * (1 + 1e-12)]
        values = []
        for theta in itertools.product(*lattice):
            response = _mode_response(operator, shape, theta)[interior]
            # where the coefficients do not vary, all points tell the same
            scale = max(np.abs(response).max(), 1e-300)
            response = np.unique(np.round(response / scale, 9)) * scale
            values.append(_outline(response, most=1024))
    except Exception:
        return None
    values = _outline(np.concatenate(values))
    return values if len(values) else None


def _outline(values, most=_MOST_EIGENVALUES):
    """Reduces many complex numbers to the ones that can limit a time step.

    Numbers with the same direction in the complex plane leave the
    stability region of a method in the order of their magnitude, and
    complex conjugates leave it together. So of more than *most* numbers,
    those of largest magnitude in each sector of half a degree of the upper
    half plane are kept, with the first and the last direction of each
    sector: methods like forward Euler tell an imaginary number from one
    next to the imaginary axis.
    """
    values = np.asarray(values, dtype=complex).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) <= most:
        return values
    values = values.real + 1j * np.abs(values.imag)
    angle = np.angle(values)
    sector = np.floor(angle * (360 / np.pi)).astype(int)
    keep = []
    for key in (np.abs(values), angle, -angle):
        order = np.lexsort((key, sector))
        keep.append(order[np.append(np.diff(sector[order]) != 0, True)])
    return values[np.unique(np.concatenate(keep))]


def _zero_up_to_rounding(matrix, values, left, right):
    """Which eigenvalues of the matrix cannot be told from zero.

    A multiple eigenvalue zero that lacks eigenvectors, like the one of a
    second derivative without boundary conditions (its powers take a
    polynomial to zero step by step), is computed as a cluster of small
    numbers with arbitrary directions in the complex plane. Their left and
    right eigenvectors are nearly orthogonal, which tells how far rounding
    errors move them: by the rounding error of the matrix divided by the
    product of the eigenvectors, to first order. Only small eigenvalues
    are tested, since the eigenvalues of advection operators on grids that
    are not periodic are all moved that far.
    """
    overlap = np.abs(np.einsum("ij,ij->j", left.conj(), right))
    norm = np.linalg.norm(matrix, 2)
    # rounding errors of a few units in the last place of the matrix
    radius = 4 * np.finfo(float).eps * norm / np.maximum(overlap, 1e-300)
    return (np.abs(values) <= radius) & (np.abs(values) <= 1e-2 * np.abs(values).max())


def _extreme_eigenvalues(operator, shape, fixed, tell_zeros=False):
    """Estimates the eigenvalues of the operator that decide the stability
    of explicit time steps.

    Returns the eigenvalue of largest magnitude first. The values at the
    flat indices *fixed* (the Dirichlet points) are held at zero. Returns
    None if no estimate could be obtained.

    The eigenvalues decide if the matrix of the operator is normal, as on
    periodic grids with constant coefficients or for symmetric matrices. If
    it is not, as for upwind differences on a grid that is not periodic,
    eigenvalues inside the stability region are not enough: errors can
    grow by many orders of magnitude while they cross the grid. The values
    of the von Neumann analysis count as well then: the symbol of the
    stencils in the interior at all wavenumbers (`_von_neumann`).

    On small grids (up to `_DENSE_SIZE` unknowns) all eigenvalues follow,
    computed from the dense matrix, and the values of the von Neumann
    analysis if the matrix is not normal.

    On larger grids, the values of the symbol follow, which are the
    eigenvalues on periodic grids; otherwise the largest eigenvalue found by
    ARPACK is added, which may come from the boundary stencils. Operators
    without a symbol get the values with frozen coefficients in the same
    way, unless they are symmetric: then ARPACK estimates the eigenvalues
    of largest magnitude and of largest imaginary part. ARPACK does not
    converge where many eigenvalues have nearly the same magnitude, as for
    upwind differences, which is why it is not used alone.

    With *tell_zeros*, eigenvalues of the dense matrix that cannot be told
    from zero are returned as zero (`_zero_up_to_rounding`).
    """
    from scipy.sparse.linalg import LinearOperator

    size = int(np.prod(shape))
    free = np.ones(size, dtype=bool)
    free[fixed] = False
    if not free.any():
        return None

    def apply(v):
        u = np.where(free, v.reshape(-1), 0).reshape(shape)
        return np.where(free, np.asarray(operator(u)).reshape(-1), 0)

    rng = np.random.default_rng(0)
    start = np.where(free, rng.standard_normal(size), 0)
    image = apply(start)
    dtype = np.result_type(np.asarray(image).dtype, float)
    if size <= _DENSE_SIZE:
        inds = np.nonzero(free)[0]
        matrix = np.empty((len(inds), len(inds)), dtype=dtype)
        for col, k in enumerate(inds):
            unit = np.zeros(size)
            unit[k] = 1
            matrix[:, col] = apply(unit)[inds]
        if tell_zeros:
            import scipy.linalg

            values, left, right = scipy.linalg.eig(matrix, left=True, right=True)
            values[_zero_up_to_rounding(matrix, values, left, right)] = 0
        else:
            values = np.linalg.eigvals(matrix)
        adjoint = matrix.conj().T
        commutator = np.linalg.norm(matrix @ adjoint - adjoint @ matrix)
        if commutator > 1e-9 * np.linalg.norm(matrix) ** 2:
            found = _von_neumann(operator, shape, free)
            if found is not None:
                values = np.concatenate([values, found[0]])
    else:
        linear = LinearOperator((size, size), matvec=apply, dtype=dtype)
        # a symmetric matrix is normal: its eigenvalues decide
        other = np.where(free, rng.standard_normal(size), 0)
        defect = abs(np.vdot(other, image) - np.vdot(apply(other), start))
        symmetric = defect <= 1e-8 * np.linalg.norm(other) * np.linalg.norm(image)
        found = _symbol_values(operator, shape, free)
        if found is None and not symmetric:
            found = _von_neumann(operator, shape, free)
        if found is not None:
            values, exact = found
            outlier = None if exact else _arpack(linear, start.astype(dtype), "LM")
            if outlier is not None:
                values = np.append(values, outlier)
        else:
            values = []
            for which in ("LM", "LI"):
                value = _arpack(linear, start.astype(dtype), which)
                if value is not None:
                    values.append(value)
                if value is None or abs(value.imag) <= 1e-8 * abs(value):
                    # nothing found, or a real spectrum as for diffusion:
                    # nothing more to check
                    break
            if not values:
                found = _von_neumann(operator, shape, free)
                if found is None:
                    return None
                values = found[0]
    largest = np.argmax(np.abs(values))
    return [complex(values[largest])] + [complex(v) for v in values]


def _von_neumann(operator, shape, free):
    """The values of the von Neumann analysis as ``(values, exact)``: the
    symbol of the operator (`_symbol_values`), or with frozen coefficients
    for operators that have none (`_frozen_symbols`). None if neither can
    be had."""
    found = _symbol_values(operator, shape, free)
    if found is None:
        values = _frozen_symbols(operator, shape, free)
        found = None if values is None else (values, False)
    return found


def _arpack(linear, start, which):
    """The eigenvalue of largest magnitude (``"LM"``) or of largest imaginary
    part (``"LI"``), or None if ARPACK does not find it."""
    from scipy.sparse.linalg import ArpackNoConvergence, eigs

    try:
        values = eigs(
            linear,
            k=1,
            which=which,
            v0=start,
            tol=1.0e-4,
            maxiter=_ARPACK_ITERATIONS,
            return_eigenvectors=False,
        )
    except ArpackNoConvergence as err:
        values = err.eigenvalues
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return complex(values[np.argmax(np.abs(values))])


def _stable_time_step(stability, eigenvalues, dt):
    """The growth factor per step and the largest stable time step up to *dt*.

    A mode may grow as fast as the exact solution does; anything beyond is
    an instability of the method. Returns ``(growth, dt_max)`` for the worst
    of the given eigenvalues, where *dt_max* is None if no time step down to
    ``dt / 1000`` is stable.
    """
    eigenvalues = np.atleast_1d(np.asarray(eigenvalues, dtype=complex))

    def excess(step, modes):
        z = step * modes
        return np.abs(stability(z)) / np.maximum(1.0, np.exp(z.real))

    worst = excess(dt, eigenvalues)
    growth = np.max(worst)
    if growth <= 1 + 1.0e-3:
        return growth, dt
    # The modes that are unstable at dt usually decide; they are tried
    # first, as there may be thousands of eigenvalues.
    unstable = eigenvalues[worst > 1 + 1.0e-9]
    for fraction in np.linspace(1, 0, 1000, endpoint=False):
        step = fraction * dt
        if np.max(excess(step, unstable)) > 1 + 1.0e-9:
            continue
        if np.max(excess(step, eigenvalues)) <= 1 + 1.0e-9:
            return growth, step
    return growth, None


def _warn_if_time_step_unstable(method, operator, shape, bcs, dt, second_order):
    """Warns if the time step is too large for an explicit method (a name or
    a ButcherTableau)."""
    if isinstance(method, ButcherTableau):
        stability, method = method.stability_function, repr(method)
    else:
        stability = _STABILITY_FUNCTIONS.get(method)
    try:
        fixed, _ = _get_dirichlet_data(bcs)
        eigenvalues = _extreme_eigenvalues(operator, shape, fixed)
        if eigenvalues is None or eigenvalues[0] == 0:
            return
        eigenvalue = eigenvalues[0]
        if method == "verlet":
            # u_tt = lambda u is integrated stably if dt^2 |lambda| <= 4. Other
            # than negative real eigenvalues are not stable at all, which
            # the check of the second derivatives reports.
            if eigenvalue.real >= 0 or abs(eigenvalue.imag) > 1e-6 * abs(eigenvalue):
                return
            growth = dt * dt * abs(eigenvalue) / 4
            dt_max = 2 / np.sqrt(abs(eigenvalue)) if growth > 1 + 1.0e-3 else dt
        else:
            # the first-order system of u_tt = lambda u has the eigenvalues
            # +/- sqrt(lambda)
            if second_order:
                root = np.sqrt(eigenvalue)
                modes = [root, -root]
            else:
                modes = eigenvalues
            growth, dt_max = _stable_time_step(stability, modes, dt)
    except Exception:  # the check must never break a solve
        return
    if dt_max is not None and dt_max >= dt:
        return
    if dt_max is None:
        advice = (
            f"No smaller time step makes '{method}' stable for this "
            f"problem. Use another method, e.g. 'crank-nicolson'"
            + ("" if method == "rk4" else " or 'rk4'")
            + "."
        )
    else:
        advice = (
            f"Use a time step of at most {dt_max:.3g} or an implicit "
            f"method ('crank-nicolson', 'backward-euler')."
        )
    warnings.warn(
        f"The time step {dt:.3g} is too large for the explicit method "
        f"'{method}': the solution is unstable and will grow without "
        f"bound. {advice}",
        RuntimeWarning,
        stacklevel=4,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _reject_cell_conditions(bcs, name):
    from findiff.cells import _reject_cell_conditions as reject

    reject(bcs, name)


class TimeDependentPDE(Generic[_Solution]):
    r"""Solve a time-dependent PDE using the Method of Lines.

    Solves problems of the form

    .. math::

        \frac{\partial u}{\partial t} = L(u) + s(t)

    or, if the initial velocity ``v0`` is given, problems of second order in
    time such as the wave equation,

    .. math::

        \frac{\partial^2 u}{\partial t^2} = L(u) + s(t)

    where *L* is a spatial differential operator built with *findiff* and
    *s* an optional source term.

    Parameters
    ----------
    lhs : Expression or callable
        The spatial differential operator *L*. It can also be nonlinear: a
        :class:`~findiff.WENO` derivative or any function ``L(u)`` or
        ``L(u, t)`` that maps the solution array (and the time) to an array
        of the same shape, for example ``lambda u: d2(u) + u * (1 - u)``.
        The explicit methods only apply it; the implicit methods solve a
        nonlinear system in each step with Newton's method, for problems of
        first order in time.
    u0 : ndarray
        Initial condition array with the spatial grid shape. May be complex
        (e.g. for the Schroedinger equation).
    bcs : BoundaryConditions or None
        Spatial boundary conditions applied at each time step. Boundary
        values may be callables ``g(t)`` for time-dependent conditions.
        ``None`` for no boundary conditions of this kind, for example when
        they are imposed by the penalty terms of :class:`~findiff.SBP`
        operators, or on periodic grids.
    t : 1D ndarray
        Time points.  ``t[0]`` is the initial time.
    source : ndarray, callable or None
        Optional source term *s*: an array (constant in time, broadcastable
        to the grid shape) or a callable ``s(t)`` returning such an array.
    v0 : ndarray or None
        Initial velocity :math:`u_t(t_0)`. If given, the problem is of
        second order in time.
    jacobian : callable or None
        For a nonlinear *L* and the implicit methods: a function ``J(u)`` or
        ``J(u, t)`` that returns the Jacobian of *L* as a findiff operator
        (for example ``d2 + (1 - 2 * u) * Identity()``) or as a matrix.
        Without it, the Jacobian is approximated by finite differences (see
        :class:`~findiff.NonlinearPDE`).
    sparsity : Expression, matrix or None
        For the finite difference Jacobian: an operator or a matrix whose
        nonzero entries include those of the Jacobian, typically the linear
        part of *L*. The diagonal always counts as part of the pattern.
    damping : float, ndarray or None
        For problems of second order in time: a damping coefficient
        :math:`\gamma \ge 0`, a number or an array with the shape of the
        grid, that adds :math:`-\gamma\, u_t` to the right hand side,
        :math:`u_{tt} = L(u) - \gamma u_t + s(t)`. Use
        :meth:`PML.damping <findiff.PML.damping>` for a layer that absorbs
        waves at the boundary.
    explicit : callable or None
        A further term :math:`N(u)` or :math:`N(u, t)` of the right hand side,
        :math:`u_t = L(u) + N(u, t) + s(t)`, given as a findiff operator or
        a function. The IMEX methods (``imex-euler``, ``imex-rk2``,
        ``imex-rk3``) treat *L* implicitly and *N* explicitly; all other
        methods treat both alike.
    mass : tuple of 0 and 1, or None
        For a system: 1 for each field whose equation has a time derivative,
        0 for an algebraic equation :math:`0 = L_i(u)`, which holds at all
        times. Algebraic equations need the method ``'backward-euler'``.

    **Systems of equations.** For several coupled fields, pass a
    :class:`~findiff.BlockOperator` (or a function ``L(fields)`` or
    ``L(fields, t)`` that returns a tuple with one array per field) as
    *lhs*, a tuple of initial arrays as *u0* and a tuple with one
    ``BoundaryConditions`` (or None) per field as *bcs*. ``source``,
    ``v0`` and ``damping`` are then tuples with one entry per field, and
    ``explicit`` a block operator or a function of the fields. All methods
    but ``'adi'`` and multigrid are available, and :meth:`solve` returns a
    tuple with one array per field. The fields may live on different grids,
    as on a staggered grid, if each equation lives on the points of its
    field.

    Examples
    --------
    1D heat equation :math:`u_t = D\, u_{xx}`:

        >>> import numpy as np
        >>> from findiff import Diff, BoundaryConditions
        >>> from findiff.ivp import TimeDependentPDE
        >>> nx = 51
        >>> x = np.linspace(0, 1, nx)
        >>> dx = x[1] - x[0]
        >>> L = 0.01 * Diff(0, dx)**2
        >>> u0 = np.sin(np.pi * x)
        >>> bc = BoundaryConditions((nx,))
        >>> bc[0] = 0
        >>> bc[-1] = 0
        >>> t = np.linspace(0, 0.1, 100)
        >>> u_final = TimeDependentPDE(L, u0, bc, t).solve()
        >>> u_final.shape
        (51,)
    """

    _methods = {
        "forward-euler": _ForwardEulerStepper,
        "ssprk3": _SSPRK3Stepper,
        "rk4": _RK4Stepper,
        "backward-euler": _BackwardEulerStepper,
        "crank-nicolson": _CrankNicolsonStepper,
    }

    _second_order_methods = {
        "verlet": _VerletStepper,
        "rk4": _SecondOrderRK4Stepper,
        "backward-euler": _SecondOrderBackwardEulerStepper,
        "crank-nicolson": _SecondOrderCrankNicolsonStepper,
    }

    @overload
    def __init__(
        self: TimeDependentPDE[tuple[np.ndarray, ...]],
        lhs: BlockOperator,
        u0: Sequence[ArrayLike],
        bcs: Sequence[BoundaryConditions | None] | None,
        t: ArrayLike,
        source: Sequence[ArrayLike] | Callable | None = None,
        v0: Sequence[ArrayLike] | None = None,
        jacobian: Callable | None = None,
        sparsity: Any = None,
        explicit: BlockOperator | Callable | None = None,
        damping: ArrayLike | Sequence[ArrayLike] | None = None,
        mass: Sequence[float] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: TimeDependentPDE[tuple[np.ndarray, ...]],
        lhs: Callable[..., Any],
        u0: Sequence[ArrayLike],
        bcs: Sequence[BoundaryConditions | None],
        t: ArrayLike,
        source: Sequence[ArrayLike] | Callable | None = None,
        v0: Sequence[ArrayLike] | None = None,
        jacobian: Callable | None = None,
        sparsity: Any = None,
        explicit: BlockOperator | Callable | None = None,
        damping: ArrayLike | Sequence[ArrayLike] | None = None,
        mass: Sequence[float] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: TimeDependentPDE[np.ndarray],
        lhs: Expression | Callable[..., Any],
        u0: ArrayLike,
        bcs: BoundaryConditions | None,
        t: ArrayLike,
        source: ArrayLike | Callable | None = None,
        v0: ArrayLike | None = None,
        jacobian: Callable | None = None,
        sparsity: Any = None,
        explicit: Callable | None = None,
        damping: ArrayLike | None = None,
    ) -> None: ...

    def __init__(
        self,
        lhs: Any,
        u0: Any,
        bcs: Any,
        t: ArrayLike,
        source: Any = None,
        v0: Any = None,
        jacobian: Callable | None = None,
        sparsity: Any = None,
        explicit: Any = None,
        damping: Any = None,
        mass: Sequence[float] | None = None,
    ) -> None:
        from findiff.operators import Expression
        from findiff.systems import BlockOperator, _StackedProblem

        self._system = None
        self._mass = None
        if isinstance(lhs, BlockOperator) or isinstance(bcs, (list, tuple)):
            system = _StackedProblem(
                lhs, u0, bcs, source, v0, jacobian, sparsity, explicit, damping, mass
            )
            self._system = system
            self._mass = system.mass
            lhs, u0, bcs, source = system.lhs, system.u0, system.bcs, system.source
            v0, jacobian, sparsity = system.v0, system.jacobian, system.sparsity
            explicit, damping = system.explicit, system.damping
            if self._mass is not None and v0 is not None:
                raise ValueError(
                    "`mass` is for systems of first order in time; for second "
                    "order, write the algebraic equations into the operator."
                )
        elif mass is not None:
            raise ValueError(
                "`mass` is for systems of equations (several fields) with "
                "algebraic equations."
            )
        if not callable(lhs):
            raise TypeError(
                "`lhs` must be a findiff operator or a function of the "
                "solution, got %r." % (type(lhs).__name__,)
            )
        self.lhs = lhs
        self.jacobian = jacobian
        self.sparsity = sparsity
        if explicit is not None and not callable(explicit):
            raise TypeError(
                "`explicit` must be a findiff operator or a function of the "
                "solution, got %r." % (type(explicit).__name__,)
            )
        self.explicit = explicit
        self.u0 = _as_numeric_array(u0, "u0")
        if bcs is None:
            from findiff.pde import BoundaryConditions

            bcs = BoundaryConditions(self.u0.shape)
        _reject_cell_conditions(bcs, "TimeDependentPDE")
        self.bcs = bcs
        self.t = np.asarray(t, dtype=float)
        self.source = _make_source(source, self.u0.shape)
        self.v0 = None if v0 is None else _as_numeric_array(v0, "v0")
        if self.v0 is not None and self.v0.shape != self.u0.shape:
            raise ValueError(
                f"v0 shape {self.v0.shape} does not match u0 shape {self.u0.shape}"
            )
        self.damping = None
        if damping is not None:
            if self.v0 is None:
                raise ValueError(
                    "`damping` is for problems of second order in time (pass "
                    "the initial velocity v0); for a first-order problem add "
                    "the term to the operator."
                )
            gamma = _as_numeric_array(damping, "damping")
            if np.iscomplexobj(gamma) or not np.all(np.isfinite(gamma)):
                raise ValueError("`damping` must be real and finite.")
            try:
                self.damping = np.broadcast_to(gamma, self.u0.shape).astype(float)
            except ValueError:
                raise ValueError(
                    "`damping` has the shape %r, which does not fit the grid "
                    "shape %r." % (gamma.shape, self.u0.shape)
                ) from None
        if hasattr(lhs, "output_shape"):
            out = lhs.output_shape(self.u0.shape)
            if out != self.u0.shape:
                raise ValueError(
                    "The operator maps arrays of shape %r to shape %r, but a "
                    "time-dependent PDE needs an operator that keeps the shape. "
                    "On a staggered grid, combine operators to the midpoints "
                    "and back to the nodes." % (self.u0.shape, out)
                )
        if self._system is None:
            _warn_if_unstable(lhs, self.v0 is not None, self.u0.shape)
        elif self._system.block is not None:
            for row in self._system.block.blocks:
                for entry, shape in zip(row, self._system.shapes):
                    if isinstance(entry, Expression):
                        _warn_if_unstable(entry, self.v0 is not None, shape)

        if self.t.ndim != 1 or len(self.t) < 2:
            raise ValueError("t must be a 1D array with at least 2 points")
        if self.u0.shape != bcs.shape:
            raise ValueError(
                f"u0 shape {self.u0.shape} does not match "
                f"BoundaryConditions shape {bcs.shape}"
            )

    def _full_operator(self):
        """The right hand side L(u) + N(u, t) without the source."""
        if self.explicit is None:
            return self.lhs
        from findiff.nonlinear import _with_time

        lhs, explicit = _with_time(self.lhs), _with_time(self.explicit)
        return lambda u, t: np.asarray(lhs(u, t)) + np.asarray(explicit(u, t))

    def solve(
        self,
        method: str | ButcherTableau = "crank-nicolson",
        solver: str | Callable | None = None,
        store_every: int | None = None,
        callback: Callable | None = None,
        filter: Callable | None = None,
        newton_tol: float = 1.0e-10,
        newton_maxiter: int = 20,
        asselin: float | None = None,
        **solver_options: Any,
    ) -> _Solution | MOLSolution[_Solution]:
        """Advance the solution in time.

        Parameters
        ----------
        method : str
            Time integration method:

            - ``'forward-euler'``: explicit first-order.
            - ``'ssprk3'``: explicit third-order strong-stability-preserving
              Runge-Kutta method of Shu and Osher, for TVD, ENO and WENO
              derivatives: it keeps their solutions free of oscillations.
            - ``'rk4'``: explicit fourth-order Runge-Kutta.
            - ``'ssprk2'``, ``'ssprk43'``, ``'ssprk104'``: further explicit
              strong-stability-preserving Runge-Kutta methods, of order 2
              (2 stages), 3 (4 stages) and 4 (10 stages), which allow 1, 2
              and 6 times the time step of forward Euler for TVD schemes.
            - ``'lsrk45'``: the explicit low-storage Runge-Kutta method of
              Carpenter and Kennedy, order 4 with 5 stages, which keeps only
              two arrays and has a long stability interval along the
              imaginary axis.
            - a :class:`~findiff.ButcherTableau`: any explicit Runge-Kutta
              method.
            - ``'backward-euler'``: implicit first-order.
            - ``'crank-nicolson'``: implicit second-order (default).
            - ``'verlet'``: explicit second-order Stoermer-Verlet, only for
              problems of second order in time (``v0`` given).
            - ``'imex-euler'``, ``'imex-rk2'``, ``'imex-rk3'``:
              implicit-explicit Runge-Kutta methods of order 1, 2 and 3 for
              a linear operator *L*, treated implicitly, and the term
              ``explicit``, treated explicitly.
            - ``'adi'``: the alternating direction implicit method of
              Douglas, second order, for operators that are sums of terms
              along single axes and Dirichlet conditions.
            - ``'ab2'``, ``'ab3'``, ``'ab4'``: explicit Adams-Bashforth
              methods of order 2, 3 and 4.
            - ``'bdf2'`` to ``'bdf6'``: implicit backward differentiation
              formulas of order 2 to 6, for stiff problems; also for
              algebraic equations (``mass``).
            - ``'leapfrog'``: the explicit, second-order leapfrog method for
              waves and advection, with the filter ``asselin``.
            - ``'RK45'``, ``'RK23'``, ``'DOP853'``, ``'Radau'``, ``'BDF'``,
              ``'LSODA'``: the integrators of
              ``scipy.integrate.solve_ivp``, with adaptive time steps;
              ``t`` only gives the times of the output. The boundary
              conditions are eliminated. Further keyword arguments such as
              ``rtol`` and ``atol`` (default ``1e-6`` and ``1e-9``) are
              passed to ``solve_ivp``.

            The multistep methods (``'ab*'``, ``'bdf*'``, ``'leapfrog'``)
            need equally spaced times ``t`` and take their first steps with
            RK4 or extrapolated backward Euler. For problems of second order
            in time, ``'forward-euler'``, the IMEX, multistep and ADI methods
            are not available; the other methods are applied to the
            equivalent first-order system.

        solver : str, callable, or None
            Linear solver for implicit methods.  Same interface as
            :meth:`PDE.solve`.  Explicit methods take none and raise an
            error if one is given.
        store_every : int or None
            If ``None`` (default), return only the final solution as an
            *ndarray*.  If an integer *N*, store every *N*-th time step
            and return a :class:`MOLSolution`.  ``store_every=1`` stores
            all steps.
        callback : callable or None
            Called as ``callback(step, t_i, u_i)`` after each time step.
            Return ``False`` to stop early.
        filter : callable or None
            Applied to the solution after each time step, for example a
            :class:`~findiff.Filter` (or several in a row, one for each
            axis: ``lambda u: Fx(Fy(u))``) to remove the short waves that
            central differences do not damp. For problems of second order
            in time, it is applied to the velocity as well. Dirichlet
            boundary values are restored afterwards.
        newton_tol, newton_maxiter
            For implicit methods and a nonlinear operator: Newton's method
            stops in each time step when its last step was smaller than
            `newton_tol` (relative to the largest value of the solution),
            and raises a ``RuntimeError`` if that takes more than
            `newton_maxiter` steps.
        asselin : float or None
            For ``'leapfrog'``: the coefficient :math:`\\nu` of the filter
            of Robert and Asselin, :math:`0 \\le \\nu < 0.5`, which damps
            the computational mode that flips its sign from step to step
            (typically 0.01 to 0.1). None or 0 for no filter.
        \\*\\*solver_options
            Passed to the linear solver (``rtol``, ``maxiter``,
            ``preconditioner``, etc.), or to
            ``scipy.integrate.solve_ivp`` for its integrators.

        Returns
        -------
        ndarray
            Final solution (when ``store_every`` is ``None``); for a system,
            a tuple with one array per field.
        MOLSolution
            Solution container (when ``store_every`` is set). For problems
            of second order in time it also holds the velocities ``v``.

        For a system, ``callback`` receives and ``filter`` receives and
        returns the tuple of fields.

        Warns
        -----
        RuntimeWarning
            If the time step is too large for an explicit method
            (``forward-euler``, the Runge-Kutta and Adams-Bashforth methods,
            ``verlet``, ``leapfrog``), so that the solution would grow without bound; the message states the largest stable
            time step. Also if the solution is not finite.
        """
        system = self._system
        if system is None:
            return self._solve(  # type: ignore[no-any-return]
                method,
                solver,
                store_every,
                callback,
                filter,
                newton_tol,
                newton_maxiter,
                asselin,
                solver_options,
            )
        if method == "adi":
            raise ValueError("ADI is not available for systems of equations.")
        if solver == "multigrid" or solver_options.get("preconditioner") == "multigrid":
            raise ValueError(
                "Multigrid is not available for systems of equations; use the "
                "direct solver, or 'gmres' with preconditioner='ilu'."
            )
        if solver == "fft" or solver_options.get("preconditioner") == "fft":
            raise ValueError(
                "The FFT solver is not available for systems of equations; use "
                "the direct solver, or 'gmres' with preconditioner='ilu'."
            )
        if self._mass is not None and not (
            method == "backward-euler"
            or (isinstance(method, str) and method.startswith("bdf"))
        ):
            raise ValueError(
                "Algebraic equations (a mass of 0) need the method "
                "'backward-euler' or a BDF method ('bdf2' to 'bdf6'), got "
                "%r." % (method,)
            )
        flat_filter = flat_callback = None
        if filter is not None:
            if not callable(filter):
                raise TypeError("`filter` must be callable, got %r." % (filter,))
            from findiff.systems import _join

            def flat_filter(u):
                return _join(filter(system.split(u)), system.shapes, "The filter")

        if callback is not None:

            def flat_callback(step, t_i, u):
                return callback(step, t_i, system.split(u))

        result = self._solve(
            method,
            solver,
            store_every,
            flat_callback,
            flat_filter,
            newton_tol,
            newton_maxiter,
            asselin,
            solver_options,
        )
        if isinstance(result, MOLSolution):
            return MOLSolution(
                result.t,
                system.split_series(result.u),
                None if result.v is None else system.split_series(result.v),
            )
        return system.split(result)  # type: ignore[return-value]

    def _backward_euler_factory(
        self, lhs, shape, solver, solver_options, newton_tol, newton_maxiter
    ):
        """A function that makes backward Euler steppers, for BDF methods."""
        from findiff.nonlinear import _is_linear_operator

        def make():
            if _is_linear_operator(lhs):
                stepper = _BackwardEulerStepper(
                    lhs, shape, self.bcs, solver, solver_options, source=self.source
                )
            else:
                stepper = _NonlinearThetaStepper(
                    lhs,
                    shape,
                    self.bcs,
                    1.0,
                    solver,
                    solver_options,
                    source=self.source,
                    jacobian=self.jacobian,
                    sparsity=self.sparsity,
                    newton_tol=newton_tol,
                    newton_maxiter=newton_maxiter,
                )
            stepper.mass = self._mass
            return stepper

        return make

    def _solve(
        self,
        method,
        solver,
        store_every,
        callback,
        filter,
        newton_tol,
        newton_maxiter,
        asselin,
        solver_options,
    ):
        """solve() for the state vector, a single array."""
        from findiff.integrators import (
            IMEX_METHODS,
            SCIPY_METHODS,
            _ADIStepper,
            _make_imex_stepper,
            solve_with_scipy,
        )
        from findiff.nonlinear import _is_linear_operator

        second_order = self.v0 is not None
        methods = self._second_order_methods if second_order else self._methods
        tableau = None
        if isinstance(method, ButcherTableau):
            tableau = method
        elif not isinstance(method, str):
            raise TypeError(
                "`method` must be a string or a ButcherTableau, got %r." % (method,)
            )
        elif method in _TABLEAUS:
            tableau = _TABLEAUS[method]
        if tableau is not None and second_order:
            raise ValueError(
                "%s is made for problems of first order in time; for problems "
                "of second order use 'verlet', 'rk4' or 'crank-nicolson'."
                % ("'%s'" % method if isinstance(method, str) else repr(method))
            )
        further = list(SCIPY_METHODS)
        if not second_order:
            further += (
                list(IMEX_METHODS) + ["adi"] + list(MULTISTEP_METHODS) + list(_TABLEAUS)
            )
        if tableau is None and method not in methods and method not in further:
            if second_order and method in MULTISTEP_METHODS:
                raise ValueError(
                    "The multistep method '%s' is made for problems of first "
                    "order in time; for problems of second order use 'verlet', "
                    "'rk4' or 'crank-nicolson'." % method
                )
            if second_order and (method in IMEX_METHODS or method == "adi"):
                raise ValueError(
                    "'%s' is made for problems of first order in time; for "
                    "problems of second order use 'verlet', 'rk4', "
                    "'crank-nicolson' or an integrator of SciPy." % method
                )
            if second_order and method == "forward-euler":
                raise ValueError(
                    "'forward-euler' is unstable for problems of second order "
                    "in time; use 'verlet', 'rk4' or 'crank-nicolson'."
                )
            if second_order and method == "ssprk3":
                raise ValueError(
                    "'ssprk3' is made for problems of first order in time; for "
                    "problems of second order use 'verlet', 'rk4' or "
                    "'crank-nicolson'."
                )
            if not second_order and method == "verlet":
                raise ValueError(
                    "'verlet' requires a problem of second order in time "
                    "(pass the initial velocity v0)."
                )
            raise ValueError(
                f"Unknown method '{method}'. Supported: "
                f"{sorted(methods.keys()) + further}"
            )

        if store_every is not None and (
            isinstance(store_every, bool)
            or not isinstance(store_every, numbers.Integral)
            or store_every < 1
        ):
            raise ValueError(
                f"store_every must be None or a positive integer, got {store_every!r}"
            )

        if asselin is not None:
            if method != "leapfrog":
                raise ValueError("`asselin` is a parameter of the method 'leapfrog'.")
            if not 0 <= asselin < 0.5:
                raise ValueError(
                    "The Asselin filter needs 0 <= asselin < 0.5, got %r." % (asselin,)
                )
        if method in MULTISTEP_METHODS and len(self.t) > 2:
            steps = np.diff(self.t)
            if not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
                raise ValueError(
                    "The multistep method '%s' needs equally spaced times `t`; "
                    "use a one-step method such as 'rk4' or 'crank-nicolson' "
                    "for varying time steps." % method
                )

        shape = self.bcs.shape
        if filter is not None and not callable(filter):
            raise TypeError("`filter` must be callable, got %r." % (filter,))
        lhs = self._full_operator()

        if method in SCIPY_METHODS:
            if solver is not None or callback is not None or filter is not None:
                raise ValueError(
                    "The integrators of SciPy choose their own time steps: "
                    "`solver`, `callback` and `filter` are not used with them. "
                    "Options such as rtol and atol are passed to "
                    "scipy.integrate.solve_ivp."
                )
            return solve_with_scipy(self, lhs, method, store_every, solver_options)

        if method in IMEX_METHODS:
            if not _is_linear_operator(self.lhs):
                raise ValueError(
                    "The IMEX methods treat `lhs` implicitly and need it to be "
                    "a linear findiff operator; pass nonlinear terms as "
                    "`explicit`."
                )
            stepper = _make_imex_stepper()(
                self.lhs,
                shape,
                self.bcs,
                solver,
                solver_options,
                self.source,
                self.explicit,
                method,
            )
        elif method == "adi":
            if self.explicit is not None or solver is not None or solver_options:
                raise ValueError(
                    "ADI solves its one-dimensional systems directly and takes "
                    "neither `explicit` terms nor a `solver`."
                )
            stepper = _ADIStepper(self.lhs, shape, self.bcs, self.source)
        elif (
            tableau is not None
            or method in ("forward-euler", "ssprk3", "rk4", "verlet")
            or (method in MULTISTEP_METHODS and not method.startswith("bdf"))
        ):
            if solver is not None or solver_options:
                raise ValueError(
                    f"solver and solver_options are not used with "
                    f"explicit method {method!r}"
                )
            if method == "ssprk104":
                stepper = _SSPRK104Stepper(lhs, shape, self.bcs, source=self.source)
            elif method == "lsrk45":
                stepper = _LowStorageStepper(
                    lhs, shape, self.bcs, source=self.source, coefficients=_LSRK45
                )
            elif tableau is not None:
                stepper = _ButcherStepper(
                    lhs, shape, self.bcs, source=self.source, tableau=tableau
                )
            elif method == "leapfrog":
                stepper = _LeapfrogStepper(
                    lhs, shape, self.bcs, source=self.source, asselin=asselin or 0.0
                )
            elif method.startswith("ab"):
                stepper = _AdamsBashforthStepper(
                    lhs, shape, self.bcs, source=self.source, order=int(method[-1])
                )
            else:
                stepper = methods[method](lhs, shape, self.bcs, source=self.source)
            if len(self.t) > 1 and _is_linear(lhs):
                _warn_if_time_step_unstable(
                    method,
                    lhs,
                    shape,
                    self.bcs,
                    float(np.max(np.abs(np.diff(self.t)))),
                    second_order,
                )
        elif method.startswith("bdf"):
            stepper = _BDFStepper(
                self._backward_euler_factory(
                    lhs, shape, solver, solver_options, newton_tol, newton_maxiter
                ),
                int(method[-1]),
            )
        elif _is_linear_operator(lhs):
            stepper = methods[method](
                lhs,
                shape,
                self.bcs,
                solver,
                solver_options,
                source=self.source,
            )
        else:
            if second_order:
                raise ValueError(
                    "The implicit methods need a linear operator for problems "
                    "of second order in time; for a nonlinear one use "
                    "'verlet' or 'rk4'."
                )
            stepper = _NonlinearThetaStepper(
                lhs,
                shape,
                self.bcs,
                1.0 if method == "backward-euler" else 0.5,
                solver,
                solver_options,
                source=self.source,
                jacobian=self.jacobian,
                sparsity=self.sparsity,
                newton_tol=newton_tol,
                newton_maxiter=newton_maxiter,
            )

        if self.damping is not None:
            stepper.damping = self.damping
        if self._mass is not None:
            stepper.mass = self._mass

        # Time-stepping loop
        nt = len(self.t)
        u = self.u0.copy()
        dirichlet_inds, _ = _get_dirichlet_data(self.bcs)
        bc_values = _BCValues(self.bcs, dirichlet_inds)
        u = _apply_dirichlet(u, dirichlet_inds, bc_values(self.t[0]))
        if len(_bc_rows(self.bcs)) != len(dirichlet_inds):
            # Neumann and Robin conditions: initial values that do not
            # fulfil the discrete conditions leave an error of first order
            # in the time step behind
            u = _consistent_start(u, self.bcs, self.t[0])

        def bc_rates(t):
            """The time derivative of the Dirichlet values: u_t there."""
            if bc_values._static is not None:
                return 0.0
            step = 1e-6 * max(1.0, abs(t))
            later, earlier = (
                np.asarray(bc_values(t + step)),
                np.asarray(bc_values(t - step)),
            )
            return (later - earlier) / (2 * step)

        # At Dirichlet points u follows the boundary values, so u_t is their
        # time derivative there. The steppers integrate L(u) + s at these
        # points instead, which no other value depends on.
        v = None
        if second_order:
            v = _apply_dirichlet(self.v0.copy(), dirichlet_inds, bc_rates(self.t[0]))

        if store_every is not None:
            stored_t = [self.t[0]]
            stored_u = [u.copy()]
            stored_v = [v.copy()] if second_order else None

        def store(t_i):
            stored_t.append(t_i)
            stored_u.append(u.copy())
            if second_order:
                stored_v.append(v.copy())

        def solution():
            return MOLSolution(stored_t, stored_u, stored_v)

        for i in range(1, nt):
            dt = self.t[i] - self.t[i - 1]
            if second_order:
                u, v = stepper.step((u, v), self.t[i - 1], dt)
                rates = bc_rates(self.t[i])
                v = _apply_dirichlet(v, dirichlet_inds, rates)
            else:
                u = stepper.step(u, self.t[i - 1], dt)
            if filter is not None:
                u = _apply_dirichlet(filter(u), dirichlet_inds, bc_values(self.t[i]))
                if getattr(stepper, "_last", None) is not None:
                    # a filter may change u in place: the acceleration that
                    # Verlet keeps for the next step belongs to other values
                    stepper._last = None
                if second_order:
                    v = _apply_dirichlet(filter(v), dirichlet_inds, rates)

            if store_every is not None and i % store_every == 0:
                store(self.t[i])

            if callback is not None:
                result = callback(i, self.t[i], u)
                if result is False or (isinstance(result, np.bool_) and not result):
                    if store_every is not None:
                        # Ensure the last computed step is stored
                        if stored_t[-1] != self.t[i]:
                            store(self.t[i])
                        return solution()
                    return u.copy()

        if not np.all(np.isfinite(u)):
            warnings.warn(
                "The solution contains values that are not finite. The time "
                "stepping is unstable; use a smaller time step or an "
                "implicit method ('crank-nicolson', 'backward-euler').",
                RuntimeWarning,
                stacklevel=3,
            )

        if store_every is not None:
            # Ensure the final step is always stored
            if stored_t[-1] != self.t[-1]:
                store(self.t[-1])
            return solution()

        return u.copy()
