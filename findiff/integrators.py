"""More time integrators for :class:`~findiff.TimeDependentPDE`.

- The adaptive and stiff integrators of SciPy (``scipy.integrate.solve_ivp``):
  the boundary conditions are eliminated, so that the unknowns are the
  values at the other grid points and the problem is a system of ordinary
  differential equations.
- Implicit-explicit (IMEX) Runge-Kutta methods for ``u_t = L u + N(u, t)``
  with a stiff linear part ``L`` and a nonstiff, possibly nonlinear part
  ``N``.
- The alternating direction implicit (ADI) method of Douglas for operators
  that are sums of terms along single axes, such as the Laplacian: each
  step solves only one-dimensional systems.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

# The integrators of scipy.integrate.solve_ivp; the last three are implicit
# and use the Jacobian.
SCIPY_METHODS = ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA")
_STIFF_SCIPY_METHODS = ("Radau", "BDF", "LSODA")


class _BoundaryElimination:
    """Expresses the values at the boundary points by those at the other
    points: the boundary conditions B u = g(t) in the rows of the boundary
    points give u_b = B_bb^{-1} (g(t) - B_bi u_i)."""

    def __init__(self, bcs, size):
        from findiff.ivp import _bc_rows, _BCValues

        self.size = size
        self.rows = _bc_rows(bcs)
        mask = np.ones(size, dtype=bool)
        mask[self.rows] = False
        self.inner = np.nonzero(mask)[0]
        self._values = _BCValues(bcs, self.rows)
        self._lu = None
        self._correction = None
        if len(self.rows):
            B = sparse.csr_matrix(bcs.lhs)[self.rows]
            self.B_bb = sparse.csc_matrix(B[:, self.rows])
            self.B_bi = sparse.csr_matrix(B[:, self.inner])
            try:
                self._lu = splu(self.B_bb)
            except RuntimeError:
                raise ValueError(
                    "The boundary conditions do not determine the values at "
                    "the boundary points from the other values, so they "
                    "cannot be eliminated."
                ) from None

    def complex_values(self, t):
        """Whether the boundary values at time t are complex."""
        return bool(len(self.rows)) and np.iscomplexobj(np.asarray(self._values(t)))

    def boundary_values(self, inner, t):
        """The values at the boundary points for the values `inner` at the
        other points (flat arrays)."""
        if self._lu is None:
            return np.zeros(0)
        g = np.asarray(self._values(t))
        rhs = g - self.B_bi @ inner
        if np.iscomplexobj(rhs):
            return self._lu.solve(rhs.real) + 1j * self._lu.solve(rhs.imag)
        return self._lu.solve(rhs)

    def boundary_rates(self, inner_rate, t):
        """The time derivative of the boundary values, for the time
        derivative `inner_rate` of the other values."""
        if self._lu is None:
            return np.zeros(0)
        step = 1e-6 * max(1.0, abs(t))
        g_rate = (
            np.asarray(self._values(t + step)) - np.asarray(self._values(t - step))
        ) / (2 * step)
        rhs = g_rate - self.B_bi @ inner_rate
        if np.iscomplexobj(rhs):
            return self._lu.solve(rhs.real) + 1j * self._lu.solve(rhs.imag)
        return self._lu.solve(rhs)

    def complete(self, inner, t, dtype=None):
        """The full flat vector from the values at the inner points."""
        boundary = self.boundary_values(inner, t)
        dtype = dtype or np.result_type(inner.dtype, boundary.dtype, float)
        u = np.empty(self.size, dtype=dtype)
        u[self.inner] = inner
        u[self.rows] = boundary
        return u

    def enforce(self, u, t):
        """Sets the boundary values of the flat vector u."""
        u = np.array(u, copy=True)
        boundary = self.boundary_values(u[self.inner], t)
        if np.iscomplexobj(boundary) and not np.iscomplexobj(u):
            u = u.astype(complex)
        u[self.rows] = boundary
        return u

    def reduce_jacobian(self, J):
        """The Jacobian with respect to the inner values, given the Jacobian
        J of the full right hand side: J_ii - J_ib B_bb^{-1} B_bi."""
        J = sparse.csr_matrix(J)
        J_ii = J[self.inner][:, self.inner]
        if self._lu is None:
            return sparse.csc_matrix(J_ii)
        J_ib = J[self.inner][:, self.rows]
        if self._correction is None:
            from scipy.sparse.linalg import spsolve

            # B_bb^{-1} B_bi, sparse: the boundary conditions are local
            correction = spsolve(self.B_bb, sparse.csc_matrix(self.B_bi))
            self._correction = sparse.csr_matrix(correction).reshape(
                (len(self.rows), len(self.inner))
            )
        return sparse.csc_matrix(J_ii - J_ib @ self._correction)


def solve_with_scipy(pde, lhs, method, store_every, options):
    """Integrates the problem with scipy.integrate.solve_ivp and returns the
    solution at the times of pde.t (all of them, or every store_every-th).
    `lhs` is the whole operator of the right hand side."""
    from scipy.integrate import solve_ivp

    from findiff.ivp import MOLSolution
    from findiff.nonlinear import _is_linear_operator, _Jacobian, _with_time

    shape = pde.u0.shape
    size = int(np.prod(shape))
    eliminate = _BoundaryElimination(pde.bcs, size)
    inner = eliminate.inner
    operator = _with_time(lhs)
    source = pde.source
    second_order = pde.v0 is not None
    t = pde.t

    linear = _is_linear_operator(lhs)
    matrix = sparse.csr_matrix(lhs.matrix(shape)) if linear else None

    def rate_full(u_full, time):
        u = u_full.reshape(shape)
        if matrix is not None:
            rate = (matrix @ u_full).reshape(shape)
        else:
            rate = np.asarray(operator(u, time))
        if source is not None:
            rate = rate + source(time)
        return np.asarray(rate).reshape(-1)

    n_inner = len(inner)
    complex_data = (
        np.iscomplexobj(pde.u0)
        or (second_order and np.iscomplexobj(pde.v0))
        or eliminate.complex_values(t[0])
        or (source is not None and np.iscomplexobj(source(t[0])))
        # an operator with complex coefficients, e.g. the Schroedinger
        # equation with real initial values
        or np.iscomplexobj(rate_full(np.asarray(pde.u0).reshape(-1), t[0]))
    )
    dtype = complex if complex_data else float

    gamma = None if pde.damping is None else pde.damping.reshape(-1)[inner]
    if second_order:

        def fun(time, y):
            u_full = eliminate.complete(y[:n_inner], time, dtype)
            acceleration = rate_full(u_full, time)[inner]
            if gamma is not None:
                acceleration = acceleration - gamma * y[n_inner:]
            return np.concatenate([y[n_inner:], acceleration])

        y0 = np.concatenate(
            [pde.u0.reshape(-1)[inner], pde.v0.reshape(-1)[inner]]
        ).astype(dtype)
    else:

        def fun(time, y):
            return rate_full(eliminate.complete(y, time, dtype), time)[inner]

        y0 = pde.u0.reshape(-1)[inner].astype(dtype)

    kwargs = {"rtol": 1.0e-6, "atol": 1.0e-9}
    kwargs.update(options)
    if method in _STIFF_SCIPY_METHODS:
        if matrix is not None:
            reduced = eliminate.reduce_jacobian(matrix)
            jac_inner = lambda time, y: reduced  # noqa: E731
        else:
            jacobian = _Jacobian(operator, shape, pde.jacobian, pde.sparsity)

            def jac_inner(time, y):
                u_full = eliminate.complete(y[:n_inner], time, dtype)
                return eliminate.reduce_jacobian(jacobian(u_full.reshape(shape), time))

        if second_order:
            zero = sparse.csr_matrix((n_inner, n_inner))
            eye = sparse.eye(n_inner, format="csr")
            friction = zero if gamma is None else sparse.diags(-gamma, format="csr")

            def jac(time, y):
                return sparse.bmat(
                    [[zero, eye], [jac_inner(time, y), friction]], format="csc"
                )

        else:
            jac = jac_inner
        if method == "LSODA":
            # LSODA takes dense Jacobians only
            sparse_jac = jac
            jac = lambda time, y: sparse_jac(time, y).toarray()  # noqa: E731
        kwargs.setdefault("jac", jac)

    t_eval = t if store_every is None else t[::store_every]
    if t_eval[-1] != t[-1]:
        t_eval = np.append(t_eval, t[-1])
    result = solve_ivp(fun, (t[0], t[-1]), y0, method=method, t_eval=t_eval, **kwargs)
    if not result.success:
        raise RuntimeError(
            "The integrator '%s' of SciPy failed: %s" % (method, result.message)
        )

    def full(column, time):
        u_full = eliminate.complete(column[:n_inner], time, dtype)
        return u_full.reshape(shape)

    def velocity(column, time):
        v_inner = column[n_inner:]
        v = np.empty(size, dtype=np.result_type(v_inner.dtype, float))
        v[inner] = v_inner
        v[eliminate.rows] = eliminate.boundary_rates(v_inner, time)
        return v.reshape(shape)

    us = [full(result.y[:, k], time) for k, time in enumerate(result.t)]
    vs = (
        [velocity(result.y[:, k], time) for k, time in enumerate(result.t)]
        if second_order
        else None
    )
    if store_every is None:
        return us[-1]
    return MOLSolution(list(result.t), us, vs)


# ---------------------------------------------------------------------------
# IMEX Runge-Kutta methods
# ---------------------------------------------------------------------------


def _ars222():
    gamma = 1 - 1 / np.sqrt(2)
    delta = 1 - 1 / (2 * gamma)
    implicit = np.array([[0, 0, 0], [0, gamma, 0], [0, 1 - gamma, gamma]])
    explicit = np.array([[0, 0, 0], [gamma, 0, 0], [delta, 1 - delta, 0]])
    return implicit, implicit[-1], explicit, explicit[-1], np.array([0, gamma, 1])


def _ars343():
    gamma = 0.4358665215084590
    b1 = -1.5 * gamma**2 + 4 * gamma - 0.25
    b2 = 1.5 * gamma**2 - 5 * gamma + 1.25
    implicit = np.array(
        [
            [0, 0, 0, 0],
            [0, gamma, 0, 0],
            [0, (1 - gamma) / 2, gamma, 0],
            [0, b1, b2, gamma],
        ]
    )
    explicit = np.array(
        [
            [0, 0, 0, 0],
            [gamma, 0, 0, 0],
            [0.3212788860286278, 0.3966543747256017, 0, 0],
            [-0.1058582960718797, 0.5529291480359398, 0.5529291480359398, 0],
        ]
    )
    weights = np.array([0, b1, b2, gamma])
    return (
        implicit,
        weights,
        explicit,
        weights,
        np.array([0, gamma, (1 + gamma) / 2, 1]),
    )


def _imex_euler():
    implicit = np.array([[0, 0], [0, 1.0]])
    explicit = np.array([[0, 0], [1.0, 0]])
    return implicit, implicit[-1], explicit, explicit[-1], np.array([0, 1.0])


# Butcher tableaux (A_implicit, b_implicit, A_explicit, b_explicit, c); the
# implicit parts have the same diagonal in all implicit stages, so that one
# factorization serves all of them.
IMEX_METHODS = {
    "imex-euler": _imex_euler,
    "imex-rk2": _ars222,
    "imex-rk3": _ars343,
}


def _make_imex_stepper():
    from findiff.ivp import _ImplicitStepper

    class _IMEXStepper(_ImplicitStepper):
        """An IMEX Runge-Kutta step for u_t = L u + s(t) + N(u, t): L and s
        are treated implicitly, N explicitly."""

        def __init__(
            self, operator, shape, bcs, solver, solver_options, source, explicit, name
        ):
            from findiff.nonlinear import _with_time

            implicit, b_implicit, explicit_a, b_explicit, c = IMEX_METHODS[name]()
            gamma = implicit[1, 1]
            super().__init__(
                operator,
                shape,
                bcs,
                theta=gamma,
                solver=solver,
                solver_options=solver_options,
                source=source,
            )
            self.tableau = (implicit, b_implicit, explicit_a, b_explicit, c)
            self.explicit = None if explicit is None else _with_time(explicit)
            self.eliminate = _BoundaryElimination(bcs, int(np.prod(shape)))

        def _implicit_rate(self, u_flat, t):
            rate = self._L_mat @ u_flat
            if self.source is not None:
                rate = rate + self.source(t).reshape(-1)
            return rate

        def _explicit_rate(self, u_flat, t):
            if self.explicit is None:
                return np.zeros_like(u_flat)
            return np.asarray(self.explicit(u_flat.reshape(self.shape), t)).reshape(-1)

        def step(self, u, t, dt):
            if self._cached_dt is None or not np.isclose(
                dt, self._cached_dt, rtol=self._DT_RTOL, atol=0
            ):
                self._build_system(dt)
                self._cached_dt = dt
            implicit, b_implicit, explicit_a, b_explicit, c = self.tableau
            u_flat = u.reshape(-1)
            stages = len(c)
            k_implicit, k_explicit = [], []
            for i in range(stages):
                t_i = t + c[i] * dt
                rhs = u_flat.copy()
                for j in range(i):
                    rhs = rhs + dt * (
                        implicit[i, j] * k_implicit[j]
                        + explicit_a[i, j] * k_explicit[j]
                    )
                if implicit[i, i] == 0:
                    stage = self.eliminate.enforce(rhs, t_i) if i else u_flat
                else:
                    if self.source is not None:
                        rhs = rhs + dt * implicit[i, i] * self.source(t_i).reshape(-1)
                    rhs = self._set_bc_values(np.array(rhs, copy=True), t_i)
                    stage = np.asarray(self._solve_linear_system(self._A, rhs))
                k_implicit.append(self._implicit_rate(stage, t_i))
                k_explicit.append(self._explicit_rate(stage, t_i))
            u_new = u_flat + dt * sum(
                b_implicit[j] * k_implicit[j] + b_explicit[j] * k_explicit[j]
                for j in range(stages)
            )
            return self.eliminate.enforce(u_new, t + dt).reshape(self.shape)

    return _IMEXStepper


# ---------------------------------------------------------------------------
# ADI
# ---------------------------------------------------------------------------


def _terms(expr):
    """The terms of a sum of operators, with numbers and fields multiplied
    into the sums they stand in front of."""
    from findiff.operators import Add, FieldOperator, Mul
    from findiff.vector import Laplacian

    if isinstance(expr, Add):
        return _terms(expr.left) + _terms(expr.right)
    if isinstance(expr, Laplacian):
        return list(expr._parts)
    if isinstance(expr, Mul) and isinstance(expr.left, FieldOperator):
        inner = _terms(expr.right)
        if len(inner) > 1:
            return [Mul(expr.left, term) for term in inner]
    return [expr]


def _axes(expr):
    from findiff.operators import Diff

    if isinstance(expr, Diff):
        return {expr.dim}
    found = set()
    for child in getattr(expr, "children", []):
        found |= _axes(child)
    return found


def split_by_axis(operator, ndim):
    """Splits a linear operator into a sum of operators along single axes,
    one for each axis (None for axes without terms). Terms without
    derivatives go to the first operator."""
    parts = [None] * ndim
    pointwise = []
    for term in _terms(operator):
        axes = _axes(term)
        if len(axes) > 1:
            raise ValueError(
                "ADI needs an operator that is a sum of terms along single axes, "
                "but %s has derivatives along the axes %s. Mixed derivatives "
                "cannot be split." % (term, sorted(axes))
            )
        if not axes:
            pointwise.append(term)
            continue
        axis = axes.pop()
        parts[axis] = term if parts[axis] is None else parts[axis] + term
    for term in pointwise:
        first = next((k for k, p in enumerate(parts) if p is not None), 0)
        parts[first] = term if parts[first] is None else parts[first] + term
    return parts


class _ADIStepper:
    r"""The ADI method of Douglas with :math:`\theta = 1/2`:

    .. math::
        Y_0 = u^n + \Delta t\,(A u^n + \bar s), \qquad
        (I - \theta \Delta t A_j) Y_j = Y_{j-1} - \theta \Delta t A_j u^n,

    for the axes :math:`j = 1, \dots, d`, and :math:`u^{n+1} = Y_d`, with
    the source :math:`\bar s` averaged over the step. Each system couples
    only the points along one axis. Boundary values are those of the new
    time, set in each stage.
    """

    _DT_RTOL = 1e-10
    theta = 0.5

    def __init__(self, operator, shape, bcs, source=None):
        from findiff.ivp import _bc_rows, _BCValues, _get_dirichlet_data
        from findiff.nonlinear import _is_linear_operator

        if not _is_linear_operator(operator):
            raise ValueError("ADI needs a linear findiff operator.")
        self.shape = tuple(shape)
        self.source = source
        rows = _bc_rows(bcs)
        dirichlet, _ = _get_dirichlet_data(bcs)
        if len(dirichlet) != len(rows):
            raise ValueError(
                "ADI supports Dirichlet boundary conditions only; for Neumann "
                "or Robin conditions use 'crank-nicolson'."
            )
        self.rows = rows
        self._bc_values = _BCValues(bcs, rows)
        parts = split_by_axis(operator, len(self.shape))
        self.parts = [
            sparse.csr_matrix(p.matrix(self.shape)) for p in parts if p is not None
        ]
        self.full = sum(self.parts[1:], self.parts[0])
        self._cached_dt = None
        self._factors = None

    def _build(self, dt):
        size = int(np.prod(self.shape))
        eye = sparse.eye(size, format="csr")
        keep = np.ones(size)
        keep[self.rows] = 0
        self._factors = []
        for part in self.parts:
            A = eye - self.theta * dt * part
            A = sparse.diags(keep) @ A + sparse.diags(1 - keep)
            self._factors.append(splu(sparse.csc_matrix(A)))

    def step(self, u, t, dt):
        if self._cached_dt is None or not np.isclose(
            dt, self._cached_dt, rtol=self._DT_RTOL, atol=0
        ):
            self._build(dt)
            self._cached_dt = dt
        u_flat = u.reshape(-1)
        rate = self.full @ u_flat
        if self.source is not None:
            rate = rate + 0.5 * (
                self.source(t).reshape(-1) + self.source(t + dt).reshape(-1)
            )
        y = u_flat + dt * rate
        values = self._bc_values(t + dt)
        complex_values = np.iscomplexobj(y) or np.iscomplexobj(values)
        for part, lu in zip(self.parts, self._factors):
            rhs = y - self.theta * dt * (part @ u_flat)
            if complex_values:
                rhs = rhs.astype(complex)
            rhs[self.rows] = values
            if np.iscomplexobj(rhs):
                y = lu.solve(rhs.real) + 1j * lu.solve(rhs.imag)
            else:
                y = lu.solve(rhs)
        return y.reshape(self.shape)
