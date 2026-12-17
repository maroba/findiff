import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.optimize import brentq

import findiff.nonlinear as nonlinear
from findiff import (
    PDE,
    WENO,
    BoundaryConditions,
    Diff,
    Identity,
    Laplacian,
    NonlinearPDE,
    TimeDependentPDE,
)


def bratu_setup(n=101, lam=1.0):
    x = np.linspace(0, 1, n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    return x, d2, bc, (lambda u: d2(u) + lam * np.exp(u))


def bratu_exact(x, lam=1.0, upper=False):
    """u = -2 log(cosh((x - 1/2) theta / 2) / cosh(theta / 4)) with
    theta = sqrt(2 lam) cosh(theta / 4)."""

    def equation(th):
        return th - np.sqrt(2 * lam) * np.cosh(th / 4)

    theta = brentq(equation, 4.0, 20.0) if upper else brentq(equation, 0.0, 4.0)
    return -2 * np.log(np.cosh((x - 0.5) * theta / 2) / np.cosh(theta / 4))


def test_bratu_lower_branch_is_of_second_order_and_newton_quadratic():
    errors = []
    for n in (41, 81):
        x, d2, bc, lhs = bratu_setup(n)
        pde = NonlinearPDE(
            lhs, 0, bc, jacobian=lambda u, d2=d2: d2 + np.exp(u) * Identity()
        )
        u = pde.solve(np.zeros_like(x))
        errors.append(np.abs(u - bratu_exact(x)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.05)
    norms = pde.residual_norms
    assert norms[-1] < 1e-9 * norms[0]
    # quadratic convergence: each residual about the square of the last
    assert norms[2] < 10 * norms[1] ** 2 / norms[0]
    assert len(norms) <= 6


def test_bratu_upper_branch_from_another_initial_guess():
    x, d2, bc, lhs = bratu_setup(201)
    pde = NonlinearPDE(lhs, 0, bc, jacobian=lambda u: d2 + np.exp(u) * Identity())
    u = pde.solve(14 * x * (1 - x))
    exact = bratu_exact(x, upper=True)
    assert u.max() > 4
    assert np.abs(u - exact).max() < 2e-3 * exact.max()


@pytest.mark.parametrize("variant", ["operator", "sparse", "dense", "sparsity", "auto"])
def test_ways_to_get_the_jacobian_agree(variant):
    x, d2, bc, lhs = bratu_setup(51)
    matrix = sparse.csr_matrix(d2.matrix(x.shape))
    kwargs = {
        "operator": dict(jacobian=lambda u: d2 + np.exp(u) * Identity()),
        "sparse": dict(jacobian=lambda u: matrix + sparse.diags(np.exp(u))),
        "dense": dict(jacobian=lambda u: matrix.toarray() + np.diag(np.exp(u))),
        "sparsity": dict(sparsity=d2),
        "auto": dict(),
    }[variant]
    u = NonlinearPDE(lhs, 0, bc, **kwargs).solve(0 * x)
    np.testing.assert_allclose(u, bratu_exact(x), atol=5e-5)


def test_sparsity_as_matrix_and_finite_difference_jacobian():
    x, d2, bc, lhs = bratu_setup(31)
    pattern = d2.matrix(x.shape) != 0
    jac = nonlinear._Jacobian(lambda u, t: lhs(u), x.shape, sparsity=pattern)
    u = np.sin(x)
    exact = d2.matrix(x.shape).toarray() + np.diag(np.exp(u))
    np.testing.assert_allclose(jac(u).toarray(), exact, rtol=1e-5, atol=1e-4)
    # one evaluation for each group of columns: 5 groups for 3 to 4 points
    assert len(jac._groups) <= 5


def test_linear_operator_needs_one_newton_step():
    x, d2, bc, _ = bratu_setup(21)
    pde = NonlinearPDE(d2, np.ones_like(x), bc)
    u = pde.solve(0)
    np.testing.assert_allclose(u, PDE(d2, np.ones_like(x), bc).solve(), atol=1e-12)
    assert len(pde.residual_norms) <= 3


def test_two_dimensions_with_neumann_conditions():
    # u_xx + u_yy - u^3 = f with u = cos(pi x) cos(pi y) + 2, du/dn = 0
    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.cos(np.pi * X) * np.cos(np.pi * Y) + 2
    f = -2 * np.pi**2 * (exact - 2) - exact**3
    lap = Laplacian(h=[h, h])
    bc = BoundaryConditions(X.shape)
    dx, dy = Diff(0, h), Diff(1, h)
    bc[0, :], bc[-1, :] = (dx, 0), (dx, 0)
    bc[:, 0], bc[:, -1] = (dy, 0), (dy, 0)
    pde = NonlinearPDE(lambda u: lap(u) - u**3, f, bc, sparsity=lap)
    u = pde.solve(np.full(X.shape, 2.0))
    assert np.abs(u - exact).max() < 5e-3


def test_iterative_and_custom_linear_solvers():
    x, d2, bc, lhs = bratu_setup(51)
    jac = dict(jacobian=lambda u: d2 + np.exp(u) * Identity())
    direct = NonlinearPDE(lhs, 0, bc, **jac).solve(0 * x)
    gmres = NonlinearPDE(lhs, 0, bc, **jac).solve(
        0 * x, solver="gmres", preconditioner="ilu", rtol=1e-12
    )
    np.testing.assert_allclose(gmres, direct, atol=1e-9)
    custom = NonlinearPDE(lhs, 0, bc, **jac).solve(
        0 * x, solver=lambda A, b: sparse.linalg.spsolve(A, b)
    )
    np.testing.assert_allclose(custom, direct, atol=1e-12)
    with_info = NonlinearPDE(lhs, 0, bc, **jac).solve(
        0 * x,
        solver=lambda A, b, M=None: (sparse.linalg.spsolve(A, b), 0),
        preconditioner=sparse.linalg.LinearOperator((51, 51), matvec=lambda v: v),
    )
    np.testing.assert_allclose(with_info, direct, atol=1e-12)
    with pytest.raises(RuntimeError, match="did not converge"):
        NonlinearPDE(lhs, 0, bc, **jac).solve(0 * x, solver=lambda A, b: (b, 1))


def test_no_solution_beyond_the_turning_point():
    # the Bratu problem has no solution for lambda > 3.51
    x, d2, bc, lhs = bratu_setup(41, lam=4.0)
    pde = NonlinearPDE(lhs, 0, bc, jacobian=lambda u: d2 + 4 * np.exp(u) * Identity())
    with pytest.raises(RuntimeError, match="did not converge in 30"):
        with np.errstate(all="ignore"):
            pde.solve(0 * x, maxiter=30)


def test_singular_jacobian_is_reported():
    x = np.linspace(0, 1, 11)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0] = 0  # one condition is missing
    with pytest.warns(RuntimeWarning, match="Jacobian is singular"):
        try:
            NonlinearPDE(lambda u: d2(u) + u**2, 1, bc).solve(0 * x, maxiter=2)
        except RuntimeError:
            pass


def test_errors():
    x, d2, bc, lhs = bratu_setup(11)
    with pytest.raises(TypeError, match="`lhs` must be a function"):
        NonlinearPDE(d2.matrix(x.shape), 0, bc)
    with pytest.raises(TypeError, match="`jacobian` must be a function"):
        NonlinearPDE(lhs, 0, bc, jacobian="d2")
    pde = NonlinearPDE(lhs, 0, bc, jacobian=lambda u: np.eye(3))
    with pytest.raises(ValueError, match="needs a matrix of shape"):
        pde.solve(0 * x)
    pde = NonlinearPDE(lhs, 0, bc, jacobian=lambda u: "matrix")
    with pytest.raises(TypeError, match="must be a findiff operator"):
        pde.solve(0 * x)
    pde = NonlinearPDE(lhs, 0, bc)
    with pytest.raises(ValueError, match="initial guess has shape"):
        pde.solve(np.zeros(5))
    with pytest.raises(TypeError, match="numeric"):
        pde.solve(np.array(["a"] * 11))
    with pytest.raises(ValueError, match="right hand side has shape"):
        NonlinearPDE(lhs, np.zeros(5), bc).solve(0 * x)
    with pytest.raises(ValueError, match="`maxiter` must be"):
        pde.solve(0 * x, maxiter=0)
    with pytest.raises(ValueError, match="`tol` must be"):
        pde.solve(0 * x, tol=0)
    with pytest.raises(ValueError, match="not finite"), np.errstate(invalid="ignore"):
        NonlinearPDE(lambda u: d2(u) + np.log(u), 0, bc).solve(-np.ones(11))
    with pytest.raises(ValueError, match="not supported with the direct"):
        pde.solve(0 * x, rtol=1e-8)
    with pytest.raises(ValueError, match="solver must be"):
        pde.solve(0 * x, solver=3)
    bc_t = BoundaryConditions(x.shape)
    bc_t[0] = lambda t: t
    with pytest.raises(ValueError, match="Time-dependent boundary"):
        NonlinearPDE(lhs, 0, bc_t).solve(0 * x)
    assert repr(pde) == "NonlinearPDE(grid shape (11,))"


def test_newton_step_with_non_finite_residual_fails():
    x, d2, bc, _ = bratu_setup(11)

    def lhs(u):
        return d2(u) + (np.nan if np.any(u != 0) else 0.0)

    with pytest.raises(RuntimeError, match="not finite after the step"):
        NonlinearPDE(lhs, 1, bc, jacobian=d2).solve(0 * x)


def test_fixed_jacobian_gives_the_chord_method():
    x, d2, bc, lhs = bratu_setup(51)
    pde = NonlinearPDE(lhs, 0, bc, jacobian=d2 + Identity())
    u = pde.solve(0 * x, tol=1e-12)
    np.testing.assert_allclose(u, bratu_exact(x), atol=5e-5)
    # linear instead of quadratic convergence: more steps
    assert len(pde.residual_norms) > 6


def test_large_problems_need_a_pattern(monkeypatch):
    monkeypatch.setattr(nonlinear, "_DETECTION_LIMIT", 10)
    x, d2, bc, lhs = bratu_setup(11)
    with pytest.raises(ValueError, match="Pass the Jacobian"):
        NonlinearPDE(lhs, 0, bc).solve(0 * x)


def test_takes_time():
    assert nonlinear._takes_time(lambda u, t: u)
    assert not nonlinear._takes_time(lambda u: u)
    assert not nonlinear._takes_time(np.sin)
    assert not nonlinear._takes_time(max)  # no signature
    assert not nonlinear._takes_time(Diff(0))


def test_pde_points_to_nonlinear_pde():
    x, d2, bc, lhs = bratu_setup(11)
    with pytest.raises(TypeError, match="use NonlinearPDE"):
        PDE(lhs, 0 * x, bc).solve()
    with pytest.raises(TypeError, match="use NonlinearPDE"):
        PDE(WENO(0, 0.1), 0 * x, bc).solve()


# ---------------------------------------------------------------------------
# time-dependent problems
# ---------------------------------------------------------------------------


def manufactured(n=21):
    """u_t = u_xx + u^2 + g(x, t) with the exact solution x (1 - x) exp(-t)."""
    x = np.linspace(0, 1, n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0

    def exact(t):
        return x * (1 - x) * np.exp(-t)

    def lhs(u, t):
        return d2(u) + u**2 - exact(t) ** 2 - exact(t) + 2 * np.exp(-t)

    return x, d2, bc, exact, lhs


@pytest.mark.parametrize(
    "method, steps, order",
    [
        ("backward-euler", (20, 40), 1),
        ("crank-nicolson", (20, 40), 2),
        ("ssprk3", (1000, 2000), 3),
        ("rk4", (1000, 2000), 4),
    ],
)
def test_nonlinear_time_dependent_reaches_the_order(method, steps, order):
    x, d2, bc, exact, lhs = manufactured()
    errors = []
    for n in steps:
        u = TimeDependentPDE(lhs, exact(0), bc, np.linspace(0, 1, n + 1)).solve(
            method=method
        )
        errors.append(np.abs(u - exact(1)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.3)


def test_jacobian_with_time_and_sources():
    x, d2, bc, exact, lhs = manufactured()
    t = np.linspace(0, 1, 41)

    def jacobian(u, t):
        return d2 + 2 * u * Identity()

    with_jacobian = TimeDependentPDE(lhs, exact(0), bc, t, jacobian=jacobian).solve()
    finite_differences = TimeDependentPDE(lhs, exact(0), bc, t, sparsity=d2).solve()
    np.testing.assert_allclose(with_jacobian, finite_differences, atol=1e-9)
    np.testing.assert_allclose(with_jacobian, exact(1), atol=1e-5)

    # the same problem with the time dependent part as a source term
    def source(t):
        return -(exact(t) ** 2) - exact(t) + 2 * np.exp(-t)

    split = TimeDependentPDE(
        lambda u: d2(u) + u**2, exact(0), bc, t, source=source, sparsity=d2
    ).solve(method="crank-nicolson", solver="gmres", rtol=1e-12)
    np.testing.assert_allclose(split, with_jacobian, atol=1e-9)


def test_fisher_front_moves_with_speed_two():
    x = np.linspace(0, 60, 301)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u0 = np.where(x < 5, 1.0, 0.0)
    t = np.linspace(0, 20, 201)
    pde = TimeDependentPDE(
        lambda u: d2(u) + u * (1 - u),
        u0,
        bc,
        t,
        jacobian=lambda u: d2 + (1 - 2 * u) * Identity(),
    )
    sol = pde.solve(method="backward-euler", store_every=50)
    fronts = [np.interp(0.5, u[::-1], x[::-1]) for u in sol.u]
    speed = (fronts[-1] - fronts[-2]) / 5
    # approaches 2 from above with backward Euler at this time step
    assert 1.9 < speed < 2.2
    assert sol.u[-1].min() >= -1e-8 and sol.u[-1].max() <= 1 + 1e-8


def test_neumann_conditions_with_nonlinear_implicit_steps():
    # u_t = u_xx - u^3 with du/dx = 0: the mean decays like 1/sqrt(1 + 2 t)
    x = np.linspace(0, 1, 21)
    d1 = Diff(0, x[1] - x[0])
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = (d1, 0), (d1, 0)
    t = np.linspace(0, 1, 201)
    u = TimeDependentPDE(lambda u: (d1**2)(u) - u**3, np.ones_like(x), bc, t).solve()
    np.testing.assert_allclose(u, 1 / np.sqrt(3), rtol=1e-4)


def test_failing_newton_in_a_time_step():
    # u_t = u^2 with u(0) = 1: a backward Euler step of 1 has no solution
    pde = TimeDependentPDE(lambda u: u**2, np.ones(3), None, [0, 1])
    with pytest.raises(RuntimeError, match="from t = 0 to t = 1 failed"):
        pde.solve(method="backward-euler")


def test_time_dependent_errors():
    x, d2, bc, exact, lhs = manufactured(11)
    with pytest.raises(TypeError, match="`lhs` must be a findiff operator"):
        TimeDependentPDE(d2.matrix(x.shape), exact(0), bc, [0, 1])
    pde = TimeDependentPDE(lambda u: d2(u) - u**3, exact(0), bc, [0, 1], v0=0 * x)
    with pytest.raises(ValueError, match="need a linear operator"):
        pde.solve(method="crank-nicolson")


def test_weno_with_implicit_steps():
    x = np.linspace(0, 1, 50, endpoint=False)
    h = x[1] - x[0]
    u0 = np.exp(-(((x - 0.5) / 0.1) ** 2))
    t = np.linspace(0, 1, 51)
    implicit = TimeDependentPDE(-WENO(0, h, periodic=True), u0, None, t).solve(
        method="crank-nicolson"
    )
    assert np.abs(implicit - u0).max() < 0.2  # Courant number 1
