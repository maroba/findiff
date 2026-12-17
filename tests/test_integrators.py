import numpy as np
import pytest

from findiff import (
    BoundaryConditions,
    Diff,
    Identity,
    Laplacian,
    MOLSolution,
    TimeDependentPDE,
)
from findiff.integrators import SCIPY_METHODS, split_by_axis


def heat_1d(n=41):
    """u_t = u_xx on [0, 1], u = 0 at both ends, u0 = sin(pi x); the exact
    solution of the semi-discrete problem decays with the eigenvalue of the
    discrete second derivative."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    lam = -4 / h**2 * np.sin(np.pi * h / 2) ** 2
    return x, Diff(0, h) ** 2, bc, np.sin(np.pi * x), lam


def dirichlet_2d(X):
    bc = BoundaryConditions(X.shape)
    bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0
    return bc


def grid_2d(n=41):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    return h, X, Y


def orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


# ---------------------------------------------------------------------------
# The integrators of SciPy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", SCIPY_METHODS)
def test_scipy_integrators_solve_the_heat_equation(method):
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 3)
    u = TimeDependentPDE(d2, u0, bc, t).solve(method=method)
    assert np.max(np.abs(u - u0 * np.exp(lam * 0.1))) < 5e-6


def test_scipy_tolerances_are_passed_on():
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 3)
    exact = u0 * np.exp(lam * 0.1)
    loose = TimeDependentPDE(d2, u0, bc, t).solve(method="RK23", rtol=1e-2, atol=1e-2)
    tight = TimeDependentPDE(d2, u0, bc, t).solve(method="RK23", rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(tight - exact)) < 1e-8
    assert np.max(np.abs(loose - exact)) > 100 * np.max(np.abs(tight - exact))


def test_scipy_with_neumann_conditions_eliminates_the_boundary_values():
    n = 81
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    d1, d2 = Diff(0, h, acc=2), Diff(0, h, acc=2) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = (d1, 0), (d1, 0)
    u0 = np.cos(np.pi * x)
    t = np.linspace(0, 0.05, 3)
    u = TimeDependentPDE(d2, u0, bc, t).solve(method="BDF")
    reference = TimeDependentPDE(d2, u0, bc, np.linspace(0, 0.05, 2001)).solve(
        method="crank-nicolson"
    )
    assert abs(-1.5 * u[0] + 2 * u[1] - 0.5 * u[2]) < 1e-9
    assert np.max(np.abs(u - reference)) < 1e-5


def test_scipy_with_time_dependent_boundary_values_and_source():
    # u = sin(t) + x^2 / 2 solves u_t = u_xx + cos(t) - 1
    x = np.linspace(0, 1, 21)
    h = x[1] - x[0]

    def exact(t):
        return np.sin(t) + x**2 / 2

    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: exact(t)
    bc[-1] = lambda t: exact(t)
    t = np.linspace(0, 1, 11)
    pde = TimeDependentPDE(
        Diff(0, h) ** 2,
        exact(0),
        bc,
        t,
        source=lambda t: (np.cos(t) - 1) * np.ones_like(x),
    )
    result = pde.solve(method="Radau", store_every=1)
    assert isinstance(result, MOLSolution)
    assert np.allclose(result.t, t)
    for time, u in zip(result.t, result.u):
        assert np.max(np.abs(u - exact(time))) < 1e-6


def test_scipy_store_every_keeps_the_final_time():
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 6)
    result = TimeDependentPDE(d2, u0, bc, t).solve(method="RK45", store_every=2)
    assert np.allclose(result.t, [0, 0.04, 0.08, 0.1])
    assert len(result.u) == 4
    assert result.v is None


@pytest.mark.parametrize("method", ["DOP853", "Radau", "LSODA"])
def test_scipy_solves_the_wave_equation_with_velocity(method):
    n = 81
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    omega = 2 / h * np.sin(np.pi * h / 2)
    u0 = np.sin(np.pi * x)
    t = np.linspace(0, 1, 5)
    result = TimeDependentPDE(Diff(0, h) ** 2, u0, bc, t, v0=0 * u0).solve(
        method=method, store_every=1, rtol=1e-9, atol=1e-11
    )
    for time, u, v in zip(result.t, result.u, result.v):
        assert np.max(np.abs(u - u0 * np.cos(omega * time))) < 1e-6
        assert np.max(np.abs(v + omega * u0 * np.sin(omega * time))) < 1e-5


def test_scipy_second_order_with_time_dependent_boundary_gives_its_rate():
    # u = t^2 + x^2 solves u_tt = u_xx, so v = 2 t everywhere
    x = np.linspace(0, 1, 11)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: t**2 * np.ones_like(x)
    bc[-1] = lambda t: (t**2 + 1) * np.ones_like(x)
    t = np.linspace(0, 1, 3)
    result = TimeDependentPDE(Diff(0, h) ** 2, x**2, bc, t, v0=0 * x).solve(
        method="Radau", store_every=1, rtol=1e-10, atol=1e-12
    )
    assert np.max(np.abs(result.u[-1] - (1 + x**2))) < 1e-7
    assert np.max(np.abs(result.v[-1] - 2)) < 1e-5


@pytest.mark.parametrize("method", ["BDF", "Radau", "LSODA", "RK45"])
def test_scipy_solves_nonlinear_problems(method):
    # Fisher's equation u_t = u_xx + u (1 - u)
    x = np.linspace(0, 1, 41)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u0 = 1 - x

    def rhs(u):
        return d2(u) + u * (1 - u)

    t = np.linspace(0, 0.2, 3)
    u = TimeDependentPDE(rhs, u0, bc, t).solve(method=method, rtol=1e-9, atol=1e-11)
    reference = TimeDependentPDE(rhs, u0, bc, np.linspace(0, 0.2, 801)).solve(
        method="crank-nicolson"
    )
    assert np.max(np.abs(u - reference)) < 1e-6


def test_scipy_uses_a_given_jacobian():
    x = np.linspace(0, 1, 41)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    calls = []

    def jacobian(u):
        calls.append(1)
        return d2.matrix(x.shape) + np.diag(1 - 2 * u)

    pde = TimeDependentPDE(
        lambda u: d2(u) + u * (1 - u),
        1 - x,
        bc,
        np.linspace(0, 0.2, 3),
        jacobian=jacobian,
    )
    pde.solve(method="BDF")
    assert calls


def test_scipy_with_complex_data():
    # The Schroedinger equation i u_t = -u_xx conserves the norm
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 3)
    u = TimeDependentPDE(1j * d2, u0.astype(complex), bc, t).solve(
        method="DOP853", rtol=1e-10, atol=1e-12
    )
    assert np.max(np.abs(u - u0 * np.exp(1j * lam * 0.1))) < 1e-8


def test_scipy_rejects_solver_callback_and_filter():
    x, d2, bc, u0, lam = heat_1d()
    pde = TimeDependentPDE(d2, u0, bc, np.linspace(0, 0.1, 3))
    for kwargs in (
        {"solver": "cg"},
        {"callback": lambda k, t, u: None},
        {"filter": lambda u: u},
    ):
        with pytest.raises(ValueError, match="choose their own time steps"):
            pde.solve(method="BDF", **kwargs)


def test_scipy_failure_is_reported():
    # u_t = u^3 blows up at t = 1/2 for u0 = 1
    u0 = np.ones(3)
    pde = TimeDependentPDE(lambda u: u**3, u0, None, np.linspace(0, 1, 3))
    with pytest.raises(RuntimeError, match="integrator 'BDF' of SciPy failed"):
        pde.solve(method="BDF")


def test_boundary_conditions_that_cannot_be_eliminated():
    x = np.linspace(0, 1, 11)
    bc = BoundaryConditions(x.shape)
    bc[0] = (0 * Identity(), 0)
    bc[-1] = 0
    pde = TimeDependentPDE(Diff(0, 0.1) ** 2, x, bc, np.linspace(0, 1, 3))
    with pytest.raises(ValueError, match="cannot be eliminated"):
        pde.solve(method="BDF")


def test_unknown_method_lists_the_new_methods():
    x, d2, bc, u0, lam = heat_1d()
    pde = TimeDependentPDE(d2, u0, bc, np.linspace(0, 0.1, 3))
    with pytest.raises(ValueError, match="imex-rk3.*adi|adi.*imex-rk3"):
        pde.solve(method="leapfrog")


# ---------------------------------------------------------------------------
# IMEX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, order", [("imex-euler", 1), ("imex-rk2", 2), ("imex-rk3", 3)]
)
def test_imex_orders(method, order):
    # u' = -u + u^2 with u(0) = 1/2: u = 1 / (1 + e^t); -u implicit,
    # u^2 explicit
    u0 = np.full(2, 0.5)
    errors = []
    for nt in (20, 40, 80):
        t = np.linspace(0, 1, nt + 1)
        u = TimeDependentPDE(
            -1.0 * Identity(), u0, None, t, explicit=lambda u: u**2
        ).solve(method=method)
        errors.append(abs(u[0] - 1 / (1 + np.e)))
    assert np.all(orders(errors) > order - 0.15)


@pytest.mark.parametrize(
    "method, order", [("imex-euler", 1), ("imex-rk2", 2), ("imex-rk3", 3)]
)
def test_imex_with_time_dependent_explicit_part(method, order):
    # u' = -u + cos(t) + sin(t) has the solution u = sin(t) + C e^{-t}
    errors = []
    for nt in (20, 40, 80):
        t = np.linspace(0, 1, nt + 1)
        u = TimeDependentPDE(
            -1.0 * Identity(),
            np.zeros(1),
            None,
            t,
            explicit=lambda u, t: (np.cos(t) + np.sin(t)) * np.ones_like(u),
        ).solve(method=method)
        errors.append(abs(u[0] - np.sin(1.0)))
    assert np.all(orders(errors) > order - 0.15)


def test_imex_is_stable_beyond_the_explicit_limit():
    # The diffusion limit of forward Euler is dt <= h^2 / 2; IMEX steps
    # with ten times that stay bounded, explicit ones blow up.
    x = np.linspace(0, 1, 51)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    u0 = np.sin(np.pi * x)
    t = np.linspace(0, 0.1, int(0.1 / (5 * h**2)) + 1)

    def reaction(u):
        return u * (1 - u)

    reference = TimeDependentPDE(
        lambda u: d2(u) + reaction(u), u0, bc, np.linspace(0, 0.1, 2001)
    ).solve(method="crank-nicolson")
    for method in ("imex-euler", "imex-rk2", "imex-rk3"):
        u = TimeDependentPDE(d2, u0, bc, t, explicit=reaction).solve(method=method)
        assert np.max(np.abs(u - reference)) < 1e-2
    with (
        pytest.warns(RuntimeWarning, match="not finite"),
        np.errstate(over="ignore", invalid="ignore"),
    ):
        TimeDependentPDE(lambda u: d2(u) + reaction(u), u0, bc, t).solve(
            method="forward-euler"
        )


def test_imex_converges_for_a_stiff_problem_with_source_and_neumann():
    x = np.linspace(0, 1, 41)
    h = x[1] - x[0]
    d1, d2 = Diff(0, h, acc=2), Diff(0, h, acc=2) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = (d1, 0), 1.0

    def source(t):
        return np.cos(np.pi * x) * np.exp(-t)

    def reaction(u):
        return -(u**3)

    u0 = np.cos(np.pi * x / 2)
    reference = TimeDependentPDE(
        lambda u: d2(u) + reaction(u), u0, bc, np.linspace(0, 0.5, 4001), source=source
    ).solve(method="crank-nicolson")
    for method in ("imex-rk2", "imex-rk3"):
        errors = []
        for nt in (25, 50, 100):
            u = TimeDependentPDE(
                d2,
                u0,
                bc,
                np.linspace(0, 0.5, nt + 1),
                source=source,
                explicit=reaction,
            ).solve(method=method)
            errors.append(np.max(np.abs(u - reference)))
        assert errors[-1] < 1e-4
        assert np.all(orders(errors) > 1.5)
        assert abs(-1.5 * u[0] + 2 * u[1] - 0.5 * u[2]) < 1e-9
        assert u[-1] == pytest.approx(1.0)


def test_imex_without_explicit_part_is_an_implicit_runge_kutta_method():
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 41)
    exact = u0 * np.exp(lam * 0.1)
    u = TimeDependentPDE(d2, u0, bc, t).solve(method="imex-rk3")
    assert np.max(np.abs(u - exact)) < 1e-5


def test_imex_errors():
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 3)
    with pytest.raises(ValueError, match="pass nonlinear terms as `explicit`"):
        TimeDependentPDE(lambda u: d2(u) + u**2, u0, bc, t).solve(method="imex-rk2")
    with pytest.raises(ValueError, match="first order in time"):
        TimeDependentPDE(d2, u0, bc, t, v0=0 * u0).solve(method="imex-rk2")
    with pytest.raises(TypeError, match="`explicit` must be"):
        TimeDependentPDE(d2, u0, bc, t, explicit=3.0)


@pytest.mark.parametrize("method", ["crank-nicolson", "rk4", "forward-euler", "BDF"])
def test_explicit_part_is_added_for_other_methods(method):
    x = np.linspace(0, 1, 21)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    u0 = np.sin(np.pi * x)
    t = np.linspace(0, 0.05, 201)

    def reaction(u, t):
        return np.cos(t) * u**2

    split = TimeDependentPDE(d2, u0, bc, t, explicit=reaction).solve(method=method)
    whole = TimeDependentPDE(lambda u, t: d2(u) + reaction(u, t), u0, bc, t).solve(
        method=method
    )
    assert np.allclose(split, whole, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# ADI
# ---------------------------------------------------------------------------


def test_adi_is_of_second_order_in_time():
    h, X, Y = grid_2d()
    u0 = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    lam = -4 / h**2 * (np.sin(np.pi * h / 2) ** 2 + np.sin(np.pi * h) ** 2)
    errors = []
    for nt in (10, 20, 40):
        u = TimeDependentPDE(
            Laplacian(h=[h, h]), u0, dirichlet_2d(X), np.linspace(0, 0.05, nt + 1)
        ).solve(method="adi")
        errors.append(np.max(np.abs(u - u0 * np.exp(lam * 0.05))))
    assert np.all(orders(errors) > 1.9)
    assert errors[-1] < 5e-5


def test_adi_with_time_dependent_boundary_values_and_source():
    # u = sin(t) + (x^2 + y^2) / 4 solves u_t = lap u + cos(t) - 1
    h, X, Y = grid_2d(21)

    def exact(t):
        return np.sin(t) + (X**2 + Y**2) / 4

    bc = BoundaryConditions(X.shape)
    bc[0, :] = exact
    bc[-1, :] = exact
    bc[:, 0] = exact
    bc[:, -1] = exact
    errors = []
    for nt in (10, 20, 40):
        u = TimeDependentPDE(
            Laplacian(h=[h, h]),
            exact(0),
            bc,
            np.linspace(0, 1, nt + 1),
            source=lambda t: (np.cos(t) - 1) * np.ones_like(X),
        ).solve(method="adi")
        errors.append(np.max(np.abs(u - exact(1))))
    assert np.all(orders(errors) > 1.9)


def test_adi_splits_coefficients_and_pointwise_terms():
    h, X, Y = grid_2d(31)
    operator = Diff(0, h) ** 2 + 0.5 * Diff(1, h) ** 2 - 2 + X * Diff(0, h)
    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y) * (1 + X * Y)
    reference = TimeDependentPDE(
        operator, u0, dirichlet_2d(X), np.linspace(0, 0.05, 4001)
    ).solve(method="crank-nicolson")
    errors = []
    for nt in (10, 20, 40):
        u = TimeDependentPDE(
            operator, u0, dirichlet_2d(X), np.linspace(0, 0.05, nt + 1)
        ).solve(method="adi")
        errors.append(np.max(np.abs(u - reference)))
    assert np.all(orders(errors) > 1.9)


def test_adi_in_three_dimensions_and_with_complex_values():
    n = 15
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X = np.meshgrid(x, x, x, indexing="ij")
    bc = BoundaryConditions(X[0].shape)
    for axis in range(3):
        for side in (0, -1):
            index = [slice(None)] * 3
            index[axis] = side
            bc[tuple(index)] = 0
    u0 = np.sin(np.pi * X[0]) * np.sin(np.pi * X[1]) * np.sin(np.pi * X[2])
    lam = -12 / h**2 * np.sin(np.pi * h / 2) ** 2
    t = np.linspace(0, 0.05, 41)
    u = TimeDependentPDE(Laplacian(h=[h] * 3), u0, bc, t).solve(method="adi")
    assert np.max(np.abs(u - u0 * np.exp(lam * 0.05))) < 1e-5
    w = TimeDependentPDE(1j * Laplacian(h=[h] * 3), u0.astype(complex), bc, t).solve(
        method="adi"
    )
    assert np.max(np.abs(w - u0 * np.exp(1j * lam * 0.05))) < 1e-3
    assert np.linalg.norm(w) == pytest.approx(np.linalg.norm(u0), rel=1e-5)


def test_adi_in_one_dimension_is_crank_nicolson():
    x, d2, bc, u0, lam = heat_1d()
    t = np.linspace(0, 0.1, 21)
    adi = TimeDependentPDE(d2, u0, bc, t).solve(method="adi")
    cn = TimeDependentPDE(d2, u0, bc, t).solve(method="crank-nicolson")
    assert np.allclose(adi, cn, rtol=0, atol=1e-12)


def test_adi_errors():
    h, X, Y = grid_2d(11)
    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    t = np.linspace(0, 0.01, 3)
    lap = Laplacian(h=[h, h])
    with pytest.raises(ValueError, match="Mixed derivatives"):
        TimeDependentPDE(Diff(0, h) * Diff(1, h) + lap, u0, dirichlet_2d(X), t).solve(
            method="adi"
        )
    bc = dirichlet_2d(X)
    bc[0, :] = (Diff(0, h), 0)
    with pytest.raises(ValueError, match="Dirichlet boundary conditions only"):
        TimeDependentPDE(lap, u0, bc, t).solve(method="adi")
    with pytest.raises(ValueError, match="neither `explicit` terms nor a `solver`"):
        TimeDependentPDE(lap, u0, dirichlet_2d(X), t, explicit=lambda u: u).solve(
            method="adi"
        )
    with pytest.raises(ValueError, match="neither `explicit` terms nor a `solver`"):
        TimeDependentPDE(lap, u0, dirichlet_2d(X), t).solve(method="adi", solver="cg")
    with pytest.raises(ValueError, match="linear findiff operator"):
        TimeDependentPDE(lambda u: lap(u) + u**2, u0, dirichlet_2d(X), t).solve(
            method="adi"
        )
    with pytest.raises(ValueError, match="first order in time"):
        TimeDependentPDE(lap, u0, dirichlet_2d(X), t, v0=0 * u0).solve(method="adi")


def test_split_by_axis():
    h = 0.1
    parts = split_by_axis(Laplacian(h=[h, h, h]), 3)
    assert [str(p) for p in parts] == ["d2/dx2", "d2/dy2", "d2/dz2"]
    parts = split_by_axis(Diff(1, h) ** 2 - 2, 2)
    assert parts[0] is None
    shape = (6, 7)
    u = np.random.default_rng(0).random(shape)
    assert np.allclose(parts[1](u), (Diff(1, h) ** 2 - 2)(u))
    parts = split_by_axis(3 * Laplacian(h=[h, h]), 2)
    assert np.allclose(parts[0](u) + parts[1](u), 3 * Laplacian(h=[h, h])(u))


def test_scipy_periodic_wave_without_boundary_conditions():
    n = 64
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    d2 = Diff(0, h, periodic=True) ** 2
    omega = 2 / h * np.sin(np.pi * h)
    result = TimeDependentPDE(
        d2, np.sin(2 * np.pi * x), None, np.linspace(0, 0.5, 3), v0=0 * x
    ).solve(method="DOP853", store_every=1)
    assert (
        np.max(np.abs(result.u[-1] - np.sin(2 * np.pi * x) * np.cos(omega * 0.5)))
        < 1e-6
    )


@pytest.mark.parametrize("method", ["imex-rk2", "adi", "BDF"])
def test_complex_boundary_values_with_real_initial_data(method):
    # The solution tends to the steady state u = i (1 - x)
    x = np.linspace(0, 1, 21)
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1j, 0
    u = TimeDependentPDE(
        Diff(0, x[1] - x[0]) ** 2, 0 * x, bc, np.linspace(0, 1, 41)
    ).solve(method=method)
    assert np.iscomplexobj(u)
    assert np.max(np.abs(u - 1j * (1 - x))) < 2e-3


def test_scipy_complex_boundary_rates_for_second_order():
    # u = i t (1 - x) solves u_tt = u_xx with v = i (1 - x)
    x = np.linspace(0, 1, 21)
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: 1j * t * np.ones_like(x)
    bc[-1] = 0
    result = TimeDependentPDE(
        Diff(0, x[1] - x[0]) ** 2, 0 * x, bc, np.linspace(0, 1, 3), v0=1j * (1 - x)
    ).solve(method="RK45", store_every=1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(result.u[-1] - 1j * (1 - x))) < 1e-8
    assert np.max(np.abs(result.v[-1] - 1j * (1 - x))) < 1e-5
