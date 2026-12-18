"""Explicit Runge-Kutta methods: SSP, low-storage and Butcher tableaux."""

import warnings

import numpy as np
import pytest

from findiff import (
    TVD,
    BlockOperator,
    BoundaryConditions,
    ButcherTableau,
    Diff,
    Identity,
    TimeDependentPDE,
)
from findiff.analysis import modified_equation, stability_function, stable_time_step
from findiff.ivp import _ButcherStepper, _LowStorageStepper, _SSPRK104Stepper
from findiff.runge_kutta import _LSRK45, _TABLEAUS, SSP_COEFFICIENTS

HEUN = ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5])
RK38 = ButcherTableau(
    [[0, 0, 0, 0], [1 / 3, 0, 0, 0], [-1 / 3, 1, 0, 0], [1, -1, 1, 0]],
    [1 / 8, 3 / 8, 3 / 8, 1 / 8],
)


# u = sin(2t) + x^2 t solves u_t = u_xx + s with s = 2cos(2t) + x^2 - 2t and
# the boundary values u(0) = sin(2t), u(1) = sin(2t) + t; the spatial
# discretization is exact, so only the time error remains, including the
# one from the boundary values and the source at the stages.
def _manufactured_error(method, nt):
    x = np.linspace(0, 1, 11)
    dx = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: np.sin(2 * t)
    bc[-1] = lambda t: np.sin(2 * t) + t
    t = np.linspace(0, 0.5, nt + 1)
    source = lambda t: 2 * np.cos(2 * t) + x**2 - 2 * t  # noqa: E731
    u = TimeDependentPDE(Diff(0, dx) ** 2, 0 * x, bc, t, source=source).solve(method)
    return np.abs(u - (np.sin(1.0) + x**2 * 0.5)).max()


@pytest.mark.parametrize(
    "method, nt, order",
    [
        ("ssprk2", 200, 2),
        ("ssprk43", 100, 3),
        ("ssprk104", 80, 4),
        ("lsrk45", 100, 4),
        (HEUN, 200, 2),
        (RK38, 200, 4),
    ],
)
def test_measured_order(method, nt, order):
    measured = np.log2(
        _manufactured_error(method, nt) / _manufactured_error(method, 2 * nt)
    )
    assert measured == pytest.approx(order, abs=0.3)


@pytest.mark.parametrize("name", sorted(_TABLEAUS))
def test_order_of_the_tableaux(name):
    expected = {"ssprk2": 2, "ssprk43": 3, "ssprk104": 4, "lsrk45": 4}[name]
    assert _TABLEAUS[name].order == expected
    # the stability function agrees with exp(z) up to the order
    z = 0.01 * np.exp(1j * np.linspace(0, 2 * np.pi, 7))
    R = stability_function(name)
    assert np.abs(R(z) - np.exp(z)).max() < 10 * 0.01 ** (expected + 1)


def test_tableau_properties():
    assert HEUN.stages == 2 and HEUN.order == 2
    assert RK38.order == 4
    np.testing.assert_allclose(RK38.c, [0, 1 / 3, 2 / 3, 1])
    assert ButcherTableau([[0]], [1]).order == 1
    assert repr(RK38) == "ButcherTableau(4 stages, order 4)"
    assert RK38 == ButcherTableau(RK38.A, RK38.b) and RK38 != HEUN
    assert len({RK38, ButcherTableau(RK38.A, RK38.b, RK38.c)}) == 1
    assert HEUN != "ssprk2"
    # the classical RK4 has the stability function of 'rk4'
    rk4 = ButcherTableau(
        [[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]],
        [1 / 6, 1 / 3, 1 / 3, 1 / 6],
    )
    z = np.array([-1.0, -2.5 + 1j, 2j])
    np.testing.assert_allclose(rk4.stability_function(z), stability_function("rk4")(z))
    # the coefficients cannot be changed
    with pytest.raises(ValueError):
        RK38.A[1, 0] = 2


def test_low_storage_tableau_reproduces_the_low_storage_steps():
    # one step of the 2N-storage form and of its Butcher tableau
    op = -1.0 * Identity()
    stepper = _LowStorageStepper(op, (3,), BoundaryConditions((3,)), None, _LSRK45)
    u = stepper.step(np.ones(3), 0.0, 0.3)
    assert u[0] == pytest.approx(_TABLEAUS["lsrk45"].stability_function(-0.3))
    published = [
        0,
        1432997174477 / 9575080441755,
        2526269341429 / 6820363183890,
        2006345519317 / 3224310063776,
        2802321613138 / 2924317926251,
    ]
    np.testing.assert_allclose(_TABLEAUS["lsrk45"].c, published, atol=1e-7)


def test_low_storage_ssprk104_is_its_tableau():
    # with boundary values and a source that depend on time
    x = np.linspace(0, 1, 21)
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: np.sin(3 * t)
    bc[-1] = lambda t: t**2
    args = (Diff(0, x[1] - x[0]) ** 2, x.shape, bc)
    source = lambda t: np.cos(t) * x  # noqa: E731
    low = _SSPRK104Stepper(*args, source=source)
    full = _ButcherStepper(*args, source=source, tableau=_TABLEAUS["ssprk104"])
    u = np.sin(np.pi * x)
    np.testing.assert_allclose(
        low.step(u, 0.3, 0.004), full.step(u, 0.3, 0.004), atol=1e-14
    )


@pytest.mark.parametrize(
    "A, b, c, message",
    [
        ([[0, 1], [0, 0]], [0.5, 0.5], None, "strictly lower triangular"),
        ([[1]], [1], None, "strictly lower triangular"),
        ([[0, 0], [1, 0]], [0.5, 0.6], None, "add up to"),
        ([[0, 0], [1, 0]], [1], None, "one weight per stage"),
        ([[0, 0, 0]], [1], None, "square"),
        ([], [], None, "square"),
        ([[0, 0], [1, 0]], [0.5, 0.5], [0, 0.5], "row sums"),
        ([[0, 0], [np.nan, 0]], [0.5, 0.5], None, "finite"),
    ],
)
def test_tableau_input_checks(A, b, c, message):
    with pytest.raises(ValueError, match=message):
        ButcherTableau(A, b, c)


def _variation(u):
    return np.abs(np.diff(np.append(u, u[0]))).sum()


@pytest.mark.parametrize("name", ["ssprk2", "ssprk3", "ssprk43", "ssprk104"])
def test_total_variation_is_kept_up_to_the_ssp_coefficient(name):
    # first-order upwind advection keeps the total variation with forward
    # Euler up to the Courant number 1; an SSP method up to its coefficient
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)
    op = -Diff(0, h, periodic=True, upwind=1.0, acc=1)
    ssp = SSP_COEFFICIENTS[name]

    def largest_increase(courant):
        t = np.arange(31) * courant * h
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u = TimeDependentPDE(op, square, None, t).solve(name, store_every=1).u
        return max(_variation(b) - _variation(a) for a, b in zip(u[:-1], u[1:]))

    assert largest_increase(ssp) <= 1e-12
    assert largest_increase(0.5 * ssp) <= 1e-12
    assert largest_increase(1.1 * ssp) > 1e-6
    # the stability limit of the time step is at least as large
    assert stable_time_step(op, x.shape, name) >= ssp * h * (1 - 1e-9)


def test_ssp_methods_with_a_tvd_scheme():
    # with a nonlinear TVD scheme, the larger SSP coefficient of ssprk104
    # allows three times the time step of ssprk3 without oscillations
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)
    op = -TVD(0, h, periodic=True, limiter="minmod")
    t = np.linspace(0, 1, 1 + int(round(1 / (1.5 * h))))  # Courant number 1.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u = TimeDependentPDE(op, square, None, t).solve("ssprk104")
    assert _variation(u) <= 2 + 1e-12
    assert u.min() >= -1e-12 and u.max() <= 1 + 1e-12
    assert u.mean() == pytest.approx(square.mean(), rel=1e-12)


def test_stability_limits():
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    central = -Diff(0, h, periodic=True)  # imaginary eigenvalues up to 1/h
    heat = Diff(0, h, periodic=True) ** 2  # real eigenvalues down to -4/h^2
    imaginary = {
        name: stable_time_step(central, x.shape, name) / h
        for name in ("rk4", "lsrk45", "ssprk104")
    }
    assert imaginary["rk4"] == pytest.approx(2 * np.sqrt(2), rel=1e-6)
    assert imaginary["lsrk45"] == pytest.approx(3.34, abs=0.01)
    assert imaginary["ssprk104"] == pytest.approx(4.92, abs=0.01)
    # no stability on the imaginary axis (but for tiny steps, where the
    # growth is within the tolerance of rounding errors)
    assert stable_time_step(central, x.shape, "ssprk2") < 0.01 * h
    real = stable_time_step(heat, x.shape, "ssprk104") / (h**2 / 2)
    assert real == pytest.approx(6.96, abs=0.01)
    assert stable_time_step(heat, x.shape, HEUN) / (h**2 / 2) == pytest.approx(1)


def test_time_step_warning_and_modified_equation():
    x = np.linspace(0, 1, 50, endpoint=False)
    h = x[1] - x[0]
    heat = Diff(0, h, periodic=True) ** 2
    u0 = np.sin(2 * np.pi * x)
    with pytest.warns(RuntimeWarning, match="ssprk43.*at most"):
        TimeDependentPDE(heat, u0, None, np.linspace(0, 0.01, 3)).solve("ssprk43")
    with pytest.warns(RuntimeWarning, match="ButcherTableau"):
        TimeDependentPDE(heat, u0, None, np.linspace(0, 0.01, 3)).solve(RK38)
    # a stable step gives no warning
    t = np.linspace(0, 0.01, 1 + int(np.ceil(0.01 / (2.5 * h**2 / 2))))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = TimeDependentPDE(heat, u0, None, t).solve("ssprk43")
    np.testing.assert_allclose(u, np.exp(-4 * np.pi**2 * 0.01) * u0, atol=2e-3)
    # the modified equation of a tableau is the one of its stability function
    upwind = -Diff(0, h, upwind=1.0, acc=1)
    assert modified_equation(upwind, HEUN, 0.5 * h) == pytest.approx(
        modified_equation(upwind, "ssprk2", 0.5 * h)
    )


def test_systems_and_storage():
    # u' = v, v' = -u as a system of two fields
    t = np.linspace(0, 2 * np.pi, 201)
    op = BlockOperator([[None, Identity()], [-1 * Identity(), None]])
    for method in ("lsrk45", "ssprk104", RK38):
        u, v = TimeDependentPDE(op, (np.ones(2), np.zeros(2)), None, t).solve(method)
        np.testing.assert_allclose(u, 1, atol=1e-6)
        np.testing.assert_allclose(v, 0, atol=1e-6)
    solution = TimeDependentPDE(-1 * Identity(), np.ones(2), None, t[:11]).solve(
        "lsrk45", store_every=5
    )
    np.testing.assert_allclose(solution.u[:, 0], np.exp(-solution.t), rtol=1e-8)


def test_method_checks():
    x = np.linspace(0, 1, 11)
    second = TimeDependentPDE(
        Diff(0, x[1] - x[0]) ** 2, np.sin(np.pi * x), None, [0, 0.01], v0=0 * x
    )
    with pytest.raises(ValueError, match="'ssprk43' is made for problems of first"):
        second.solve("ssprk43")
    with pytest.raises(ValueError, match="ButcherTableau.*first order"):
        second.solve(RK38)
    first = TimeDependentPDE(-1 * Identity(), np.ones(3), None, [0, 0.1])
    with pytest.raises(TypeError, match="string or a ButcherTableau"):
        first.solve(3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="solver and solver_options"):
        first.solve("lsrk45", solver="gmres")
    with pytest.raises(ValueError, match="Unknown method"):
        first.solve("ssprk5")
    # Neumann conditions need an implicit method
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = Diff(0, x[1] - x[0]), 0
    with pytest.raises(ValueError, match="Dirichlet"):
        TimeDependentPDE(Diff(0, x[1] - x[0]) ** 2, 0 * x, bc, [0, 0.001]).solve(
            "ssprk2"
        )
    # algebraic equations need BDF or backward Euler
    pde = TimeDependentPDE(
        BlockOperator([[-1 * Identity(), None], [None, -1 * Identity()]]),
        (np.ones(2), np.zeros(2)),
        None,
        [0, 0.1],
        mass=(1, 0),
    )
    with pytest.raises(ValueError, match="ButcherTableau"):
        pde.solve(HEUN)
    with pytest.raises(ValueError, match="Unknown method"):
        stability_function("ssprk5")
