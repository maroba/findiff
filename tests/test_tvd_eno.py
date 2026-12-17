import warnings

import numpy as np
import pytest

from findiff import ENO, TVD, WENO, BoundaryConditions, Diff, Identity, TimeDependentPDE
from findiff.grids import Grid, NonEquidistantAxis

LIMITERS = ["minmod", "van Leer", "MC", "superbee"]


def schemes(h, periodic=False, upwind=1):
    result = {
        "TVD-" + name: TVD(0, h, periodic=periodic, upwind=upwind, limiter=name)
        for name in LIMITERS
    }
    result["ENO2"] = ENO(0, h, periodic=periodic, upwind=upwind, order=2)
    result["ENO3"] = ENO(0, h, periodic=periodic, upwind=upwind, order=3)
    return result


@pytest.mark.parametrize("name", LIMITERS)
def test_limiters_lie_in_the_tvd_region(name):
    phi = TVD(0, 0.1, limiter=name)._phi
    r = np.linspace(-5, 10, 3001)
    values = phi(r)
    assert np.all(values[r <= 0] == 0)
    assert np.all(values >= 0)
    assert np.all(values <= np.minimum(2 * np.maximum(r, 0), 2) + 1e-14)
    # second order needs phi(1) = 1
    assert phi(np.array([1.0]))[0] == pytest.approx(1)


@pytest.mark.parametrize("upwind", [1, -1])
def test_linear_functions_are_exact(upwind):
    x = np.linspace(0, 1, 21)
    for name, d in schemes(x[1] - x[0], upwind=upwind).items():
        np.testing.assert_allclose(d(3 * x - 1), 3, atol=1e-12, err_msg=name)
    d = ENO(0, x[1] - x[0], upwind=upwind)
    # ENO3 is exact for quadratics away from the boundary points
    np.testing.assert_allclose(d(x**2)[1:-1], 2 * x[1:-1], atol=1e-12)


@pytest.mark.parametrize("upwind", [1, -1])
def test_no_oscillations_at_a_jump(upwind):
    x = np.linspace(0, 1, 101)
    step = np.where(x < 0.5, 1.0, 0.0)
    for name, d in schemes(x[1] - x[0], upwind=upwind).items():
        derivative = d(step)
        # nonzero only next to the jump, and of one sign
        assert np.all(derivative <= 1e-12), name
        assert np.count_nonzero(np.abs(derivative) > 1e-12) <= 4, name


@pytest.mark.parametrize(
    "name, order",
    [("TVD-van Leer", 2), ("TVD-MC", 2), ("ENO2", 2), ("ENO3", 3)],
)
def test_order_on_a_smooth_monotone_function(name, order):
    errors = []
    for n in (41, 81, 161):
        x = np.linspace(0, 1, n)
        d = schemes(x[1] - x[0])[name]
        errors.append(np.abs(d(np.exp(x)) - np.exp(x))[3:-3].max())
    assert np.log2(errors[1] / errors[2]) == pytest.approx(order, abs=0.3)


def test_along_other_axes_and_periodic():
    x = np.linspace(0, 1, 40, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    for d in (TVD(1, h, periodic=True), ENO(1, h, periodic=True)):
        expected = -2 * np.pi * np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        assert np.abs(d(f) - expected).max() < 0.2
    # the same as applying it to each line
    d = TVD(1, h, periodic=True, limiter="superbee")
    np.testing.assert_allclose(
        d(f)[7], TVD(0, h, periodic=True, limiter="superbee")(f[7])
    )


def advect(op, u0, h, method="ssprk3", end=1.0):
    t = np.linspace(0, end, int(round(end / (0.4 * h))) + 1)
    return TimeDependentPDE(-op, u0, None, t).solve(method=method)


def test_advection_keeps_the_total_variation_and_the_bounds():
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)
    for name, op in schemes(h, periodic=True).items():
        u = advect(op, square, h)
        variation = np.abs(np.diff(np.append(u, u[0]))).sum()
        if name.startswith("TVD") or name == "ENO2":
            assert variation <= 2 + 1e-12, name
            assert u.min() >= -1e-12 and u.max() <= 1 + 1e-12, name
        else:
            # ENO3 is essentially non-oscillatory: tiny overshoots only
            assert variation <= 2.01 and u.max() < 1.01, name


def test_superbee_keeps_fronts_sharpest():
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)
    errors = {
        name: np.abs(
            advect(TVD(0, h, periodic=True, limiter=name), square, h) - square
        ).sum()
        for name in LIMITERS
    }
    assert errors["superbee"] < errors["MC"] < errors["van Leer"] < errors["minmod"]


def test_burgers_shock_with_flux_splitting():
    x = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    h = x[1] - x[0]
    u0 = 1 + 0.5 * np.sin(x)
    for op in (
        TVD(0, h, periodic=True, flux=lambda u: u**2 / 2, speed=lambda u: u),
        ENO(0, h, periodic=True, flux=lambda u: u**2 / 2, speed=lambda u: u),
    ):
        t = np.linspace(0, 3, 601)  # the shock forms at t = 2
        u = TimeDependentPDE(-op, u0, None, t).solve(method="ssprk3")
        # conservation, and no new extrema at the shock
        assert u.mean() == pytest.approx(u0.mean(), rel=1e-12)
        assert u.max() <= 1.5 + 1e-3 and u.min() >= 0.5 - 1e-3
        assert np.abs(np.diff(u)).max() > 0.3  # a sharp shock


def test_ssprk3_is_of_third_order():
    errors = []
    for steps in (20, 40):
        t = np.linspace(0, 1, steps + 1)
        u = TimeDependentPDE(-1.0 * Identity(), np.ones(3), None, t).solve(
            method="ssprk3"
        )
        errors.append(abs(u[0] - np.exp(-1)))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(3, abs=0.1)


def test_ssprk3_is_for_first_order_in_time():
    x = np.linspace(0, 1, 11)
    pde = TimeDependentPDE(
        Diff(0, x[1] - x[0]) ** 2, np.sin(np.pi * x), None, [0, 0.01], v0=0 * x
    )
    with pytest.raises(ValueError, match="'ssprk3' is made for problems of first"):
        pde.solve(method="ssprk3")


def test_ssprk3_with_boundary_values_and_time_step_check():
    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: np.sin(2 * np.pi * t)
    t = np.linspace(0, 0.5, 251)
    op = -TVD(0, h, limiter="MC")
    u = TimeDependentPDE(op, np.zeros_like(x), bc, t).solve(method="ssprk3")
    exact = np.where(x < 0.5, np.sin(2 * np.pi * (0.5 - x)), 0)
    assert np.abs(u - exact).max() < 0.03
    # too large a time step for centered differences is reported
    with pytest.warns(RuntimeWarning, match="ssprk3"):
        TimeDependentPDE(
            -Diff(0, h, periodic=True),
            np.sin(2 * np.pi * x),
            None,
            np.linspace(0, 1, 11),
        ).solve(method="ssprk3")


def test_custom_limiter_and_representation():
    x = np.linspace(0, 1, 51)
    h = x[1] - x[0]
    step = np.where(x < 0.5, 1.0, 0.0)
    custom = TVD(0, h, limiter=lambda r: np.maximum(0, np.minimum(1, r)))
    np.testing.assert_allclose(custom(step), TVD(0, h, limiter="minmod")(step))
    assert str(custom) == "TVD[custom](d/dx0)"
    assert str(TVD(1, h, limiter="MC")) == "TVD[MC](d/dx1)"
    assert str(ENO(0, h, order=2)) == "ENO2(d/dx0)"
    assert str(WENO(0, h)) == "WENO(d/dx0)"
    # names are not case sensitive and ignore spaces, underscores and hyphens
    np.testing.assert_allclose(
        TVD(0, h, limiter="van_leer")(step), TVD(0, h, limiter="Van Leer")(step)
    )


def test_set_grid():
    d = TVD(0)
    d.set_grid({0: 0.1})
    np.testing.assert_allclose(d(np.arange(10.0) * 0.1), 1)
    d = ENO(0)
    d.set_grid({0: 0.1})
    np.testing.assert_allclose(d(np.arange(10.0) * 0.1), 1)


def test_errors():
    with pytest.raises(ValueError, match="Unknown limiter"):
        TVD(0, 0.1, limiter="koren")
    with pytest.raises(ValueError, match="order 2 or 3"):
        ENO(0, 0.1, order=5)
    with pytest.raises(ValueError, match="order 2 or 3"):
        ENO(0, 0.1, order=True)
    with pytest.raises(TypeError, match="TVD derivatives are nonlinear"):
        TVD(0, 0.1).matrix(10)
    with pytest.raises(TypeError, match="ENO derivatives are nonlinear"):
        ENO(0, 0.1).matrix(10)
    with pytest.raises(
        NotImplementedError, match="ENO derivatives need an equidistant"
    ):
        ENO(0, np.linspace(0, 1, 11) ** 2)
    with pytest.raises(
        NotImplementedError, match="TVD derivatives need an equidistant"
    ):
        TVD(0).set_grid(Grid(NonEquidistantAxis(0, np.linspace(0, 1, 11) ** 2)))
    with pytest.raises(TypeError, match="creating the TVD object"):
        TVD(0)(np.ones(10))
    with pytest.raises(ValueError, match="ENO derivatives need at least 3 points"):
        ENO(0, 0.1)(np.ones(2))
    with pytest.raises(ValueError, match="`upwind`"):
        TVD(0, 0.1, upwind=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # a constant function: no division by zero
        np.testing.assert_allclose(TVD(0, 0.1)(np.ones(10)), 0)
