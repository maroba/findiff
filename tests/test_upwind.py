import warnings

import numpy as np
import pytest

from findiff import WENO, BoundaryConditions, Diff, TimeDependentPDE


def _order(errors, ns):
    return np.log(errors[0] / errors[1]) / np.log(ns[1] / ns[0])


@pytest.mark.parametrize("acc", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("velocity", [1.0, -2.0])
@pytest.mark.parametrize("periodic", [False, True])
def test_upwind_converges_with_order_acc(acc, velocity, periodic):
    ns = (40, 80)
    errors = []
    for n in ns:
        x = np.linspace(0, 1, n, endpoint=not periodic)
        d = Diff(0, x[1] - x[0], acc=acc, periodic=periodic, upwind=velocity)
        f = np.sin(2 * np.pi * x)
        errors.append(np.abs(d(f) - 2 * np.pi * np.cos(2 * np.pi * x)).max())
    assert _order(errors, ns) > acc - 0.3


def test_upwind_stencils():
    def row(acc, velocity):
        return Diff(0, 1.0, acc=acc, upwind=velocity).matrix(9).toarray()[4, 1:8]

    np.testing.assert_allclose(row(1, 1), [0, 0, -1, 1, 0, 0, 0])
    np.testing.assert_allclose(row(1, -1), [0, 0, 0, -1, 1, 0, 0])
    np.testing.assert_allclose(6 * row(3, 1), [0, 1, -6, 3, 2, 0, 0])
    np.testing.assert_allclose(6 * row(3, -1), [0, 0, -2, -3, 6, -1, 0])
    np.testing.assert_allclose(2 * row(2, 1), [0, 1, -4, 3, 0, 0, 0])
    # only the sign of the velocity matters
    np.testing.assert_allclose(row(3, 0.01), row(3, 100))


def test_upwind_with_velocity_field():
    x = np.linspace(0, 1, 51)
    y = np.linspace(0, 2, 31)
    X, Y = np.meshgrid(x, y, indexing="ij")
    velocity = np.sin(2 * np.pi * Y)  # changes sign along y
    f = np.sin(X) * np.cos(Y)
    d = Diff(0, x[1] - x[0], acc=3, upwind=velocity)
    left = Diff(0, x[1] - x[0], acc=3, upwind=1)(f)
    right = Diff(0, x[1] - x[0], acc=3, upwind=-1)(f)
    np.testing.assert_allclose(d(f), np.where(velocity >= 0, left, right))
    np.testing.assert_allclose(d.matrix(f.shape) @ f.ravel(), d(f).ravel())
    # a velocity that varies along the axis of the derivative only
    d1 = Diff(1, y[1] - y[0], acc=2, upwind=np.cos(y))
    np.testing.assert_allclose(d1.matrix(f.shape) @ f.ravel(), d1(f).ravel())
    with pytest.raises(ValueError, match="velocity"):
        Diff(0, 0.1, upwind=np.ones(7))(f)


def test_upwind_on_non_uniform_grid():
    ns = (40, 80)
    errors = []
    for n in ns:
        x = np.linspace(0, 1, n) ** 1.3
        d = Diff(0, x, acc=3, upwind=-1)
        errors.append(np.abs(d(np.sin(3 * x)) - 3 * np.cos(3 * x)).max())
    assert _order(errors, ns) > 2.7


def test_upwind_operator_algebra():
    d = Diff(0, 0.1, acc=3, upwind=1)
    assert str(d) == "d/dx[upwind]"
    assert "upwind" in str(d**2)
    assert not isinstance(d * d, Diff)
    x = np.linspace(0, 1, 41)
    np.testing.assert_allclose((d**2)(x**2), d(d(x**2)))
    estimate = Diff(0, x[1] - x[0], acc=1, upwind=1).estimate_error(np.sin(x))
    assert estimate.error.max() > 0
    with pytest.raises(ValueError, match="compact"):
        Diff(0, 0.1, compact=3, upwind=1)
    with pytest.raises(ValueError, match="staggered"):
        Diff(0, 0.1, to="nodes", upwind=1)
    with pytest.raises(ValueError, match="centered"):
        Diff(0, 0.1, boundary="centered", upwind=1)
    with pytest.raises(TypeError, match="upwind"):
        Diff(0, 0.1, upwind="left")
    with pytest.raises(ValueError, match="finite"):
        Diff(0, 0.1, upwind=np.nan)
    with pytest.raises(ValueError, match="acc"):
        Diff(0, 0.1, acc=0, upwind=1)(x)


def test_upwind_advection_is_stable_where_centered_is_not():
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    u0 = np.exp(-(((x - 0.5) / 0.08) ** 2))
    bc = BoundaryConditions(x.shape)
    t = np.linspace(0, 1, 201)  # Courant number 0.5, once around
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = TimeDependentPDE(-Diff(0, h, acc=1, periodic=True, upwind=1), u0, bc, t)
        u = u.solve(method="forward-euler")
        u3 = TimeDependentPDE(-Diff(0, h, acc=3, periodic=True, upwind=1), u0, bc, t)
        u3 = u3.solve(method="rk4")
    assert np.abs(u).max() <= 1  # first order upwind: damped, never grows
    assert np.abs(u3 - u0).max() < 0.05
    with pytest.warns(RuntimeWarning, match="too large"):
        TimeDependentPDE(-Diff(0, h, acc=3, periodic=True, upwind=1), u0, bc, t).solve(
            method="forward-euler"
        )


@pytest.mark.parametrize("periodic", [True, False])
def test_weno_is_fifth_order_where_smooth(periodic):
    ns = (40, 80)
    errors = []
    for n in ns:
        x = np.linspace(0, 1, n, endpoint=not periodic)
        f = np.sin(2 * np.pi * x)
        error = np.abs(
            WENO(0, x[1] - x[0], periodic=periodic)(f)
            - 2 * np.pi * np.cos(2 * np.pi * x)
        )
        errors.append(error[3:-3].max())
    assert _order(errors, ns) > 4.7


def test_weno_does_not_oscillate_at_a_jump():
    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    step = np.where(x < 0.5, 1.0, 0.0)
    for upwind in (1, -1):
        derivative = WENO(0, h, upwind=upwind)(step)
        jump = np.abs(derivative) > 1e-10
        assert jump.sum() <= 2
        assert np.all(derivative <= 1e-10)
    # centered differences of fourth order oscillate
    assert np.sum(np.abs(Diff(0, h, acc=4)(step)) > 1e-10) >= 4


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("eps", [1e-6, 1e-200, 1e200])
def test_weno_extreme_eps_on_constant_fields(periodic, eps):
    x = np.linspace(0, 1, 11, endpoint=not periodic)
    h = x[1] - x[0]
    zero = np.zeros_like(x)
    constant = np.ones_like(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = WENO(0, h, periodic=periodic, eps=eps)
        assert d.eps == eps
        np.testing.assert_array_equal(d(zero), zero)
        np.testing.assert_allclose(d(constant), 0, atol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_weno_tiny_eps_on_a_smooth_field_matches_default(periodic):
    x = np.linspace(0, 1, 100, endpoint=not periodic)
    h = x[1] - x[0]
    f = np.sin(2 * np.pi * x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = WENO(0, h, periodic=periodic, eps=1e-200)(f)
        default = WENO(0, h, periodic=periodic)(f)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, default, atol=1e-6)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("eps", [1e-200, 1e200])
def test_weno_extreme_eps_on_a_complex_field(periodic, eps):
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    step = np.where(x < 0.5, 1.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = WENO(0, h, periodic=periodic, eps=eps)(1j * step)
        expected = 1j * WENO(0, h, periodic=periodic, eps=eps)(step)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, expected, atol=1e-10)


@pytest.mark.parametrize(
    "eps",
    [0, -1e-6, np.nan, np.inf, True, np.bool_(True), "1e-6", 1 + 2j, 10**400],
)
def test_weno_rejects_invalid_eps(eps):
    with pytest.raises(ValueError, match="eps"):
        WENO(0, 0.1, eps=eps)


def test_weno_eps_accepts_fraction():
    from fractions import Fraction

    x = np.linspace(0, 1, 100, endpoint=False)
    d = WENO(0, x[1] - x[0], periodic=True, eps=Fraction(1, 1000))
    assert isinstance(d.eps, float)
    assert np.isfinite(d(np.sin(2 * np.pi * x))).all()


def test_weno_directions_and_axes():
    x = np.linspace(0, 1, 61)
    y = np.linspace(0, 2, 41)
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(3 * X) * np.cos(Y)
    for axis, exact in (
        (0, 3 * np.cos(3 * X) * np.cos(Y)),
        (-1, -np.sin(3 * X) * np.sin(Y)),
    ):
        spacing = (x[1] - x[0]) if axis == 0 else (y[1] - y[0])
        for upwind in (1, -1):
            result = WENO(axis, spacing, upwind=upwind)(f)
            assert np.abs(result - exact).max() < 5e-3


def test_weno_flux_splitting():
    x = np.linspace(0, 1, 200, endpoint=False)
    u = 0.5 + np.sin(2 * np.pi * x)
    d = WENO(0, x[1] - x[0], periodic=True, flux=lambda u: u**2 / 2, speed=lambda u: u)
    np.testing.assert_allclose(d(u), u * 2 * np.pi * np.cos(2 * np.pi * x), atol=1e-6)


def test_weno_with_time_dependent_pde():
    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where(np.abs(x - 0.5) < 0.15, 1.0, 0.0)
    bc = BoundaryConditions(x.shape)
    t = np.linspace(0, 1, 251)
    u = TimeDependentPDE(-WENO(0, h, periodic=True), square, bc, t).solve(method="rk4")
    assert u.max() < 1 + 1e-3 and u.min() > -1e-3
    assert np.abs(u - square).mean() < 0.05


def test_weno_errors_and_misc():
    with pytest.raises(NotImplementedError):
        WENO(0, np.linspace(0, 1, 11) ** 2)
    with pytest.raises(ValueError, match="together"):
        WENO(0, 0.1, flux=lambda u: u)
    with pytest.raises(ValueError, match="upwind"):
        WENO(0, 0.1, upwind=0)
    with pytest.raises(TypeError, match="periodic"):
        WENO(0, 0.1, periodic="yes")
    with pytest.raises(TypeError, match="matrix"):
        WENO(0, 0.1).matrix(10)
    with pytest.raises(TypeError, match="grid"):
        WENO(0)(np.ones(10))
    with pytest.raises(ValueError, match="points"):
        WENO(0, 0.1)(np.ones(2))
    with pytest.raises(ValueError, match="axis"):
        WENO(1, 0.1)(np.ones(10))
    d = WENO(0)
    d.set_grid({0: 0.5})
    np.testing.assert_allclose(d(np.arange(10)), 2)
    assert str(d) == "WENO(d/dx0)"
    np.testing.assert_allclose((2 * d)(np.arange(10.0)), 4)


def test_upwind_grid_errors():
    with pytest.raises(ValueError, match="points"):
        Diff(0, 0.1, acc=3, upwind=1)(np.ones(3))
    with pytest.raises(ValueError, match="coordinates"):
        Diff(0, np.linspace(0, 1, 11), upwind=1)(np.ones(12))
    d = Diff(0, 0.1, upwind=1)
    d._order = 2
    with pytest.raises(NotImplementedError, match="first derivatives"):
        d(np.ones(10))


def test_time_step_check_stays_cheap_on_large_grids():
    import time

    x = np.linspace(0, 1, 1000, endpoint=False)
    h = x[1] - x[0]
    u0 = np.sin(2 * np.pi * x)
    bc = BoundaryConditions(x.shape)
    op = -Diff(0, h, acc=3, periodic=True, upwind=1)
    start = time.perf_counter()
    TimeDependentPDE(op, u0, bc, [0, 0.4 * h]).solve(method="rk4")
    assert time.perf_counter() - start < 10


def test_weno_set_grid_and_expression_input():
    from findiff import Identity
    from findiff.grids import Grid, NonEquidistantAxis

    d = WENO(0)
    with pytest.raises(NotImplementedError):
        d.set_grid(Grid(NonEquidistantAxis(0, np.linspace(0, 1, 11) ** 2)))
    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(WENO(0, 0.1)(Identity(), x), 1)


def test_upwind_matrix_with_integer_shape_and_numpy_scalar():
    x = np.linspace(0, 1, 11)
    dx = x[1] - x[0]
    f = np.cos(3 * x)
    vel = np.sin(2 * np.pi * x)

    d = Diff(0, dx, acc=3, upwind=vel)
    np.testing.assert_allclose(
        d.matrix(len(x)).toarray(), d.matrix((len(x),)).toarray()
    )
    np.testing.assert_allclose(d.matrix(np.int64(len(x))) @ f, d(f))

    d_neg = Diff(-1, dx, acc=2, upwind=vel)
    np.testing.assert_allclose(d_neg.matrix(len(x)) @ f, d_neg(f))

    for scalar_pos in (np.float64(dx), np.int64(0), np.array(0.0)):
        d_pos = Diff(0, dx, acc=2, upwind=scalar_pos)
        expected = Diff(0, dx, acc=2, upwind=1)
        np.testing.assert_allclose(
            d_pos.matrix(len(x)).toarray(), expected.matrix(len(x)).toarray()
        )
        np.testing.assert_allclose(d_pos(f), expected(f))

    for scalar_neg in (np.float64(-dx), np.array(-1.0)):
        d_neg_s = Diff(0, dx, acc=2, upwind=scalar_neg)
        expected = Diff(0, dx, acc=2, upwind=-1)
        np.testing.assert_allclose(
            d_neg_s.matrix(len(x)).toarray(), expected.matrix(len(x)).toarray()
        )
        np.testing.assert_allclose(d_neg_s(f), expected(f))


def test_upwind_valid_zero_and_integer_array_boundaries():
    x = np.linspace(0, 1, 9)
    dx = x[1] - x[0]
    f = np.sin(2 * x)

    d_zero = Diff(0, dx, acc=2, upwind=np.zeros(len(x)))
    np.testing.assert_allclose(d_zero(f), Diff(0, dx, acc=2, upwind=0)(f))
    np.testing.assert_allclose(d_zero.matrix(len(x)) @ f, d_zero(f))

    int_vel = np.array([1, -1, 0, 1, -2, 0, 3, -1, 0])
    d_int = Diff(0, dx, acc=2, upwind=int_vel)
    left = Diff(0, dx, acc=2, upwind=1)(f)
    right = Diff(0, dx, acc=2, upwind=-1)(f)
    np.testing.assert_allclose(d_int(f), np.where(int_vel >= 0, left, right))
    np.testing.assert_allclose(d_int.matrix(len(x)) @ f, d_int(f))

    with pytest.raises(ValueError, match="arrays"):
        Diff(0, 0.1, upwind=np.ones(5))(5.0)


def test_upwind_rejects_nonfinite_and_invalid_velocity_types():
    for bad_finite in (
        np.float64(np.nan),
        np.float64(np.inf),
        np.array([1.0, np.nan]),
        np.array([np.inf, -1.0]),
        np.array(np.nan),
    ):
        with pytest.raises(ValueError, match="finite"):
            Diff(0, 0.1, upwind=bad_finite)

    for bad_type in (
        True,
        np.bool_(True),
        np.complex128(1 + 1j),
        np.array([True, False]),
        np.array([1 + 2j, -1.0]),
        np.array(["1", "-1"]),
    ):
        with pytest.raises(TypeError, match="upwind"):
            Diff(0, 0.1, upwind=bad_type)


@pytest.mark.parametrize("acc", [1, 2, 3, 4])
@pytest.mark.parametrize("power", [1, 2, 3])
@pytest.mark.parametrize("periodic", [False, True])
def test_upwind_stencils_are_mirror_images(acc, power, periodic):
    n = 16
    positive = Diff(0, 0.1, acc=acc, upwind=1, periodic=periodic) ** power
    negative = Diff(0, 0.1, acc=acc, upwind=-1, periodic=periodic) ** power
    P = positive.matrix((n,)).toarray()
    N = negative.matrix((n,)).toarray()
    np.testing.assert_allclose(N, (-1) ** power * P[::-1, ::-1], atol=1e-9)
