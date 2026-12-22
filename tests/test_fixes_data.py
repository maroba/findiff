"""Regression tests for fractional derivatives, derivatives of noisy data,
xarray and dask arrays, symbolic formulas and grids."""

import warnings
from math import ceil

import numpy as np
import pytest
from scipy.special import gammainc

from findiff import Diff, FractionalDiff, SmoothDiff, tv_derivative
from findiff.fractional import fractional_weights
from findiff.grids import chebyshev_nodes, geometric, tanh_stretched

# --- fractional derivatives: weights on large grids ---------------------------


def reference_weights(mp, alpha, n, acc):
    """The convolution weights with the precision of mpmath, by the
    recurrence for the powers of a power series."""
    a = [mp.mpf(0)] * (acc + 1)
    for j in range(1, acc + 1):
        for i in range(j + 1):
            a[i] += mp.binomial(j, i) * (-1) ** i / mp.mpf(j)
    order = mp.mpf(alpha)
    weights = [a[0] ** order]
    for m in range(1, n):
        total = mp.mpf(0)
        for j in range(1, min(m, acc) + 1):
            total += ((order + 1) * j - m) * a[j] * weights[m - j]
        weights.append(total / (m * a[0]))
    return weights


def reference_starting_weights(mp, alpha, weights, row, exponents):
    """The starting weights of a row, from the conditions that the formula
    is exact for the powers x**q."""
    order = mp.mpf(alpha)
    count = len(exponents)
    system = mp.matrix(count, count)
    defect = mp.matrix(count, 1)
    for i, q in enumerate(exponents):
        q = mp.mpf(q)
        for j in range(count):
            system[i, j] = 1 if (j == 0 and q == 0) else mp.mpf(j) ** q
        reached = mp.fsum(
            weights[row - k] * (1 if (k == 0 and q == 0) else mp.mpf(k) ** q)
            for k in range(row + 1)
        )
        target = mp.gamma(q + 1) * mp.rgamma(q + 1 - order) * mp.mpf(row) ** (q - order)
        defect[i] = target - reached
    return mp.lu_solve(system, defect)


@pytest.mark.parametrize(
    "alpha, acc", [(0.5, 1), (0.5, 4), (1.5, 6), (2.5, 6), (-0.5, 5), (-2.5, 3)]
)
def test_fractional_weights_are_accurate_to_the_last_digits(alpha, acc):
    # the recurrence in floating point numbers lost 6 digits for alpha = 2.5
    # and acc = 6
    mp = pytest.importorskip("mpmath").mp.clone()
    mp.dps = 60
    n = 300
    weights = fractional_weights(alpha, n, acc)
    reference = reference_weights(mp, alpha, n, acc)
    for k in (0, 1, 7, 50, 150, n - 1):
        assert float(abs(mp.mpf(weights[k]) - reference[k])) <= 4e-16 * float(
            abs(reference[k])
        )


def test_fractional_weights_of_integer_order_end_exactly():
    # (3/2 - 2 z + z^2 / 2)^2 has five coefficients
    weights = fractional_weights(2, 9, acc=2)
    np.testing.assert_allclose(
        weights[:5], [2.25, -6.0, 5.5, -2.0, 0.25], rtol=0, atol=1e-14
    )
    assert np.all(weights[5:] == 0)
    assert np.all(fractional_weights(3, 30, acc=6)[19:] == 0)


@pytest.mark.parametrize("alpha, acc, n", [(1.5, 6, 1601), (2.5, 4, 1201)])
def test_starting_weights_on_a_large_grid(alpha, acc, n):
    # in floating point numbers, nothing was left of the starting weights on
    # grids of this size: -0.003 came out as 1.8e5 for alpha = 1.5, acc = 6
    mp = pytest.importorskip("mpmath").mp.clone()
    mp.dps = 60
    exponents = list(range(acc + ceil(alpha)))
    matrix = FractionalDiff(0, alpha, h=1.0, acc=acc).matrix(n).toarray()
    convolution = fractional_weights(alpha, n, acc)
    reference = reference_weights(mp, alpha, n, acc)
    count = len(exponents)
    for row in (20, n // 2, n - 1):
        starting = matrix[row, :count] - convolution[row - np.arange(count)]
        expected = reference_starting_weights(mp, alpha, reference, row, exponents)
        expected = np.array([float(v) for v in expected])
        scale = np.abs(expected).max()
        np.testing.assert_allclose(starting, expected, rtol=0, atol=1e-7 * scale)


@pytest.mark.parametrize(
    "alpha, acc, n, kind, side, bound",
    [
        (0.5, 6, 3201, "riemann-liouville", "left", 1e-12),
        (0.5, 6, 3201, "caputo", "right", 2e-11),
        (1.5, 6, 1601, "caputo", "left", 1e-6),
        (1.5, 6, 2401, "riemann-liouville", "both", 1e-7),
    ],
)
def test_fractional_derivative_on_a_large_grid(alpha, acc, n, kind, side, bound):
    # The errors, relative to the largest value, were 1.3e-10, 2.3e-10,
    # 5.5e-4 and 1.6e-5 (in the order of the parameters) and grew with the
    # number of points; they are now 4e-15, 7e-13, 2e-9 and 4e-10, the
    # round-off of the sums.
    x = np.linspace(0, 1, n)
    d = FractionalDiff(0, alpha, h=x[1] - x[0], kind=kind, side=side, acc=acc)
    if side == "both":
        # exact for x * (1 - x): the derivatives of its powers from both ends
        f = x * (1 - x)
        exact = -(_power_rule(x, alpha) + _power_rule(1 - x, alpha)) / (
            2 * np.cos(np.pi * alpha / 2)
        )
    elif kind == "caputo":
        t = x if side == "left" else 1 - x
        f = np.exp(t)
        exact = np.exp(t) * gammainc(ceil(alpha) - alpha, t)
    else:
        from scipy.special import erf

        f = np.exp(x)
        with np.errstate(divide="ignore"):
            exact = 1 / np.sqrt(np.pi * x) + np.exp(x) * erf(np.sqrt(x))
    inside = slice(1, -1)
    error = np.abs(d(f) - exact)[inside]
    assert error.max() < bound * np.abs(exact[inside]).max()


def _power_rule(t, alpha):
    """The Riemann-Liouville derivative of t * (1 - t) with the terminal 0."""
    from scipy.special import rgamma

    with np.errstate(divide="ignore", invalid="ignore"):
        return t ** (1 - alpha) * rgamma(2 - alpha) - 2 * t ** (2 - alpha) * rgamma(
            3 - alpha
        )


def test_starting_weights_for_fractional_exponents_on_a_large_grid():
    # exponents that are no integers take another path to the weights; the
    # error was 7.6e-6 and is 2.7e-9
    from scipy.special import factorial, gamma, rgamma

    n, alpha = 1601, 1.5
    x = np.linspace(0, 1, n)
    exponents = [0, 0.5, 1, 1.5, 2, 3, 4, 5]
    d = FractionalDiff(0, alpha, h=x[1] - x[0], acc=5, exponents=exponents)
    # sqrt(x) exp(x) is the sum of the powers x^(k + 1/2) / k!
    k = np.arange(40)[:, None]
    away = x[n // 4 :]
    exact = np.sum(
        gamma(k + 1.5) * rgamma(k + 1.5 - alpha) / factorial(k) * away ** (k - 1.0),
        axis=0,
    )
    error = np.abs(d(np.sqrt(x) * np.exp(x))[n // 4 :] - exact)
    assert error.max() < 1e-7 * np.abs(exact).max()


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_fractional_and_smooth_derivatives_keep_single_precision(dtype):
    x = np.linspace(0, 1, 41)
    f = (x**2).astype(dtype)
    h = x[1] - x[0]
    reference = Diff(0, h)(f).dtype
    assert reference == dtype
    fractional = FractionalDiff(0, 0.5, h=h, acc=2)(f)
    assert fractional.dtype == dtype
    exact = FractionalDiff(0, 0.5, h=h, acc=2)(f.astype(np.result_type(dtype, float)))
    np.testing.assert_allclose(fractional, exact, rtol=0, atol=1e-4)
    smooth = SmoothDiff(0, h, window=7, degree=2)(f)
    assert smooth.dtype == dtype
    np.testing.assert_allclose(smooth, 2 * x, rtol=0, atol=1e-3)
    # double precision and integers are not affected
    assert FractionalDiff(0, 0.5, h=h)(x).dtype == np.float64
    assert SmoothDiff(0, h, window=7)(np.arange(41)).dtype == np.float64


# --- derivatives of noisy data ------------------------------------------------


def test_smoothdiff_of_degree_zero_is_the_moving_average():
    savgol_filter = pytest.importorskip("scipy.signal").savgol_filter
    rng = np.random.RandomState(0)
    f = rng.standard_normal(40)
    smooth = SmoothDiff(0, 0.1, window=5, degree=0, deriv=0)
    result = smooth(f)
    average = np.convolve(f, np.full(5, 0.2), mode="valid")
    np.testing.assert_allclose(result[2:-2], average, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        result, savgol_filter(f, 5, 0, mode="interp"), rtol=0, atol=1e-13
    )
    assert smooth.accuracy == 2
    periodic = SmoothDiff(0, 0.1, window=3, degree=0, deriv=0, periodic=True)(f)
    np.testing.assert_allclose(
        periodic, (np.roll(f, 1) + f + np.roll(f, -1)) / 3, rtol=0, atol=1e-13
    )


def test_smoothdiff_degree_and_window_are_still_checked():
    with pytest.raises(ValueError, match="degree"):
        SmoothDiff(0, 0.1, window=5, degree=0, deriv=1)
    with pytest.raises(ValueError, match="window"):
        SmoothDiff(0, 0.1, window=1, degree=0, deriv=0)
    with pytest.raises(ValueError, match="window"):
        SmoothDiff(0, 0.1, window=3, degree=3)


def test_smoothdiff_takes_the_grid_of_set_grid():
    x = np.linspace(0, 2, 41)
    f = x**2
    operator = SmoothDiff(0, 0.01, window=5, degree=2) + Diff(0)
    operator.set_grid({0: x[1] - x[0]})
    np.testing.assert_allclose(operator(f), 4 * x, rtol=0, atol=1e-11)

    smooth = SmoothDiff(0, 0.01, window=5, degree=2)
    assert smooth(f)[20] == pytest.approx(2 * x[20] * 0.05 / 0.01)
    smooth.set_grid({0: x[1] - x[0]})
    np.testing.assert_allclose(smooth(f), 2 * x, rtol=0, atol=1e-11)
    assert smooth.noise_gain == pytest.approx(SmoothDiff(0, 0.05, 5, 2).noise_gain)

    # the coordinates of a non-uniform grid
    stretched = x**2 + x
    smooth.set_grid({0: {"coords": stretched}})
    np.testing.assert_allclose(smooth(stretched**2), 2 * stretched, rtol=0, atol=1e-9)

    # a grid without the axis of the operator leaves it alone
    smooth.set_grid({1: 0.3})
    np.testing.assert_allclose(smooth(stretched**2), 2 * stretched, rtol=0, atol=1e-9)


def test_smoothdiff_set_grid_with_periodic_axes():
    n = 40
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    smooth = SmoothDiff(0, 1.0, window=7, degree=4, periodic=True)
    smooth.set_grid({0: x[1] - x[0]})
    assert smooth.periodic
    np.testing.assert_allclose(smooth(np.sin(x)), np.cos(x), rtol=0, atol=1e-3)

    smooth = SmoothDiff(0, 1.0, window=7, degree=4)
    smooth.set_grid({0: {"h": x[1] - x[0], "periodic": True}})
    assert smooth.periodic
    np.testing.assert_allclose(smooth(np.sin(x)), np.cos(x), rtol=0, atol=1e-3)

    with pytest.raises(ValueError, match="uniform grids only"):
        smooth.set_grid({0: {"coords": x, "period": 2 * np.pi}})


def test_tv_derivative_warns_if_it_did_not_converge():
    x = np.linspace(-1, 1, 61)
    f = np.abs(x) + 0.01 * np.random.RandomState(0).standard_normal(x.size)
    h = x[1] - x[0]
    with pytest.warns(RuntimeWarning, match="did not converge in 5 iterations"):
        rough = tv_derivative(f, h, alpha=1e-2, iterations=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        converged = tv_derivative(f, h, alpha=1e-2)
    # the warning was about a result that is far off
    assert np.abs(rough - converged).max() > 0.05


# --- xarray and dask ----------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [np.float32, np.complex64, np.float64, np.int32, np.complex128]
)
def test_dask_result_has_the_dtype_of_the_numpy_result(dtype):
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 30)
    f = (10 * x**2).astype(dtype)
    d = Diff(0, x[1] - x[0])
    operators = [d, d**2, 2 * d, 2.5 * d, 1j * d, d + 1, d**2 - 3 * d, d / 2]
    for operator in operators:
        expected = operator(f)
        lazy = operator(da.from_array(f, chunks=10))
        result = lazy.compute()
        assert lazy.dtype == expected.dtype
        assert result.dtype == expected.dtype
        scale = np.abs(expected).max()
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5 * scale)


def test_dask_keeps_single_precision_inside_a_dataarray():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 30)
    u = xr.DataArray((x**2).astype(np.float32), dims="x", coords={"x": x})
    result = Diff("x")(u.chunk({"x": 10}))
    assert result.dtype == np.float32
    assert result.compute().dtype == np.float32
    assert Diff("x")(u).dtype == np.float32


def test_period_with_a_uniform_coordinate():
    xr = pytest.importorskip("xarray")
    lon = np.arange(0, 360, 2.0)
    values = np.sin(np.deg2rad(lon))
    u = xr.DataArray(values, dims="lon", coords={"lon": lon})
    for order in (1, 2):
        result = (Diff("lon", period=360.0, acc=4) ** order)(u)
        expected = (Diff("lon", periodic=True, acc=4) ** order)(u)
        np.testing.assert_array_equal(result.values, expected.values)
    exact = np.cos(np.deg2rad(lon)) * np.pi / 180
    np.testing.assert_allclose(
        Diff("lon", period=360, acc=4)(u).values, exact, rtol=0, atol=1e-8
    )
    # a period that is n * h up to rounding
    theta = xr.DataArray(
        values, dims="t", coords={"t": np.linspace(0, 2 * np.pi, 180, endpoint=False)}
    )
    np.testing.assert_array_equal(
        Diff("t", period=2 * np.pi)(theta).values,
        Diff("t", periodic=True)(theta).values,
    )


def test_period_with_a_uniform_coordinate_and_dask():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    lon = np.arange(0, 360, 2.0)
    u = xr.DataArray(np.sin(np.deg2rad(lon)), dims="lon", coords={"lon": lon})
    result = Diff("lon", period=360.0)(u.chunk({"lon": 50})).compute()
    expected = Diff("lon", periodic=True)(u)
    np.testing.assert_allclose(result.values, expected.values, rtol=0, atol=1e-15)


def test_period_that_does_not_fit_a_uniform_coordinate():
    xr = pytest.importorskip("xarray")
    lon = np.arange(0, 360, 2.0)
    values = np.sin(np.deg2rad(lon))
    u = xr.DataArray(values, dims="lon", coords={"lon": lon})
    # a wider step across the end: the non-uniform periodic grid
    result = Diff("lon", period=364.0)(u)
    expected = Diff(0, lon, period=364.0)(values)
    np.testing.assert_array_equal(result.values, expected)
    # the end point of the period must not be on the grid
    closed = np.linspace(0, 360, 181)
    v = xr.DataArray(np.sin(np.deg2rad(closed)), dims="lon", coords={"lon": closed})
    with pytest.raises(ValueError, match="end point of the period"):
        Diff("lon", period=360.0)(v)
    with pytest.raises(ValueError, match="must be larger than the distance 358.0"):
        Diff("lon", period=300.0)(u)
    with pytest.raises(TypeError, match="`period` must be a number"):
        Diff("lon", period="360")(u)


# --- symbolic formulas --------------------------------------------------------


def test_symbolic_diff_refuses_unsuitable_offsets_and_degrees():
    pytest.importorskip("sympy")
    from findiff import SymbolicDiff, SymbolicMesh

    mesh = SymbolicMesh("x")
    u = mesh.create_symbol("u")
    d2 = SymbolicDiff(mesh, degree=2)
    with pytest.raises(ValueError, match="needs at least 3 offsets, got 2"):
        d2(u, 0, offsets=[0, 1])
    with pytest.raises(ValueError, match="offsets must be distinct"):
        d2(u, 0, offsets=[-1, 0, 0, 1])
    for degree in (-1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="non-negative integer"):
            SymbolicDiff(mesh, degree=degree)
    # the smallest stencil still works
    formula = d2(u, 0, offsets=[-1, 0, 1])
    h = mesh.spacing[0]
    assert (formula - (u[-1] - 2 * u[0] + u[1]) / h**2).simplify() == 0


# --- grids --------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: geometric(0, 1, 100, ratio=1e10),  # the powers overflow
        lambda: geometric(0, 1, 2000, ratio=1.5),
        lambda: geometric(0, 1, 30, ratio=1e-3),  # points coincide at the end
        lambda: geometric(1e6, 1e6 + 1, 60, ratio=2.0),
        lambda: tanh_stretched(0, 1, 100, strength=50.0),
        lambda: tanh_stretched(0, 1, 100, strength=40.0, cluster="start"),
        lambda: tanh_stretched(0, 1, 100, strength=40.0, cluster="end"),
        lambda: chebyshev_nodes(1e8, 1e8 + 1e-6, 1000),
    ],
)
def test_grids_whose_points_coincide_are_refused(make):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="not distinct floating point numbers"):
            make()


def test_strongly_stretched_grids_that_can_be_represented():
    for x in (
        geometric(0, 1, 50, ratio=100.0),
        geometric(0, 1, 5, ratio=1e80),
        geometric(0, 1, 30, ratio=0.5),
        tanh_stretched(0, 1, 100, strength=20.0),
        tanh_stretched(-3, 5, 100, strength=15.0, cluster="end"),
        chebyshev_nodes(-1, 1, 1001),
    ):
        assert np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)
    x = geometric(0, 1, 4, ratio=2)
    np.testing.assert_allclose(x, [0, 1 / 7, 3 / 7, 1], rtol=0, atol=1e-15)


def test_operator_does_not_follow_changes_of_the_coordinate_array():
    base = np.linspace(0, 1, 21) ** 2 + np.linspace(0, 1, 21)
    f = np.sin(base)
    exact = np.cos(base)

    # changed before the operator is first applied
    x = base.copy()
    d = Diff(0, x)
    x *= 2.0
    assert np.abs(d(f) - exact).max() < 5e-3
    np.testing.assert_array_equal(d.axis.coords, base)

    # changed between two uses with different accuracy orders
    x = base.copy()
    d = Diff(0, x)
    first = d(f)
    x *= 2.0
    np.testing.assert_array_equal(d(f), first)
    assert np.abs(d(f, acc=4) - exact).max() < 5e-4
    np.testing.assert_allclose(d.matrix(f.shape) @ f, first, rtol=0, atol=1e-12)

    # the grid of set_grid
    x = base.copy()
    d = Diff(0)
    d.set_grid({0: {"coords": x}})
    x[:] = np.arange(21)
    assert np.abs(d(f) - exact).max() < 5e-3

    # other operators with coordinates
    x = base.copy()
    smooth = SmoothDiff(0, x, window=5, degree=2)
    x *= 2.0
    np.testing.assert_allclose(smooth(base**2), 2 * base, rtol=0, atol=1e-10)
