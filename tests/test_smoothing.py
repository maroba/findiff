import numpy as np
import pytest
from scipy.signal import savgol_coeffs, savgol_filter

from findiff import (
    Diff,
    SmoothDiff,
    coefficients,
    tikhonov_derivative,
    tv_derivative,
)
from findiff.coefs import least_squares_coefficients

# --- least_squares_coefficients ---------------------------------------------


@pytest.mark.parametrize(
    "window, degree, deriv", [(5, 2, 0), (7, 2, 1), (11, 3, 1), (11, 4, 2), (9, 5, 3)]
)
def test_least_squares_coefficients_equal_savgol(window, degree, deriv):
    half = window // 2
    c = least_squares_coefficients(deriv, range(-half, half + 1), degree)
    expected = savgol_coeffs(window, degree, deriv=deriv, use="dot")
    np.testing.assert_allclose(c["coefficients"], expected, atol=1e-12)
    np.testing.assert_array_equal(c["offsets"], np.arange(-half, half + 1))


def test_least_squares_with_as_many_points_as_coefficients_is_a_finite_difference():
    c = least_squares_coefficients(2, [-2, -1, 0, 1, 2], degree=4)
    expected = coefficients(2, acc=4)["center"]
    np.testing.assert_allclose(
        c["coefficients"], np.array(expected["coefficients"], float), atol=1e-12
    )
    assert c["accuracy"] == expected["accuracy"] == 4


@pytest.mark.parametrize("deriv, degree", [(0, 2), (1, 3), (2, 3), (1, 4)])
def test_least_squares_weights_are_exact_for_polynomials(deriv, degree):
    offsets = np.array([-2.5, -1.7, -0.4, 0.3, 1.1, 2.0, 2.9, 3.4])
    c = least_squares_coefficients(deriv, offsets, degree)
    for power in range(degree + 1):
        value = c["coefficients"] @ c["offsets"] ** power
        expected = (
            np.prod(np.arange(power, power - deriv, -1)) if power == deriv else 0.0
        )
        assert abs(value - expected) < 1e-10
    assert c["accuracy"] >= degree + 1 - deriv


def test_least_squares_accuracy_and_symmetry():
    # on symmetric offsets, odd derivatives have odd weights and gain an order
    c = least_squares_coefficients(1, range(-5, 6), degree=3)
    assert c["accuracy"] == 4
    np.testing.assert_array_equal(c["coefficients"], -c["coefficients"][::-1])
    assert c["coefficients"][5] == 0
    # degrees 3 and 4 give the same first derivative
    d = least_squares_coefficients(1, range(-5, 6), degree=4)
    np.testing.assert_allclose(c["coefficients"], d["coefficients"], atol=1e-14)
    # unsorted offsets are sorted
    e = least_squares_coefficients(1, [2, -1, 0, 1, -2], degree=2)
    np.testing.assert_array_equal(e["offsets"], [-2, -1, 0, 1, 2])


def test_least_squares_weights_reduce_noise():
    smooth = least_squares_coefficients(1, range(-5, 6), degree=3)["coefficients"]
    plain = np.array(coefficients(1, acc=4)["center"]["coefficients"], float)
    # same accuracy order 4, but 15 times less noise power
    assert np.sum(smooth**2) < np.sum(plain**2) / 10


@pytest.mark.parametrize(
    "args, error, match",
    [
        ((1, [0, 1, 2], 0), ValueError, "degree"),
        ((2, [0, 1, 2], 1), ValueError, "degree"),
        ((1, [0, 1, 2], 1.5), ValueError, "degree"),
        ((1, [0, 1, 2], True), ValueError, "degree"),
        ((1, [0, 1], 2), ValueError, "at least 3 points"),
        ((1, [0, 1, 1], 1), ValueError, "distinct"),
        ((1, [0, 1, np.nan], 1), ValueError, "finite"),
        ((-1, [0, 1, 2], 1), ValueError, "non-negative"),
        ((1.5, [0, 1, 2], 1), ValueError, "non-negative"),
    ],
)
def test_least_squares_input_checks(args, error, match):
    with pytest.raises(error, match=match):
        least_squares_coefficients(*args)


# --- SmoothDiff ---------------------------------------------------------------


def noisy(n=101, seed=0):
    x = np.linspace(0, 1, n)
    rng = np.random.RandomState(seed)
    return x, np.sin(3 * x) + 0.01 * rng.standard_normal(n)


@pytest.mark.parametrize(
    "window, degree, deriv", [(11, 3, 1), (7, 2, 1), (11, 2, 0), (9, 4, 2), (15, 5, 1)]
)
def test_smooth_diff_equals_savgol_filter(window, degree, deriv):
    x, f = noisy()
    h = x[1] - x[0]
    d = SmoothDiff(0, h, window=window, degree=degree, deriv=deriv)
    expected = savgol_filter(f, window, degree, deriv=deriv, delta=h, mode="interp")
    scale = h**-deriv
    # also at the boundary, where both fit the first and last window
    assert np.max(np.abs(d(f) - expected)) < 1e-12 * scale
    periodic = SmoothDiff(0, h, window, degree, deriv, periodic=True)
    expected = savgol_filter(f, window, degree, deriv=deriv, delta=h, mode="wrap")
    assert np.max(np.abs(periodic(f) - expected)) < 1e-12 * scale


def test_smooth_diff_defaults():
    d = SmoothDiff(0, 0.1)
    assert (d.window, d.degree, d.deriv, d.accuracy) == (11, 3, 1, 4)
    assert str(d) == "SmoothDiff(axis=0, window=11, degree=3, deriv=1)"
    d.set_accuracy(6)  # no effect: the window and the degree fix the accuracy
    assert d.accuracy == 4


def test_smooth_diff_is_exact_for_polynomials_on_uniform_and_non_uniform_grids():
    x = np.linspace(-1, 2, 40)
    d = SmoothDiff(0, x[1] - x[0], window=9, degree=3)
    np.testing.assert_allclose(d(x**3 - x), 3 * x**2 - 1, atol=1e-10)
    rng = np.random.RandomState(1)
    xs = np.sort(rng.uniform(-1, 2, 60))
    d = SmoothDiff(0, xs, window=9, degree=3, deriv=2)
    np.testing.assert_allclose(d(xs**3 - xs), 6 * xs, atol=1e-8)
    # uniform coordinates give the same as the spacing
    f = np.cos(x)
    np.testing.assert_allclose(
        SmoothDiff(0, x, 9, 3)(f), SmoothDiff(0, x[1] - x[0], 9, 3)(f), atol=1e-12
    )


@pytest.mark.parametrize("window, degree, order", [(11, 3, 4), (9, 2, 2), (7, 4, 4)])
def test_smooth_diff_measured_order(window, degree, order):
    errors = []
    sizes = (101, 201, 401)
    for n in sizes:
        x = np.linspace(0, 1, n)
        d = SmoothDiff(0, x[1] - x[0], window=window, degree=degree)
        errors.append(np.max(np.abs(d(np.sin(3 * x)) - 3 * np.cos(3 * x))))
    measured = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # the boundary windows are one-sided and of order degree
    assert np.all(measured > min(order, degree) - 0.3)


def test_smooth_diff_noise_amplification_is_smaller_than_diff():
    n, h = 2001, 1e-3
    rng = np.random.RandomState(2)
    noise = rng.standard_normal((n, 50))
    smooth = SmoothDiff(0, h, window=11, degree=3)
    plain = Diff(0, h, acc=4)
    std_smooth = np.std(smooth(noise)[20:-20])
    std_plain = np.std(plain(noise)[20:-20])
    assert std_smooth < std_plain / 3
    assert abs(std_smooth / smooth.noise_gain - 1) < 0.05


def test_smooth_diff_along_axes_and_as_matrix():
    x = np.linspace(0, 1, 30)
    y = np.linspace(0, 2, 25)
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = X**2 * Y**3
    d_dy = SmoothDiff(1, y[1] - y[0], window=7, degree=3)
    np.testing.assert_allclose(d_dy(f), 3 * X**2 * Y**2, atol=1e-10)
    np.testing.assert_allclose(SmoothDiff(-1, y, 7, 3)(f), d_dy(f), atol=1e-10)
    np.testing.assert_allclose(
        d_dy.matrix(f.shape) @ f.reshape(-1), d_dy(f).reshape(-1), atol=1e-10
    )
    d_dx = SmoothDiff(0, x[1] - x[0], window=7, degree=3)
    np.testing.assert_allclose(d_dx.matrix(30) @ x**3, 3 * x**2, atol=1e-10)


def test_smooth_diff_in_expressions():
    x = np.linspace(0, 1, 50)
    h = x[1] - x[0]
    d = SmoothDiff(0, h, window=7, degree=3)
    f = x**3
    np.testing.assert_allclose((2 * d + Diff(0, h, acc=4))(f), 9 * x**2, atol=1e-9)
    second = SmoothDiff(0, h, window=7, degree=3, deriv=2)
    np.testing.assert_allclose(second(f), 6 * x, atol=1e-8)
    # an expression as the argument is evaluated first
    np.testing.assert_allclose(d(d, f), second(f), atol=1e-6)
    # integers and complex numbers
    np.testing.assert_allclose(d(np.arange(50)), np.ones(50) / h, atol=1e-9)
    np.testing.assert_allclose(d(1j * f), 3j * x**2, atol=1e-10)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"window": 10}, ValueError, "odd"),
        ({"window": 3, "degree": 3}, ValueError, "window"),
        ({"degree": 0}, ValueError, "degree"),
        ({"degree": 1, "deriv": 2}, ValueError, "degree"),
        ({"deriv": -1}, ValueError, "deriv"),
        ({"deriv": 1.0}, ValueError, "deriv"),
        ({"periodic": 1}, TypeError, "periodic"),
        ({"grid": -1.0}, ValueError, "Spacing"),
        ({"grid": "x"}, TypeError, "grid"),
        ({"grid": None}, TypeError, "grid"),
        ({"grid": np.linspace(0, 1, 20), "periodic": True}, ValueError, "uniform"),
        ({"axis": 0.5}, TypeError, "axis"),
    ],
)
def test_smooth_diff_input_checks(kwargs, error, match):
    with pytest.raises(error, match=match):
        SmoothDiff(**kwargs)


def test_smooth_diff_checks_the_array():
    d = SmoothDiff(1, 0.1, window=11)
    with pytest.raises(ValueError, match="axis 1"):
        d(np.ones(20))
    with pytest.raises(ValueError, match="at least 11 points"):
        d(np.ones((3, 8)))
    coords = SmoothDiff(0, np.linspace(0, 1, 20), window=5)
    with pytest.raises(ValueError, match="20 coordinates"):
        coords(np.ones(21))
    with pytest.raises(ValueError, match="uniform"):
        _ = coords.noise_gain


# --- Tikhonov and total variation ----------------------------------------------


def test_tikhonov_converges_to_the_derivative_without_noise():
    x = np.linspace(0, 1, 101)
    f = np.sin(3 * x)
    errors = [
        np.abs(tikhonov_derivative(f, x[1] - x[0], alpha) - 3 * np.cos(3 * x))
        for alpha in (1e-4, 1e-6, 1e-8, 1e-10)
    ]
    largest = [np.max(e) for e in errors]
    assert largest[0] > largest[1] > largest[2] > largest[3]
    # the penalty flattens the derivative at the ends; inside, the error is
    # that of the trapezoidal sums
    assert np.max(errors[3][10:-10]) < 1e-3


def test_tikhonov_and_tv_are_exact_for_linear_data_and_ignore_constants():
    x = np.linspace(-1, 1, 41)
    h = x[1] - x[0]
    for method in (tikhonov_derivative, tv_derivative):
        np.testing.assert_allclose(method(2 * x + 5, h, 1e-2), 2, atol=1e-6)
        rng = np.random.RandomState(3)
        f = np.cos(x) + 0.01 * rng.standard_normal(x.size)
        np.testing.assert_allclose(
            method(f + 100, h, 1e-3), method(f, h, 1e-3), atol=1e-6
        )


def test_tikhonov_beats_finite_differences_on_noisy_data():
    x = np.linspace(0, 1, 201)
    rng = np.random.RandomState(4)
    f = np.sin(2 * np.pi * x) + 0.01 * rng.standard_normal(x.size)
    exact = 2 * np.pi * np.cos(2 * np.pi * x)
    h = x[1] - x[0]
    error = np.sqrt(np.mean((tikhonov_derivative(f, h, 1e-6) - exact) ** 2))
    naive = np.sqrt(np.mean((np.gradient(f, h) - exact) ** 2))
    assert error < naive / 5


def test_tv_derivative_keeps_the_jump_of_the_derivative_of_abs():
    x = np.linspace(-1, 1, 201)
    h = x[1] - x[0]
    rng = np.random.RandomState(5)
    f = np.abs(x) + 0.01 * rng.standard_normal(x.size)
    tv = tv_derivative(f, h, alpha=1e-3)
    away = np.abs(x) > 0.05
    assert np.max(np.abs(tv - np.sign(x))[away]) < 0.05
    # the jump takes one or two grid steps, not the width of a window
    assert tv[98] < -0.9 and tv[102] > 0.9
    smooth = SmoothDiff(0, h, window=21, degree=2)(f)
    assert smooth[98] > -0.9 and smooth[102] < 0.9
    tikhonov = tikhonov_derivative(f, h, alpha=1e-5)
    assert tikhonov[98] > -0.9 and tikhonov[102] < 0.9


def test_tv_derivative_is_piecewise_constant_with_large_alpha():
    x = np.linspace(0, 1, 101)
    f = np.where(x < 0.5, x, 0.5 + 3 * (x - 0.5))
    u = tv_derivative(f, x[1] - x[0], alpha=1e-4)
    np.testing.assert_allclose(u[x < 0.45], 1, atol=0.02)
    np.testing.assert_allclose(u[x > 0.55], 3, atol=0.02)


def test_tv_derivative_iterations_and_tolerance():
    x, f = noisy(81)
    h = x[1] - x[0]
    tight = tv_derivative(f, h, 1e-3, tol=1e-9)
    with pytest.warns(RuntimeWarning, match="did not converge in 3 iterations"):
        loose = tv_derivative(f, h, 1e-3, iterations=3)
    assert np.max(np.abs(loose - tight)) > np.max(
        np.abs(tv_derivative(f, h, 1e-3) - tight)
    )


@pytest.mark.parametrize("method", [tikhonov_derivative, tv_derivative])
@pytest.mark.parametrize(
    "args, error, match",
    [
        ((np.ones((3, 3)), 0.1, 1.0), ValueError, "1D"),
        ((np.ones(2), 0.1, 1.0), ValueError, "at least 3"),
        ((np.array([1.0, np.nan, 2.0]), 0.1, 1.0), ValueError, "finite"),
        ((np.array([True, False, True]), 0.1, 1.0), TypeError, "real"),
        ((np.ones(5) * 1j, 0.1, 1.0), TypeError, "real"),
        ((np.ones(5), 0.0, 1.0), ValueError, "`h`"),
        ((np.ones(5), 0.1, -1.0), ValueError, "`alpha`"),
        ((np.ones(5), 0.1, True), ValueError, "`alpha`"),
        ((np.ones(5), 0.1, np.inf), ValueError, "`alpha`"),
    ],
)
def test_regularized_input_checks(method, args, error, match):
    with pytest.raises(error, match=match):
        method(*args)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"iterations": 0}, "iterations"),
        ({"iterations": 2.5}, "iterations"),
        ({"tol": 0}, "tol"),
        ({"tol": "small"}, "tol"),
    ],
)
def test_tv_derivative_input_checks(kwargs, match):
    with pytest.raises(ValueError, match=match):
        tv_derivative(np.ones(5), 0.1, 1.0, **kwargs)
