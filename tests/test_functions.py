import math

import numpy as np
import pytest

from findiff import derivative
from findiff.functions import DerivativeResult, gradient, hessian, jacobian


def rosenbrock(v):
    return (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2


def rosenbrock_hessian(v):
    x, y = v
    return np.array([[1200 * x**2 - 400 * y + 2, -400 * x], [-400 * x, 200.0]])


# --- acceptance ----------------------------------------------------------------


def test_richardson_reaches_ten_digits():
    result = derivative(np.exp, 1.0, richardson=True)
    assert abs(result.value - np.e) / np.e < 1e-10
    assert result.error < 1e-10


def test_complex_step_is_exact_to_round_off():
    result = derivative(np.exp, 1.0, method="complex")
    assert abs(result.value - np.e) / np.e < 1e-15


@pytest.mark.parametrize("point", [[1.0, 1.0], [-1.2, 1.0], [0.5, -0.3]])
def test_hessian_of_rosenbrock(point):
    exact = rosenbrock_hessian(point)
    scale = np.abs(exact).max()
    assert np.abs(hessian(rosenbrock, point).value - exact).max() < 1e-6 * scale
    for kwargs in ({"acc": 4}, {"richardson": True}):
        result = hessian(rosenbrock, point, **kwargs)
        assert np.abs(result.value - exact).max() < 1e-9 * scale
    np.testing.assert_array_equal(result.value, result.value.T)


# --- derivative ----------------------------------------------------------------


@pytest.mark.parametrize("method", ["central", "forward", "backward"])
@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_measured_order_with_fixed_steps(method, acc, n):
    exact = np.sin(0.7 + n * np.pi / 2)  # the n-th derivative of sin
    steps = (0.2, 0.1) if method == "central" else (0.1, 0.05)
    errors = [
        abs(derivative(np.sin, 0.7, n=n, acc=acc, step=h, method=method).value - exact)
        for h in steps
    ]
    order = np.log2(errors[0] / errors[1])
    assert order > acc - 0.5


@pytest.mark.parametrize(
    "f, df, x",
    [
        (np.exp, np.exp, 1.0),
        (np.sin, np.cos, 2.0),
        (np.log, lambda x: 1 / x, 3.0),
        (np.arctan, lambda x: 1 / (1 + x**2), -10.0),
        (lambda x: x**5, lambda x: 5 * x**4, 1e3),
        (np.cos, lambda x: -np.sin(x), 1e-3),
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"acc": 4},
        {"richardson": True},
        {"method": "forward"},
        {"method": "complex"},
    ],
)
def test_error_estimates_are_honest(f, df, x, kwargs):
    result = derivative(f, x, **kwargs)
    error = abs(result.value - df(x))
    assert error <= 10 * result.error + 1e-15 * abs(df(x))
    # and the default steps give several correct digits
    digits = {"method": "forward"} == kwargs and 7 or 9
    assert error < 10.0**-digits * max(abs(df(x)), 1)


def test_higher_derivatives_with_richardson():
    for n, tolerance in ((2, 1e-11), (3, 1e-9), (4, 1e-7)):
        result = derivative(np.exp, 1.0, n=n, acc=4, richardson=True)
        assert abs(result.value - np.e) / np.e < tolerance
        assert result.error < 100 * tolerance


def test_arrays_of_points():
    x = np.linspace(0, 3, 7).reshape(7, 1) + np.array([0, 0.5])
    result = derivative(np.sin, x, richardson=True)
    assert result.value.shape == x.shape == result.error.shape == result.step.shape
    np.testing.assert_allclose(result.value, np.cos(x), atol=1e-12)
    plain = derivative(np.sin, x.ravel())
    np.testing.assert_allclose(plain.value, np.cos(x.ravel()), atol=1e-9)


def test_functions_that_take_only_numbers():
    result = derivative(math.exp, 1.0, acc=4)
    assert abs(result.value - np.e) < 1e-10
    np.testing.assert_allclose(
        derivative(math.sin, [0.0, 1.0]).value, np.cos([0.0, 1.0]), atol=1e-9
    )


def test_complex_valued_functions():
    result = derivative(lambda x: np.exp(1j * x), 0.5, richardson=True)
    assert isinstance(result.value, complex)
    assert abs(result.value - 1j * np.exp(0.5j)) < 1e-12


def test_one_sided_differences_stay_inside_the_domain():
    def f(x):
        if np.any(np.asarray(x) < 0):
            raise AssertionError("evaluated outside the domain")
        return np.exp(x)

    result = derivative(f, 0.0, method="forward", acc=4)
    assert abs(result.value - 1) < 1e-10
    result = derivative(lambda x: f(-x), 0.0, method="backward", richardson=True)
    assert abs(result.value + 1) < 1e-12


def test_given_steps():
    result = derivative(np.exp, 1.0, step=1e-3)
    assert result.step == 1e-3
    assert abs(result.value - np.e) < 1e-6
    result = derivative(np.exp, 100.0, step=0.5, richardson=True)
    assert abs(result.value - np.exp(100)) / np.exp(100) < 1e-10
    assert result.step <= 0.5


def test_steps_are_relative_to_the_point():
    small, large = derivative(np.exp, 1.0), derivative(lambda x: x**2, 1e6)
    assert large.step == small.step
    assert abs(large.value - 2e6) / 2e6 < 1e-9


def test_result_unpacks():
    value, error, step = derivative(np.exp, 0.0)
    assert isinstance(value, float) and isinstance(error, float)
    assert isinstance(step, float)
    assert isinstance(derivative(np.exp, 0.0), DerivativeResult)


# --- several variables -----------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"acc": 4},
        {"richardson": True},
        {"method": "complex"},
        {"method": "forward"},
    ],
)
def test_gradient(kwargs):
    point = np.array([-1.2, 1.0])
    exact = np.array(
        [
            -2 * (1 - point[0]) - 400 * point[0] * (point[1] - point[0] ** 2),
            200 * (point[1] - point[0] ** 2),
        ]
    )
    result = gradient(rosenbrock, point, **kwargs)
    assert result.value.shape == result.error.shape == (2,)
    tolerance = 1e-5 if kwargs.get("method") == "forward" else 1e-8
    np.testing.assert_allclose(result.value, exact, rtol=tolerance)
    assert np.all(np.abs(result.value - exact) <= 10 * result.error + 1e-13)


@pytest.mark.parametrize("kwargs", [{}, {"richardson": True}, {"method": "complex"}])
def test_jacobian(kwargs):
    def polar(v):
        return np.array([v[0] * np.cos(v[1]), v[0] * np.sin(v[1]), v[0] ** 2])

    point = np.array([2.0, 0.3])
    exact = np.array(
        [
            [np.cos(0.3), -2 * np.sin(0.3)],
            [np.sin(0.3), 2 * np.cos(0.3)],
            [4.0, 0.0],
        ]
    )
    result = jacobian(polar, point, **kwargs)
    assert result.value.shape == result.error.shape == result.step.shape == (3, 2)
    np.testing.assert_allclose(result.value, exact, atol=1e-8)


def test_hessian_in_three_variables_with_a_given_step():
    def f(v):
        return np.sin(v[0]) * v[1] ** 2 + np.exp(v[2] * v[0])

    x, y, z = 0.4, 1.5, -0.7
    exact = np.array(
        [
            [
                -np.sin(x) * y**2 + z**2 * np.exp(z * x),
                2 * y * np.cos(x),
                np.exp(z * x) * (1 + z * x),
            ],
            [2 * y * np.cos(x), 2 * np.sin(x), 0.0],
            [np.exp(z * x) * (1 + z * x), 0.0, x**2 * np.exp(z * x)],
        ]
    )
    result = hessian(f, [x, y, z], acc=4, step=1e-2)
    np.testing.assert_allclose(result.value, exact, atol=1e-7)
    assert np.all(result.step == 1e-2)
    assert np.all(np.abs(result.value - exact) <= 10 * result.error + 1e-12)
    result = hessian(f, [x, y, z], richardson=True)
    np.testing.assert_allclose(result.value, exact, atol=1e-10)


# --- input checks ------------------------------------------------------------------


@pytest.mark.parametrize(
    "call, error, match",
    [
        (lambda: derivative(np.exp, 1.0, n=0), ValueError, "positive"),
        (lambda: derivative(np.exp, 1.0, n=1.0), TypeError, "integer"),
        (lambda: derivative(np.exp, 1.0, acc=3), ValueError, "even"),
        (lambda: derivative(np.exp, 1.0, acc=2.0), TypeError, "even"),
        (lambda: derivative(np.exp, 1.0, method="spectral"), ValueError, "method"),
        (lambda: derivative(np.exp, 1.0, n=2, method="complex"), ValueError, "first"),
        (
            lambda: derivative(np.exp, 1.0, method="complex", richardson=True),
            ValueError,
            "Richardson",
        ),
        (lambda: derivative(np.exp, 1.0, step=-1e-3), ValueError, "step"),
        (lambda: derivative(np.exp, 1.0, step=0.0), ValueError, "step"),
        (lambda: gradient(rosenbrock, [[1.0, 1.0]]), ValueError, "1D"),
        (lambda: gradient(rosenbrock, []), ValueError, "1D"),
        (lambda: gradient(rosenbrock, ["a", "b"]), TypeError, "point"),
        (lambda: gradient(lambda v: v, [1.0, 2.0]), ValueError, "jacobian"),
        (lambda: jacobian(rosenbrock, [1.0, 2.0]), ValueError, "gradient"),
        (lambda: gradient(rosenbrock, [1.0, 2.0], method="x"), ValueError, "method"),
        (lambda: jacobian(rosenbrock, [1.0, 2.0], acc=5), ValueError, "even"),
        (lambda: hessian(rosenbrock, [1.0, 2.0], acc=3), ValueError, "even"),
        (lambda: hessian(rosenbrock, [1.0, 2.0], step=-1), ValueError, "step"),
    ],
)
def test_invalid_input(call, error, match):
    with pytest.raises(error, match=match):
        call()
