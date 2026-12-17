from math import ceil, comb

import numpy as np
import pytest
from scipy.special import erfcx, gamma, gammainc, rgamma

from findiff import (
    PDE,
    BoundaryConditions,
    Diff,
    FractionalDiff,
    Identity,
    TimeDependentPDE,
)
from findiff.fractional import fractional_weights


def exp_derivative(alpha, x, caputo=False):
    """The Riemann-Liouville (or Caputo) derivative of exp(x) of order alpha,
    sum over k of x^(k - alpha) / Gamma(k + 1 - alpha)."""
    first = max(ceil(alpha), 0) if caputo else 0
    result = np.zeros_like(x)
    inner = x > 0
    for k in range(first, 80):
        coef = rgamma(k + 1 - alpha)
        if coef != 0:
            result[inner] += coef * x[inner] ** (k - alpha)
    return result


def errors(alpha, acc, kind="riemann-liouville", sizes=(81, 161), **kwargs):
    caputo = kind == "caputo"
    result = []
    for n in sizes:
        x = np.linspace(0, 1, n)
        d = FractionalDiff(0, alpha, h=x[1], kind=kind, acc=acc, **kwargs)
        error = d(np.exp(x)) - exp_derivative(alpha, x, caputo)
        result.append(np.abs(error[1:]).max())
    return np.array(result)


# --- weights ---------------------------------------------------------------


def test_weights_are_binomial_coefficients():
    alpha = 0.7
    expected = [1.0]
    for k in range(1, 10):
        expected.append(expected[-1] * (k - 1 - alpha) / k)
    np.testing.assert_allclose(fractional_weights(alpha, 10), expected)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_weights_of_integer_orders_are_backward_differences(order):
    expected = [(-1) ** k * comb(order, k) for k in range(order + 1)]
    expected += [0] * 3
    np.testing.assert_allclose(
        fractional_weights(order, order + 4), expected, atol=1e-14
    )


def test_weights_of_first_order_are_backward_differentiation_formulas():
    np.testing.assert_allclose(fractional_weights(1, 4, acc=2), [1.5, -2, 0.5, 0])
    np.testing.assert_allclose(
        fractional_weights(1, 5, acc=3), [11 / 6, -3, 1.5, -1 / 3, 0], atol=1e-14
    )


def test_weights_power_rule():
    # (generating function)^a * (generating function)^b = ^(a + b)
    a, b = fractional_weights(0.3, 20, acc=3), fractional_weights(0.9, 20, acc=3)
    np.testing.assert_allclose(
        np.convolve(a, b)[:20], fractional_weights(1.2, 20, acc=3), atol=1e-13
    )


def test_weights_edge_cases():
    assert fractional_weights(0.5, 0).shape == (0,)
    np.testing.assert_allclose(fractional_weights(0, 4), [1, 0, 0, 0])


def test_weights_errors():
    with pytest.raises(ValueError, match="non-negative integer"):
        fractional_weights(0.5, -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        fractional_weights(0.5, 2.0)
    with pytest.raises(ValueError, match="between 1 and 6"):
        fractional_weights(0.5, 3, acc=7)
    with pytest.raises(TypeError, match="integer"):
        fractional_weights(0.5, 3, acc=2.0)
    with pytest.raises(TypeError, match="real number"):
        fractional_weights("0.5", 3)
    with pytest.raises(ValueError, match="finite"):
        fractional_weights(np.nan, 3)


# --- accuracy --------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.3, 0.5, 1.5, -0.5])
@pytest.mark.parametrize("kind", ["riemann-liouville", "caputo"])
@pytest.mark.parametrize("acc", [1, 2, 3, 4])
def test_order_of_accuracy(alpha, kind, acc):
    errs = errors(alpha, acc, kind)
    rate = np.log2(errs[0] / errs[1])
    assert rate > acc - 0.15


def test_high_orders_reach_small_errors():
    assert errors(0.5, 6, sizes=(81,))[0] < 1e-12


@pytest.mark.parametrize("alpha", [0.5, 1.5, -0.7, 2.0])
@pytest.mark.parametrize("acc", [1, 3])
def test_exact_for_polynomials(alpha, acc):
    x = np.linspace(0, 2, 31)
    d = FractionalDiff(0, alpha, h=x[1], acc=acc)
    for m in range(acc + max(ceil(alpha), 0)):
        exact = np.zeros_like(x)
        exact[1:] = gamma(m + 1) * rgamma(m + 1 - alpha) * x[1:] ** (m - alpha)
        if m == alpha:
            exact[0] = gamma(m + 1)
        np.testing.assert_allclose(d(x**m), exact, atol=1e-9)


def test_half_derivative_of_x():
    x = np.linspace(0, 1, 101)
    d = FractionalDiff(0, 0.5, h=x[1])
    np.testing.assert_allclose(d(x), 2 * np.sqrt(x / np.pi), atol=1e-12)


def test_caputo_derivative_of_exp():
    x = np.linspace(0, 1, 101)
    d = FractionalDiff(0, 0.5, h=x[1], kind="caputo", acc=4)
    exact = np.exp(x) * gammainc(0.5, x)
    assert np.abs(d(np.exp(x)) - exact).max() < 1e-8


def test_caputo_and_riemann_liouville_differ_by_the_initial_value():
    x = np.linspace(0, 1, 51)
    f = 2 + np.sin(x)
    alpha = 0.4
    rl = FractionalDiff(0, alpha, h=x[1], acc=3)(f)
    caputo = FractionalDiff(0, alpha, h=x[1], acc=3, kind="caputo")(f)
    np.testing.assert_allclose(
        (rl - caputo)[1:], 2 * x[1:] ** -alpha / gamma(1 - alpha), rtol=1e-10
    )
    assert caputo[0] == pytest.approx(0, abs=1e-12)


def test_caputo_of_linear_function_for_order_above_one():
    x = np.linspace(0, 1, 41)
    d = FractionalDiff(0, 1.5, h=x[1], kind="caputo")
    np.testing.assert_allclose(d(3 - 2 * x), 0, atol=1e-10)


@pytest.mark.parametrize("acc", [1, 4])
def test_integer_orders_are_ordinary_derivatives(acc):
    x = np.linspace(0, 1, 201)
    f = np.sin(3 * x)
    first = FractionalDiff(0, 1, h=x[1], acc=acc)(f)
    second = FractionalDiff(0, 2, h=x[1], acc=acc)(f)
    tol = 0.1 if acc == 1 else 1e-6
    np.testing.assert_allclose(first, 3 * np.cos(3 * x), atol=tol)
    np.testing.assert_allclose(second, -9 * np.sin(3 * x), atol=10 * tol)


def test_order_zero_is_the_identity():
    f = np.random.default_rng(1).random(20)
    np.testing.assert_allclose(FractionalDiff(0, 0, acc=3)(f), f, atol=1e-12)


def test_negative_order_is_the_integral():
    x = np.linspace(0, 2, 101)
    integral = FractionalDiff(0, -1, h=x[1], acc=4)(np.cos(x))
    np.testing.assert_allclose(integral, np.sin(x), atol=1e-8)


def test_semi_integrals_compose_to_the_integral():
    x = np.linspace(0, 1, 401)
    # the semi-integral of exp has powers x^(k + 1/2)
    half = FractionalDiff(0, -0.5, h=x[1], acc=3, exponents=[0, 0.5, 1, 1.5, 2, 2.5])
    np.testing.assert_allclose(half(half(np.exp(x))), np.exp(x) - 1, atol=1e-7)


def test_fractional_relaxation_with_exponents():
    # D^(1/2) y = -y, y(0) = 1, has the solution E_(1/2)(-sqrt(t))
    t = np.linspace(0, 5, 201)
    exact = erfcx(np.sqrt(t))
    results = {}
    for exponents in (None, [0, 0.5, 1, 1.5, 2, 2.5]):
        d = FractionalDiff(0, 0.5, h=t[1], kind="caputo", acc=3, exponents=exponents)
        bc = BoundaryConditions(t.shape)
        bc[0] = 1
        y = PDE(d + Identity(), np.zeros_like(t), bc).solve()
        results[exponents is None] = np.abs(y - exact).max()
    assert results[False] < 1e-5
    assert results[True] > 1e3 * results[False]


def test_caputo_keeps_the_integer_exponents():
    x = np.linspace(0, 1, 41)
    d = FractionalDiff(0, 0.5, h=x[1], kind="caputo", exponents=[0.5, 1.5])
    np.testing.assert_allclose(d(np.full_like(x, 3.0)), 0, atol=1e-12)


# --- sides -------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1, 1.7])
def test_right_derivative_mirrors_the_left_one(alpha):
    x = np.linspace(0, 1, 51)
    f = np.exp(x) * np.cos(2 * x)
    right = FractionalDiff(0, alpha, h=x[1], side="right", acc=2)(f)
    left = FractionalDiff(0, alpha, h=x[1], acc=2)(f[::-1])
    np.testing.assert_allclose(right, left[::-1])


def test_right_first_derivative_has_negative_sign():
    x = np.linspace(0, 1, 101)
    d = FractionalDiff(0, 1, h=x[1], side="right", acc=4)
    np.testing.assert_allclose(d(np.sin(x)), -np.cos(x), atol=1e-6)


def test_riesz_derivative():
    x = np.linspace(-1, 1, 81)
    f = np.cos(x) * (1 - x**2) ** 3
    alpha = 1.4
    kwargs = dict(h=x[1] - x[0], acc=2)
    left = FractionalDiff(0, alpha, **kwargs)(f)
    right = FractionalDiff(0, alpha, side="right", **kwargs)(f)
    riesz = FractionalDiff(0, alpha, side="both", **kwargs)(f)
    np.testing.assert_allclose(riesz, -(left + right) / (2 * np.cos(np.pi * alpha / 2)))
    np.testing.assert_allclose(riesz, riesz[::-1], atol=1e-10)


def test_riesz_of_order_two_is_the_second_derivative():
    x = np.linspace(-1, 1, 101)
    f = np.sin(np.pi * (x + 1) / 2) ** 3
    d = FractionalDiff(0, 2, h=x[1] - x[0], side="both", shifted=True, acc=2)
    expected = (Diff(0, x[1] - x[0]) ** 2)(f)
    np.testing.assert_allclose(d(f)[1:-1], expected[1:-1], atol=1e-10)


# --- shifted formulas -----------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.2, 1.5, 1.8])
@pytest.mark.parametrize("acc", [1, 2])
def test_shifted_order_of_accuracy(alpha, acc):
    coefs = {4 + i: comb(4, i) * (-1) ** i for i in range(5)}  # x^4 (1 - x)^4
    errs = []
    for n in (161, 321):
        x = np.linspace(0, 1, n)
        f = sum(c * x**m for m, c in coefs.items())
        exact = sum(
            c * gamma(m + 1) * rgamma(m + 1 - alpha) * x ** (m - alpha)
            for m, c in coefs.items()
        )
        d = FractionalDiff(0, alpha, h=x[1], shifted=True, acc=acc)
        errs.append(np.abs(d(f) - exact)[1:-1].max())
    assert np.log2(errs[0] / errs[1]) > acc - 0.2


@pytest.mark.parametrize("alpha", [1.2, 1.5, 1.9])
def test_shifted_riesz_matrix_is_stable(alpha):
    n = 61
    d = FractionalDiff(0, alpha, h=1 / (n - 1), side="both", shifted=True, acc=2)
    inner = d.matrix(n).toarray()[1:-1, 1:-1]
    np.testing.assert_allclose(inner, inner.T, atol=1e-10)
    assert np.linalg.eigvalsh(inner).max() < 0
    plain = FractionalDiff(0, alpha, h=1 / (n - 1), side="both")
    assert np.linalg.eigvals(plain.matrix(n).toarray()[1:-1, 1:-1]).real.max() > 0


def test_fractional_diffusion_of_order_two_is_diffusion():
    x = np.linspace(-1, 1, 81)
    h = x[1] - x[0]
    u0 = np.exp(-50 * x**2)
    t = np.linspace(0, 0.05, 11)
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    fractional = FractionalDiff(0, 2, h=h, side="both", shifted=True, acc=2)
    u = TimeDependentPDE(fractional, u0, bc, t).solve()
    expected = TimeDependentPDE(Diff(0, h) ** 2, u0, bc, t).solve()
    np.testing.assert_allclose(u, expected, atol=1e-10)


def test_fractional_diffusion_has_heavy_tails():
    x = np.linspace(-1, 1, 101)
    h = x[1] - x[0]
    u0 = np.exp(-200 * x**2)
    t = np.linspace(0, 0.01, 11)
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    tails = []
    for alpha in (1.5, 2):
        d = FractionalDiff(0, alpha, h=h, side="both", shifted=True, acc=2)
        u = TimeDependentPDE(d, u0, bc, t).solve()
        assert np.all(np.isfinite(u))
        tails.append(u[np.abs(x) > 0.7].max())
    assert tails[0] > 10 * tails[1]


# --- operators ----------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matrix_agrees_with_application(axis):
    f = np.random.default_rng(2).random((5, 6, 7))
    d = FractionalDiff(axis, 0.6, h=0.1, acc=2, kind="caputo")
    np.testing.assert_allclose(
        d.matrix(f.shape) @ f.reshape(-1), d(f).reshape(-1), atol=1e-10
    )


def test_applies_along_the_axis():
    x = np.linspace(0, 1, 21)
    f = np.outer(np.ones(4), x)
    d = FractionalDiff(1, 0.5, h=x[1])
    np.testing.assert_allclose(d(f), np.outer(np.ones(4), 2 * np.sqrt(x / np.pi)))
    np.testing.assert_allclose(FractionalDiff(0, 0.5, h=x[1])(list(x)), d(f)[0])


def test_matrix_of_integer_shape():
    d = FractionalDiff(0, 0.5, acc=2)
    assert d.matrix(10).shape == (10, 10)


def test_in_expressions():
    x = np.linspace(0, 1, 21)
    d = FractionalDiff(0, 0.5, h=x[1], exponents=[0, 0.5, 1])
    np.testing.assert_allclose((d + 2 * Identity())(x), d(x) + 2 * x)
    # the half derivative of 2 sqrt(x / pi) is 1
    np.testing.assert_allclose((d * d)(x), 1, atol=1e-12)


def test_set_accuracy():
    x = np.linspace(0, 1, 41)
    d = FractionalDiff(0, 0.5, h=x[1])
    low = d(np.exp(x))
    d.set_accuracy(4)
    assert d.acc == 4
    assert np.abs(d(np.exp(x)) - low).max() > 1e-4
    with pytest.raises(ValueError, match="between 1 and 2"):
        FractionalDiff(0, 1.5, shifted=True).set_accuracy(3)


def test_str():
    assert str(FractionalDiff(1, 0.5, h=0.1)) == (
        "FractionalDiff(axis=1, alpha=0.5, h=0.1, side='left', "
        "kind='riemann-liouville', acc=1)"
    )
    assert repr(FractionalDiff(0, 1.5, side="both", shifted=True)).endswith(
        "acc=1, shifted=True)"
    )


def test_tiny_grids():
    d = FractionalDiff(0, 0.5, acc=4)
    np.testing.assert_allclose(d(np.zeros(1)), [0])
    assert np.all(np.isfinite(d(np.ones(3))))


def test_errors():
    with pytest.raises(TypeError, match="`axis`"):
        FractionalDiff(0.5)
    with pytest.raises(ValueError, match="`axis`"):
        FractionalDiff(-1)
    with pytest.raises(TypeError, match="`h`"):
        FractionalDiff(0, 0.5, h="1")
    with pytest.raises(ValueError, match="`h`"):
        FractionalDiff(0, 0.5, h=0)
    with pytest.raises(ValueError, match="`side`"):
        FractionalDiff(0, 0.5, side="center")
    with pytest.raises(ValueError, match="`kind`"):
        FractionalDiff(0, 0.5, kind="gl")
    with pytest.raises(ValueError, match="kind='riemann-liouville'"):
        FractionalDiff(0, 1.5, kind="caputo", shifted=True)
    with pytest.raises(ValueError, match="kind='riemann-liouville'"):
        FractionalDiff(0, 1.5, kind="caputo", side="both")
    with pytest.raises(ValueError, match="not an odd integer"):
        FractionalDiff(0, 1, side="both")
    with pytest.raises(ValueError, match="not an odd integer"):
        FractionalDiff(0, -0.5, side="both")
    with pytest.raises(ValueError, match="between 1 and 2"):
        FractionalDiff(0, 1.5, shifted=True, acc=3)
    with pytest.raises(ValueError, match="between 1 and 6"):
        FractionalDiff(0, 0.5, acc=0)
    with pytest.raises(ValueError, match="no starting weights"):
        FractionalDiff(0, 1.5, shifted=True, exponents=[0, 1])
    with pytest.raises(TypeError, match="sequence of numbers"):
        FractionalDiff(0, 0.5, exponents=1)
    with pytest.raises(ValueError, match="non-negative"):
        FractionalDiff(0, 0.5, exponents=[0, -0.5])
    with pytest.raises(ValueError, match="cannot be computed accurately"):
        FractionalDiff(0, 0.3, exponents=np.arange(0, 3, 0.1))(np.ones(50))
    with pytest.raises(ValueError, match="distinct"):
        FractionalDiff(0, 0.5, exponents=[0, 1, 1.0])
    with pytest.raises(ValueError, match="axis 1"):
        FractionalDiff(1, 0.5)(np.ones(4))
    with pytest.raises(ValueError, match="axis 2"):
        FractionalDiff(2, 0.5).matrix((3, 3))
    with pytest.raises(TypeError, match="grid spacing"):
        FractionalDiff(0, 0.5).set_grid({0: 0.1})


def test_without_starting_weights_is_the_plain_grunwald_formula():
    f = np.random.default_rng(3).random(12)
    d = FractionalDiff(0, 0.7, h=0.5, exponents=[])
    w = fractional_weights(0.7, 12)
    expected = [w[: n + 1] @ f[n::-1] for n in range(12)]
    np.testing.assert_allclose(d(f), np.array(expected) / 0.5**0.7)


def test_applies_to_expressions():
    x = np.linspace(0, 1, 21)
    d = FractionalDiff(0, 0.5, h=x[1])
    np.testing.assert_allclose(d(Identity(), x), d(x))


def test_docstring_examples():
    import doctest

    import findiff.fractional

    result = doctest.testmod(
        findiff.fractional, optionflags=doctest.NORMALIZE_WHITESPACE
    )
    assert result.attempted > 0
    assert result.failed == 0
