import math

import numpy as np
import pytest

from findiff import Diff
from findiff.analysis import leading_error_term, resolving_efficiency
from findiff.coefs import coefficients, optimized_coefficients

TAM_WEBB = [0.79926643, -0.18941314, 0.02651995]


def test_tam_webb_coefficients():
    result = optimized_coefficients(1, range(-3, 4), acc=4)
    coefs = result["coefficients"]
    np.testing.assert_allclose(coefs[4:], TAM_WEBB, atol=5e-9)
    # antisymmetric, without rounding errors
    np.testing.assert_array_equal(coefs[:3], -coefs[4:][::-1])
    assert coefs[3] == 0
    np.testing.assert_array_equal(result["offsets"], np.arange(-3, 4))
    assert result["accuracy"] == 4


@pytest.mark.parametrize(
    "deriv, offsets, acc",
    [
        (1, range(-4, 5), 4),
        (1, range(-4, 5), 6),
        (2, range(-3, 4), 4),
        (1, range(0, 7), 4),  # one-sided
        (1, [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], 2),  # staggered
        (3, range(-4, 5), 2),
    ],
)
def test_keeps_the_accuracy_order(deriv, offsets, acc):
    result = optimized_coefficients(deriv, offsets, acc)
    assert result["accuracy"] >= acc
    off = result["offsets"]
    for m in range(deriv + acc):
        moment = np.sum(result["coefficients"] * off**m) / math.factorial(m)
        assert moment == pytest.approx(1.0 if m == deriv else 0.0, abs=1e-9)


def test_no_free_weights_gives_the_standard_stencil():
    result = optimized_coefficients(1, [-2, -1, 0, 1, 2], acc=4)
    standard = coefficients(1, acc=4)["center"]["coefficients"]
    np.testing.assert_allclose(result["coefficients"], np.array(standard, float))


def test_smaller_wavenumber_range_is_closer_to_the_standard_stencil():
    standard = np.array(coefficients(1, acc=6)["center"]["coefficients"], float)
    wide = optimized_coefficients(1, range(-3, 4), 4, max_wavenumber=np.pi / 2)
    narrow = optimized_coefficients(1, range(-3, 4), 4, max_wavenumber=0.01)
    assert np.abs(narrow["coefficients"] - standard).max() < 1e-4
    assert np.abs(wide["coefficients"] - standard).max() > 1e-2


def test_resolves_more_waves_than_standard_stencil_of_same_width():
    optimized = Diff(0, 0.1, acc=4, optimized=7)
    standard = Diff(0, 0.1, acc=6)
    assert resolving_efficiency(optimized, tol=0.01) == pytest.approx(0.485, abs=1e-3)
    assert resolving_efficiency(standard, tol=0.01) == pytest.approx(0.350, abs=1e-3)
    assert resolving_efficiency(Diff(0, 0.1, acc=4, optimized=9), 0.01) > 0.53


def test_resolving_efficiency_agrees_with_compact_scheme():
    d = Diff(0, 0.1, compact=3, acc=6)
    assert resolving_efficiency(d) == d.scheme.resolving_efficiency()


def test_interior_stencil_of_diff():
    h = 0.1
    stencils = Diff(0, h, acc=4, optimized=7).stencil((30,))
    center = stencils.data[("C",)]
    assert sorted(center) == [(-3,), (-2,), (-1,), (1,), (2,), (3,)]
    np.testing.assert_allclose(
        [center[(j,)] for j in (1, 2, 3)], np.array(TAM_WEBB) / h, atol=1e-7
    )


def test_measured_order_on_periodic_grid():
    errors = []
    for n in (32, 64, 128):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        d = Diff(0, x[1] - x[0], periodic=True, acc=4, optimized=7)
        errors.append(np.abs(d(np.sin(x)) - np.cos(x)).max())
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 3.9)


def test_exact_for_polynomials_up_to_the_accuracy_order():
    x = np.linspace(0, 1, 30)
    h = x[1] - x[0]
    d = Diff(0, h, acc=4, optimized=7)
    np.testing.assert_allclose(d(x**4), 4 * x**3, atol=1e-10)
    d2 = Diff(0, h, acc=4, optimized=7) ** 2
    assert d2.optimized == 7
    np.testing.assert_allclose(d2(x**5), 20 * x**3, atol=1e-8)
    np.testing.assert_allclose(d.matrix(x.shape) @ x**4, 4 * x**3, atol=1e-10)


def test_short_waves_are_more_accurate():
    n = 64
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    f = np.sin(18 * x)  # 3.6 points per wavelength
    exact = 18 * np.cos(18 * x)
    standard = np.abs(Diff(0, h, periodic=True, acc=6)(f) - exact).max()
    optimized = np.abs(Diff(0, h, periodic=True, acc=4, optimized=7)(f) - exact).max()
    assert optimized < 0.5 * standard


def test_leading_error_term_of_optimized_stencil():
    term = leading_error_term(Diff(0, 0.1, acc=4, optimized=7))
    assert (term.power, term.deriv) == (4, 5)
    # the free weight is not used for the order: the error constant differs
    # from the one of the standard stencil, -1/30
    assert abs(term.coefficient + 1 / 30) > 1e-3


def test_input_validation():
    with pytest.raises(ValueError, match="at least"):
        optimized_coefficients(1, [-1, 0, 1], acc=4)
    with pytest.raises(ValueError, match="distinct"):
        optimized_coefficients(1, [-1, 0, 0, 1], acc=2)
    with pytest.raises(ValueError, match="max_wavenumber"):
        optimized_coefficients(1, range(-3, 4), 4, max_wavenumber=4.0)
    with pytest.raises(ValueError, match="acc"):
        optimized_coefficients(1, range(-3, 4), 0)
    with pytest.raises(ValueError, match="positive integer"):
        optimized_coefficients(0, range(-3, 4), 2)
    for bad in (4, 1, 2.0, True, "7"):
        with pytest.raises(ValueError, match="odd integer"):
            Diff(0, 0.1, optimized=bad)
    with pytest.raises(ValueError, match="more than the 5 points"):
        Diff(0, 0.1, acc=4, optimized=5)(np.ones(20))
    with pytest.raises(ValueError, match="uniform"):
        Diff(0, np.linspace(0, 1, 20) ** 2, optimized=7)(np.ones(20))
    for kwargs in (
        {"compact": 3},
        {"to": "midpoints"},
        {"upwind": 1.0},
        {"boundary": "centered"},
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            Diff(0, 0.1, optimized=7, **kwargs)


def test_optimized_and_standard_derivatives_are_not_merged():
    d_opt = Diff(0, 0.1, acc=4, optimized=7)
    d_std = Diff(0, 0.1, acc=4)
    assert (d_opt * d_opt).order == 2
    product = d_opt * d_std
    assert not hasattr(product, "optimized")
