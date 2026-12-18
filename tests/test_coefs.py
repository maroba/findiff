import numpy as np
import pytest
from sympy import Rational

from findiff import coefficients
from findiff.coefs import calc_coefs, coefficients_non_uni, vandermonde_matrix


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_order2_acc2(analytic_inv):

    c = coefficients(deriv=2, acc=2, analytic_inv=analytic_inv)

    coefs = c["center"]["coefficients"]
    np.testing.assert_array_almost_equal(np.array([1.0, -2.0, 1.0]), coefs)
    offs = c["center"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-1, 0, 1]), offs)

    coefs = c["forward"]["coefficients"]
    np.testing.assert_array_almost_equal(np.array([2, -5, 4, -1]), coefs)
    offs = c["forward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([0, 1, 2, 3]), offs)

    coefs = c["backward"]["coefficients"]
    np.testing.assert_array_almost_equal(np.array(([2, -5, 4, -1])[::-1]), coefs)
    offs = c["backward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-3, -2, -1, 0]), offs)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_order1_acc2(analytic_inv):

    c = coefficients(deriv=1, acc=2, analytic_inv=analytic_inv)

    coefs = c["center"]["coefficients"]
    np.testing.assert_array_almost_equal(np.array([-0.5, 0, 0.5]), coefs)
    offs = c["center"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-1, 0, 1]), offs)

    coefs = c["forward"]["coefficients"]
    np.testing.assert_array_almost_equal(np.array([-1.5, 2, -0.5]), coefs)
    offs = c["forward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([0, 1, 2]), offs)

    coefs = c["backward"]["coefficients"]
    np.testing.assert_array_almost_equal(-np.array([-1.5, 2, -0.5])[::-1], coefs)
    offs = c["backward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-2, -1, 0]), offs)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_order1_acc4(analytic_inv):
    c = coefficients(deriv=1, acc=4, analytic_inv=analytic_inv)
    coefs = c["center"]["coefficients"]
    np.testing.assert_array_almost_equal(
        np.array([1 / 12, -2 / 3, 0, 2 / 3, -1 / 12]), coefs
    )
    offs = c["center"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-2, -1, 0, 1, 2]), offs)

    coefs = c["forward"]["coefficients"]
    np.testing.assert_array_almost_equal(
        np.array([-25 / 12, 4, -3, 4 / 3, -1 / 4]), coefs
    )
    offs = c["forward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([0, 1, 2, 3, 4]), offs)

    coefs = c["backward"]["coefficients"]
    np.testing.assert_array_almost_equal(
        -np.array([-25 / 12, 4, -3, 4 / 3, -1 / 4])[::-1], coefs
    )
    offs = c["backward"]["offsets"]
    np.testing.assert_array_almost_equal(-np.array([0, 1, 2, 3, 4])[::-1], offs)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_order2_acc4(analytic_inv):

    c = coefficients(deriv=2, acc=4, analytic_inv=analytic_inv)
    coefs = c["center"]["coefficients"]
    np.testing.assert_array_almost_equal(
        np.array([-1 / 12, 4 / 3, -2.5, 4 / 3, -1 / 12]), coefs
    )
    offs = c["center"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([-2, -1, 0, 1, 2]), offs)

    coefs = c["forward"]["coefficients"]
    np.testing.assert_array_almost_equal(
        np.array([15 / 4, -77 / 6, 107 / 6, -13, 61 / 12, -5 / 6]), coefs
    )
    offs = c["forward"]["offsets"]
    np.testing.assert_array_almost_equal(np.array([0, 1, 2, 3, 4, 5]), offs)

    coefs = c["backward"]["coefficients"]
    np.testing.assert_array_almost_equal(
        np.array([15 / 4, -77 / 6, 107 / 6, -13, 61 / 12, -5 / 6])[::-1],
        coefs,
    )
    offs = c["backward"]["offsets"]
    np.testing.assert_array_almost_equal(-np.array([0, 1, 2, 3, 4, 5])[::-1], offs)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_central_deriv2_acc2(analytic_inv):
    coefs = calc_coefs(2, [-1, 0, 1], analytic_inv=analytic_inv)
    assert 2 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_central_deriv1_acc2(analytic_inv):
    coefs = calc_coefs(1, [-1, 0, 1], analytic_inv=analytic_inv)
    assert 2 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_left1_right0_deriv1_acc1(analytic_inv):
    coefs = calc_coefs(1, [-1, 0], analytic_inv=analytic_inv)
    assert 1 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_left0_right3_deriv1_acc3(analytic_inv):
    coefs = calc_coefs(2, [0, 1, 2, 3], analytic_inv=analytic_inv)
    assert 2 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_from_offsets_symbolic1(analytic_inv):
    coefs = calc_coefs(2, [0, 1, 2, 3], symbolic=True, analytic_inv=analytic_inv)
    assert 2 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_accuracy_from_offsets_symbolic2(analytic_inv):
    coefs = calc_coefs(2, [-4, -2, 0, 2, 4], symbolic=True, analytic_inv=analytic_inv)
    assert 4 == coefs["accuracy"]


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_coefs_from_offsets(analytic_inv):
    coefs = calc_coefs(1, [-2, 0, 1], analytic_inv=analytic_inv)
    np.testing.assert_array_almost_equal(
        coefs["coefficients"], [-1.0 / 6, -0.5, 2.0 / 3]
    )


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_coefs_from_offsets_no_central_point(analytic_inv):
    coefs = calc_coefs(1, [-2, 1, 2], analytic_inv=analytic_inv)
    np.testing.assert_array_almost_equal(coefs["coefficients"], [-1.0 / 4, 0, 1.0 / 4])


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_coefs_from_offsets_not_enough_points(analytic_inv):
    with pytest.raises(ValueError):
        coefficients(2, offsets=[-2, 2], analytic_inv=False)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_calc_coefs_symbolic(analytic_inv):
    coefs = calc_coefs(1, [-2, 0, 1], symbolic=True, analytic_inv=analytic_inv)
    expected = [Rational(-1, 6), Rational(-1, 2), Rational(2, 3)]
    np.testing.assert_array_almost_equal(coefs["coefficients"], expected)


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_non_uniform(analytic_inv):

    x = np.linspace(0, 10, 100)
    dx = x[1] - x[0]

    c_non_uni = coefficients_non_uni(deriv=2, acc=2, coords=x, idx=5)
    coefs_non_uni = c_non_uni["coefficients"]

    # On a uniform grid the non-uniform scheme must reproduce the equidistant
    # coefficients for the stencil it actually uses.
    coefs_uni = (
        calc_coefs(2, list(c_non_uni["offsets"]), analytic_inv=analytic_inv)[
            "coefficients"
        ]
        / dx**2
    )

    np.testing.assert_array_almost_equal(coefs_non_uni, coefs_uni)


def test_invalid_acc_raises_exception():
    with pytest.raises(ValueError):
        coefficients(deriv=1, acc=3)
    with pytest.raises(ValueError):
        coefficients(deriv=1, acc=0)
    with pytest.raises(ValueError):
        coefficients_non_uni(1, 3, None, None)
    with pytest.raises(ValueError):
        coefficients_non_uni(1, 0, None, None)


def test_invalid_deriv_raises_exception():
    with pytest.raises(ValueError):
        coefficients(-1, 2)
    with pytest.raises(ValueError):
        coefficients_non_uni(-1, 2, None, None)


def test_vandermonde_matrix():
    actual = vandermonde_matrix([1, 2, 3])
    expected = [[1, 1, 1], [1, 2, 3], [1, 4, 9]]
    assert actual == expected


@pytest.mark.parametrize("deriv, acc", [(1, 10), (2, 12), (3, 10), (4, 10)])
def test_numeric_coefficients_of_wide_stencils_are_exact(deriv, acc):
    # The Vandermonde system for wide one-sided stencils is too ill-conditioned
    # to be solved in floating point arithmetic.
    numeric = coefficients(deriv, acc)
    exact = coefficients(deriv, acc, symbolic=True)

    for side in ("center", "forward", "backward"):
        expected = [float(c) for c in exact[side]["coefficients"]]
        np.testing.assert_allclose(
            numeric[side]["coefficients"], expected, rtol=1e-14, atol=0
        )


def test_calc_coefs_with_alphas_is_exact():
    offsets = list(range(14))
    alphas = {0: 1, 1: Rational(1, 2), 2: Rational(1, 16)}

    numeric = calc_coefs(4, offsets, alphas={k: float(a) for k, a in alphas.items()})
    exact = calc_coefs(4, offsets, symbolic=True, alphas=alphas)

    expected = [float(c) for c in exact["coefficients"]]
    np.testing.assert_allclose(numeric["coefficients"], expected, rtol=1e-14, atol=0)


def test_calc_coefs_with_duplicate_offsets_raises():
    with pytest.raises(np.linalg.LinAlgError):
        calc_coefs(1, [0, 1, 1])


@pytest.mark.parametrize("analytic_inv", [True, False])
@pytest.mark.parametrize("deriv, acc", [(1, 2), (1, 6), (2, 4), (3, 4), (4, 6)])
def test_symbolic_coefficients_report_the_requested_accuracy(deriv, acc, analytic_inv):
    # the one-sided schemes used to report a lower order, because the check
    # of the truncation error left exact arithmetic
    schemes = coefficients(deriv, acc=acc, symbolic=True, analytic_inv=analytic_inv)

    for name in ("center", "forward", "backward"):
        assert schemes[name]["accuracy"] == acc, name


@pytest.mark.parametrize("analytic_inv", [True, False])
@pytest.mark.parametrize("symbolic", [True, False])
def test_accuracy_of_irregular_offsets(symbolic, analytic_inv):
    scheme = coefficients(
        deriv=2,
        offsets=[-2, 1, 0, 2, 3, 4, 7],
        symbolic=symbolic,
        analytic_inv=analytic_inv,
    )

    assert scheme["accuracy"] == 5


# --- interpolation weights (deriv=0) ---


@pytest.mark.parametrize("analytic_inv", [True, False])
def test_interpolation_weights_at_the_midpoint(analytic_inv):
    scheme = coefficients(0, offsets=[-1.5, -0.5, 0.5, 1.5], analytic_inv=analytic_inv)
    np.testing.assert_allclose(
        scheme["coefficients"], [-1 / 16, 9 / 16, 9 / 16, -1 / 16], rtol=1e-14
    )
    assert scheme["accuracy"] == 4

    scheme = coefficients(
        0, offsets=[-1.5, -0.5, 0.5, 1.5], symbolic=True, analytic_inv=analytic_inv
    )
    assert scheme["coefficients"] == [
        Rational(-1, 16),
        Rational(9, 16),
        Rational(9, 16),
        Rational(-1, 16),
    ]
    assert scheme["offsets"] == [
        Rational(-3, 2),
        Rational(-1, 2),
        Rational(1, 2),
        Rational(3, 2),
    ]
    assert scheme["accuracy"] == 4


@pytest.mark.parametrize(
    "offsets, accuracy",
    [
        ([0.5], 1),
        ([-0.5, 0.5], 2),
        ([0.25, 1.25, 2.25], 3),
        ([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], 6),
    ],
)
def test_measured_order_of_interpolation(offsets, accuracy):
    scheme = coefficients(0, offsets=offsets)
    assert scheme["accuracy"] == accuracy
    errors = []
    for h in (0.1, 0.05):
        x = 0.3
        value = sum(
            c * np.exp(np.sin(x + o * h))
            for c, o in zip(scheme["coefficients"], scheme["offsets"])
        )
        errors.append(abs(value - np.exp(np.sin(x))))
    order = np.log2(errors[0] / errors[1])
    assert abs(order - accuracy) < 0.3


def test_interpolation_is_exact_for_polynomials():
    offsets = [-1.5, -0.5, 0.5, 1.5, 2.5]
    scheme = coefficients(0, offsets=offsets, symbolic=True)
    assert scheme["accuracy"] == 5
    for degree in range(5):
        assert sum(
            c * o**degree for c, o in zip(scheme["coefficients"], scheme["offsets"])
        ) == (1 if degree == 0 else 0)


def test_symbolic_coefficients_of_float_offsets_are_exact():
    scheme = coefficients(1, offsets=np.array([-1.5, -0.5, 0.5, 1.5]), symbolic=True)
    assert scheme["coefficients"] == [
        Rational(1, 24),
        Rational(-9, 8),
        Rational(9, 8),
        Rational(-1, 24),
    ]
    scheme = coefficients(1, offsets=[-0.1, 0.1], symbolic=True)
    assert scheme["coefficients"] == [-5, 5]


def test_offsets_as_an_array():
    scheme = coefficients(1, offsets=np.array([-1, 0, 1]))
    np.testing.assert_allclose(scheme["coefficients"], [-0.5, 0, 0.5])


def test_interpolation_weights_need_offsets_off_the_point():
    with pytest.raises(ValueError, match="need the offsets"):
        coefficients(0, acc=2)
    with pytest.raises(ValueError, match="need the offsets"):
        coefficients(0)
    with pytest.raises(ValueError, match="contain 0"):
        coefficients(0, offsets=[-1, 0, 1])
    with pytest.raises(ValueError, match="non-negative integer"):
        coefficients(-1, offsets=[1, 2])
    with pytest.raises(ValueError, match="positive integer"):
        coefficients_non_uni(0, 2, None, None)
