import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

import findiff
from findiff import FinDiff

pytestmark = pytest.mark.filterwarnings(
    "ignore:FinDiff is deprecated:DeprecationWarning"
)


def test_findiff_should_raise_exception_when_applied_to_unevaluated_function():
    def f(x, y):
        return 5 * x**2 - 5 * x + 10 * y**2 - 10 * y  # pragma: no cover

    d_dx = FinDiff(1, 0.01)
    with pytest.raises(ValueError):
        d_dx(f)


def test_matrix_representation_doesnt_work_for_order_greater_2_issue_24():
    x = np.zeros(10)
    d3_dx3 = FinDiff((0, 1, 3))
    mat = d3_dx3.matrix(x.shape)

    assert pytest.approx(mat[0, 0]) == -2.5
    assert pytest.approx(mat[1, 1]) == -2.5
    assert pytest.approx(mat[2, 0]) == -0.5


def test_high_accuracy_results_in_type_error():
    # in issue 25 the following line resulted in a TypeError
    findiff.coefficients(deriv=1, acc=16)


def test_matrix_repr_with_different_accs():
    # issue 28
    shape = (11,)
    d1 = findiff.FinDiff(0, 1, 2).matrix(shape)
    d2 = findiff.FinDiff(0, 1, 2, acc=4).matrix(shape)

    assert np.max(np.abs((d1 - d2).toarray())) > 1

    x = np.linspace(0, 10, 11)
    f = x**2
    df = d2.dot(f)
    np.testing.assert_almost_equal(2 * np.ones_like(f), df)


def test_accuracy_should_be_passed_down_to_stencil():
    # issue 31

    shape = 11, 11
    dx = 1.0
    d1x = FinDiff(0, dx, 1, acc=4)
    stencil1 = d1x.stencil(shape)

    expected = {
        ("L", "L"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("L", "C"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("L", "H"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("C", "L"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("C", "C"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("C", "H"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("H", "L"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
        ("H", "C"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
        ("H", "H"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
    }

    for char_pt in stencil1.data:
        stl = stencil1.data[char_pt]
        assert_dict_almost_equal(expected[char_pt], stl)

    d1x = FinDiff(0, dx, 1, acc=4)
    stencil1 = d1x.stencil(shape)
    for char_pt in stencil1.data:
        stl = stencil1.data[char_pt]
        assert_dict_almost_equal(expected[char_pt], stl)


def test_order_as_numpy_integer():

    order = np.ones(3, dtype=np.int32)[0]
    d_dx = FinDiff(0, 0.1, order)  # raised an AssertionError with the bug

    np.testing.assert_allclose(d_dx(np.linspace(0, 1, 11)), np.ones(11))


def assert_dict_almost_equal(first, second):
    for k in set(first) & set(second):
        assert first[k] == pytest.approx(second[k], rel=1.0e-8)
    # NOTE: missing item(s) should be zero
    for k in set(first) - set(second):
        assert first[k] == pytest.approx(0, abs=1.0e-8)
    for k in set(second) - set(first):
        assert 0 == pytest.approx(second[k], abs=1.0e-8)


class TestIssue90:
    def test_reproduce_issue90(self):

        x = np.array([0.0, 1.0, 1.5, 3.5, 4.0, 6.0])
        f1 = np.array([1, 2, 4, 7, 11, 16])
        f2 = np.sin(x)

        d_dx = FinDiff(0, x, acc=2)
        df_dx1 = d_dx(f1)
        df_dx2 = d_dx(f2)

        grad1 = np.gradient(f1, x, edge_order=2)
        grad2 = np.gradient(f2, x, edge_order=2)

        assert_array_almost_equal(df_dx2, grad2)
        assert_array_almost_equal(df_dx1, grad1)


# --- found by probing edge cases ------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("step", [1, 1000, 3000])
def test_integer_coordinates_do_not_overflow(acc, step):
    x = np.arange(40) * step
    assert x.dtype.kind == "i"
    f = np.sin(3 * x / x[-1])
    for order in (1, 2):
        expected = (findiff.Diff(0, x.astype(float), acc=acc) ** order)(f)
        actual = (findiff.Diff(0, x, acc=acc) ** order)(f)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
        matrix = (findiff.Diff(0, x, acc=acc) ** order).matrix(x.shape)
        np.testing.assert_allclose(matrix @ f, expected, rtol=1e-9, atol=1e-30)


def test_integer_coordinates_in_coefficients_non_uni():
    from findiff.coefs import coefficients_non_uni

    x = np.arange(40) * 3000
    for idx in (0, 20, 39):
        with_int = coefficients_non_uni(2, 4, x, idx)
        with_float = coefficients_non_uni(2, 4, x.astype(float), idx)
        np.testing.assert_allclose(
            with_int["coefficients"], with_float["coefficients"], rtol=1e-12
        )


def test_lists_are_not_repeated_by_a_number_to_the_right():
    x = np.linspace(0, 1, 11)
    d_dx = findiff.Diff(0, x[1] - x[0])
    f = list(x**2)
    np.testing.assert_allclose((d_dx * 2)(f), 4 * x, atol=1e-12)
    np.testing.assert_allclose((d_dx + 2)(f), 2 * x + 2 * x**2, atol=1e-12)
    np.testing.assert_allclose((findiff.Identity() * 3)(tuple(f)), 3 * x**2)


def test_shape_given_as_a_number():
    d2_dx2 = findiff.Diff(0, 0.1) ** 2
    values, vectors = d2_dx2.eigs(30, k=2, sigma=-1.0)
    assert vectors.shape == (30, 2)
    periodic = findiff.Diff(0, 0.1, periodic=True) ** 2
    values, vectors = periodic.eigsh(30, k=2, sigma=-1.0)
    assert vectors.shape == (30, 2)
    assert d2_dx2.stencil(8).data == d2_dx2.stencil((8,)).data
    assert d2_dx2.stencil(8).apply_all(np.arange(8.0) ** 2) == pytest.approx(200)


def test_complex_multiple_of_the_identity_has_a_complex_matrix():
    from findiff.operators import ScalarOperator

    matrix = ScalarOperator(2j).matrix((2, 3))
    np.testing.assert_array_equal(matrix.toarray(), 2j * np.eye(6))
    assert ScalarOperator(2).matrix(3).dtype == float


@pytest.mark.parametrize("optimized, npts", [(7, 5), (9, 6), (9, 7), (11, 8)])
def test_optimized_stencil_on_a_grid_that_is_too_small(optimized, npts):
    d_dx = findiff.Diff(0, 0.1, optimized=optimized)
    with pytest.raises(findiff.GridSizeError, match="needs at least"):
        d_dx(np.arange(npts, dtype=float))
    with pytest.raises(findiff.GridSizeError, match="needs at least"):
        d_dx.matrix((npts,))
    # the smallest grid that fits has no interior points
    smallest = 2 * (optimized // 2)
    f = np.arange(smallest, dtype=float) ** 2 * 0.01
    np.testing.assert_allclose(d_dx(f), 0.2 * np.arange(smallest), atol=1e-12)
    np.testing.assert_allclose(d_dx.matrix((smallest,)) @ f, d_dx(f), atol=1e-12)


@pytest.mark.parametrize(
    "offsets, partials",
    [
        ([-1, 0, 1], {(3,): 1}),
        ([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], {(1, 1): 1}),
        # on the diagonals, the second derivatives along x and y are the same
        ([(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)], {(2, 0): 1}),
        ([(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)], {(2, 0): 1, (0, 2): 2}),
    ],
)
def test_stencil_that_cannot_represent_the_derivative(offsets, partials):
    with pytest.raises(ValueError, match="cannot represent"):
        findiff.Stencil(offsets, partials)


def test_stencil_with_equations_that_depend_on_each_other():
    # ... but their sum is fine
    diagonals = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    stencil = findiff.Stencil(diagonals, {(2, 0): 1, (0, 2): 1})
    assert stencil.values == pytest.approx(
        {(0, 0): -2, (1, 1): 0.5, (-1, -1): 0.5, (1, -1): 0.5, (-1, 1): 0.5}
    )
    stencil = findiff.Stencil([-1, 0, 1], {(2,): 1, (3,): 0})
    assert stencil.values == pytest.approx({(-1,): 1, (0,): -2, (1,): 1})


def test_stencil_needs_one_derivative_order_per_axis():
    cross = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    with pytest.raises(ValueError, match="one order per axis"):
        findiff.Stencil(cross, {(2,): 1})


@pytest.mark.parametrize("spacing", [1e-6, 1e-3, 1.0, 2e3, 1e5])
def test_accuracy_of_a_stencil_does_not_depend_on_the_spacing(spacing):
    assert findiff.Stencil([-1, 0, 1], {(2,): 1}, spacings=spacing).accuracy == 2
    assert findiff.Stencil(range(-2, 3), {(1,): 1}, spacings=spacing).accuracy == 4
    cross = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    laplace = findiff.Stencil(cross, {(2, 0): 1, (0, 2): 1}, spacings=[spacing, 1.0])
    assert laplace.accuracy == 2


def test_stencil_offsets_must_be_integers():
    with pytest.raises(ValueError, match="must be integers"):
        findiff.Stencil([-0.5, 0.5], {(1,): 1})
    with pytest.raises(ValueError, match="one entry per axis"):
        findiff.Stencil([(0, 0), (1,), (0, 1)], {(1, 0): 1})
    # integers written as floating point numbers are fine
    assert findiff.Stencil([-1.0, 0.0, 1.0], {(2,): 1}).values == pytest.approx(
        {(-1,): 1, (0,): -2, (1,): 1}
    )


def test_wide_stencil_with_large_powers_of_the_offsets():
    # 12**24 is not a 64 bit integer. The equations of so wide a stencil are
    # ill-conditioned, which limits the accuracy of its weights.
    stencil = findiff.Stencil(list(range(-12, 13)), {(2,): 1}, spacings=0.5)
    x = np.arange(-12, 13) * 0.5
    assert stencil(x**2, at=12) == pytest.approx(2, rel=1e-3)
    assert stencil(np.exp(x / 3), at=12) == pytest.approx(1 / 9, rel=1e-3)
