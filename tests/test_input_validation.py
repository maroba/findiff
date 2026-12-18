"""Invalid or borderline input must give a clear error, never a wrong result."""

import math

import numpy as np
import pytest

from findiff import Diff, FinDiff, GridSizeError, coefficients


def minimal_points(order, acc):
    stencils = coefficients(order, acc)
    return len(stencils["center"]["offsets"]) // 2 + max(stencils["forward"]["offsets"])


class TestSmallGrids:
    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_smallest_possible_uniform_grid(self, order, acc):
        n = minimal_points(order, acc)
        x = np.linspace(0, 1, n)
        d = Diff(0, x[1] - x[0], acc=acc) ** order

        result = d(x**order)

        np.testing.assert_allclose(result, math.factorial(order), rtol=1e-6)
        np.testing.assert_allclose(d.matrix((n,)) @ x**order, result, rtol=1e-9)

    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_too_small_uniform_grid_raises(self, order, acc):
        n = minimal_points(order, acc) - 1
        d = Diff(0, 0.1, acc=acc) ** order

        with pytest.raises(GridSizeError, match="needs at least %d" % (n + 1)):
            d(np.zeros(n))
        with pytest.raises(GridSizeError, match="needs at least %d" % (n + 1)):
            d.matrix((n,))

    def test_too_small_axis_in_2d_does_not_leak_into_other_rows(self):
        # The matrix entries of a stencil that does not fit must not end up
        # in the rows of neighbouring grid lines.
        d = Diff(1, 0.1, acc=4)
        with pytest.raises(GridSizeError):
            d.matrix((6, 4))
        with pytest.raises(GridSizeError):
            d(np.zeros((6, 4)))

    def test_grid_size_error_is_value_and_index_error(self):
        assert issubclass(GridSizeError, ValueError)
        assert issubclass(GridSizeError, IndexError)

    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_smallest_possible_nonuniform_grid(self, order, acc):
        n = order + acc
        x = np.linspace(0, 1, n) ** 1.2
        d = Diff(0, x, acc=acc) ** order

        result = d(x**order)

        np.testing.assert_allclose(result, math.factorial(order), rtol=1e-6)
        np.testing.assert_allclose(d.matrix((n,)) @ x**order, result, rtol=1e-9)

    @pytest.mark.parametrize("order, acc", [(1, 2), (2, 4), (3, 2)])
    def test_too_small_nonuniform_grid_raises(self, order, acc):
        n = order + acc - 1
        x = np.linspace(0, 1, n) ** 1.2
        d = Diff(0, x, acc=acc) ** order

        with pytest.raises(GridSizeError, match="needs at least %d" % (n + 1)):
            d(np.zeros(n))

    @pytest.mark.parametrize("n", [3, 4, 5, 8])
    @pytest.mark.parametrize("order", [1, 2])
    def test_periodic_matrix_agrees_with_call_on_tiny_grids(self, n, order):
        # The stencil of acc=6 is wider than these grids and wraps around.
        d = Diff(0, 0.1, periodic=True, acc=6) ** order
        f = np.random.default_rng(n).random(n)

        np.testing.assert_allclose(d.matrix((n,)) @ f, d(f), rtol=1e-12, atol=1e-10)

    def test_periodic_matrix_agrees_with_call_on_tiny_2d_grid(self):
        d = Diff(1, 0.1, periodic=True, acc=6) ** 2
        f = np.random.default_rng(0).random((5, 4))

        np.testing.assert_allclose(
            d.matrix(f.shape) @ f.reshape(-1), d(f).reshape(-1), rtol=1e-12, atol=1e-10
        )


class TestArraysThatDoNotFitTheOperator:
    def test_axis_beyond_array_dimensions(self):
        d = Diff(2, 0.1)
        with pytest.raises(ValueError, match="axis 2 of an array with 2 dimensions"):
            d(np.zeros((5, 5)))
        with pytest.raises(ValueError, match="axis 2 of an array with 2 dimensions"):
            d.matrix((5, 5))

    def test_axis_beyond_array_dimensions_for_compact_schemes(self):
        d = Diff(1, 0.1, compact=3, acc=4)
        with pytest.raises(ValueError, match="axis 1 of an array with 1 dimension"):
            d(np.zeros(9))
        with pytest.raises(ValueError, match="axis 1 of an array with 1 dimension"):
            d.matrix((9,))

    @pytest.mark.parametrize(
        "scheme", [{}, {"compact": 3, "acc": 4}], ids=["explicit", "compact"]
    )
    @pytest.mark.parametrize("n", [20, 22])
    def test_array_length_differs_from_nonuniform_coordinates_any_scheme(
        self, n, scheme
    ):
        x = np.linspace(0, 1, 21) ** 2
        d = Diff(0, x, **scheme)
        with pytest.raises(ValueError, match="21"):
            d(np.zeros(n))
        with pytest.raises(ValueError, match="21"):
            d.matrix((n,))
        # a failed attempt must not leave the operator in a broken state
        with pytest.raises(ValueError, match="21"):
            d(np.zeros(n))
        np.testing.assert_allclose(d(x**2), 2 * x, atol=1e-3)

    @pytest.mark.parametrize("n", [20, 22])
    def test_array_length_differs_from_nonuniform_coordinates(self, n):
        x = np.linspace(0, 1, 21) ** 2
        d = Diff(0, x)
        with pytest.raises(ValueError, match="coordinates of that axis have 21"):
            d(np.zeros(n))
        with pytest.raises(ValueError, match="coordinates of that axis have 21"):
            d.matrix((n,))

    def test_operator_without_grid(self):
        d = Diff(0)
        with pytest.raises(TypeError, match="No grid has been set"):
            d(np.zeros(10))
        with pytest.raises(TypeError, match="No grid has been set"):
            d.matrix((10,))

    def test_not_an_array(self):
        with pytest.raises(ValueError, match="can only be applied to arrays"):
            Diff(0, 0.1)(3.0)

    def test_boolean_and_integer_arrays_are_treated_as_numbers(self):
        d = Diff(0, 1.0)
        step = np.arange(10) >= 5

        np.testing.assert_allclose(d(step), d(step.astype(float)))
        np.testing.assert_allclose(d(np.arange(10)), 1.0)

    def test_matrix_shape_may_be_an_int_or_a_list(self):
        d = Diff(0, 0.1) ** 2
        expected = d.matrix((7,)).toarray()

        np.testing.assert_array_equal(d.matrix(7).toarray(), expected)
        np.testing.assert_array_equal(d.matrix([7]).toarray(), expected)


class TestGridDefinition:
    @pytest.mark.parametrize(
        "coords",
        [
            np.array([0.0, 0.1, 0.3, 0.2, 0.5, 0.6]),  # not monotonic
            np.array([0.0, 0.1, 0.1, 0.2, 0.5, 0.6]),  # duplicate point
            np.array([0.0, 0.1, np.nan, 0.2, 0.5, 0.6]),
        ],
    )
    def test_coordinates_must_be_strictly_monotonic(self, coords):
        with pytest.raises(ValueError, match="strictly monotonic"):
            Diff(0, coords)

    def test_decreasing_coordinates_are_fine(self):
        x = np.linspace(1, 0, 21) ** 2
        np.testing.assert_allclose(Diff(0, x)(x**2), 2 * x, atol=1e-12)

    def test_meshed_coordinates_are_rejected(self):
        X, _ = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
        with pytest.raises(ValueError, match="1D array"):
            Diff(0, X)

    def test_single_coordinate_is_rejected(self):
        with pytest.raises(ValueError, match="at least two"):
            Diff(0, np.array([1.0]))

    @pytest.mark.parametrize("spacing", [0, -0.1, float("nan"), float("inf")])
    def test_spacing_must_be_positive_and_finite(self, spacing):
        with pytest.raises(ValueError, match="Spacing must be > 0"):
            Diff(0, spacing)

    @pytest.mark.parametrize(
        "spacing", [0.1, np.float64(0.1), np.float32(0.1), np.array(0.1), 1]
    )
    def test_spacing_types(self, spacing):
        x = np.arange(10) * float(spacing)
        np.testing.assert_allclose(Diff(0, spacing)(x**2), 2 * x, rtol=1e-5, atol=1e-6)


class TestOrdersAndAccuracies:
    @pytest.mark.parametrize("acc", [0, -2, 3, 2.0, "2", True])
    def test_invalid_accuracy(self, acc):
        with pytest.raises(ValueError, match="positive EVEN integer"):
            Diff(0, 0.1, acc=acc)(np.zeros(20))

    @pytest.mark.parametrize("acc", [2, np.int64(4), np.int32(6)])
    def test_valid_accuracy_types(self, acc):
        x = np.linspace(0, 1, 30)
        np.testing.assert_allclose(
            Diff(0, x[1] - x[0], acc=acc)(x**2), 2 * x, atol=1e-9
        )

    @pytest.mark.parametrize("deriv", [-1, 1.5, "1", True])
    def test_invalid_derivative_order_for_coefficients(self, deriv):
        with pytest.raises(ValueError, match="non-negative integer"):
            coefficients(deriv, 2)

    def test_interpolation_weights_need_offsets(self):
        with pytest.raises(ValueError, match="need the offsets"):
            coefficients(0, 2)

    def test_coefficients_need_exactly_one_of_acc_and_offsets(self):
        with pytest.raises(ValueError):
            coefficients(1)
        with pytest.raises(ValueError):
            coefficients(1, acc=2, offsets=[0, 1, 2])

    def test_unknown_boundary_treatment(self):
        with pytest.raises(ValueError, match="Unknown boundary closure"):
            Diff(0, 0.1, boundary="periodic")(np.zeros(10))


@pytest.mark.filterwarnings("ignore:FinDiff is deprecated:DeprecationWarning")
class TestLegacyFinDiffArguments:
    def test_more_than_three_tuples(self):
        shape = (8, 9, 10, 11)
        f = np.random.default_rng(0).random(shape)

        op = FinDiff((0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4))

        expected = f
        for axis, h in enumerate([0.1, 0.2, 0.3, 0.4]):
            expected = Diff(axis, h)(expected)
        np.testing.assert_allclose(op(f), expected, rtol=1e-10, atol=1e-9)

    @pytest.mark.parametrize("args", [(), (0,), (0, 0.1, 2, 4), ((0,),), ((0, 0.1), 1)])
    def test_invalid_arguments_raise(self, args):
        with pytest.raises(ValueError, match="FinDiff expects"):
            FinDiff(*args)

    def test_valid_forms_still_work(self):
        x = np.linspace(0, 1, 21)
        dx = x[1] - x[0]
        np.testing.assert_allclose(FinDiff(0, dx)(x**2), 2 * x, atol=1e-10)
        np.testing.assert_allclose(FinDiff(0, dx, 2)(x**2), 2, atol=1e-8)
        np.testing.assert_allclose(FinDiff((0, dx, 2))(x**2), 2, atol=1e-8)
        np.testing.assert_allclose(FinDiff(0, x, 2)(x**2), 2, atol=1e-8)
