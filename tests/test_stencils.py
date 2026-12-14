import numpy as np
import pytest

from findiff import Identity, FinDiff

pytestmark = pytest.mark.filterwarnings(
    "ignore:FinDiff is deprecated:DeprecationWarning"
)
from findiff.stencils import Stencil


class TestStencilOperations:
    def test_solve_laplace_2d_with_5_points(self):
        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]

        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1})

        expected = {(0, 0): -4, (-1, 0): 1, (1, 0): 1, (0, 1): 1, (0, -1): 1}

        assert expected == stencil.values
        assert 2 == stencil.accuracy

    def test_solve_laplace_2d_with_9_points(self):
        offsets = [
            (-1, 0),
            (0, 0),
            (1, 0),
            (0, 1),
            (0, -1),
            (-2, 0),
            (2, 0),
            (0, -2),
            (0, 2),
        ]

        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1})

        expected = {
            (0, 0): -5,
            (-1, 0): 4 / 3.0,
            (1, 0): 4 / 3.0,
            (0, 1): 4 / 3.0,
            (0, -1): 4 / 3.0,
            (-2, 0): -1 / 12.0,
            (2, 0): -1 / 12.0,
            (0, -2): -1 / 12.0,
            (0, 2): -1 / 12.0,
        }

        self.assertEqual(4, stencil.accuracy)
        self.assertEqual(len(expected), len(stencil.values))
        for off, coeff in stencil.values.items():
            self.assertAlmostEqual(coeff, expected[off])

    def assertEqual(self, first, second):
        assert first == second

    def assertAlmostEqual(self, first, second, **kwargs):
        assert first == pytest.approx(second, **kwargs)

    def test_solve_laplace_2d_with_5_points_times_2(self):
        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]

        stencil = Stencil(offsets, {(2, 0): 2, (0, 2): 2})

        expected = {(0, 0): -8, (-1, 0): 2, (1, 0): 2, (0, 1): 2, (0, -1): 2}

        self.assertEqual(expected, stencil.values)
        self.assertEqual(2, stencil.accuracy)

    def test_solve_laplace_2d_with_5_points_times_2_and_spacing(self):
        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]

        stencil = Stencil(offsets, {(2, 0): 2, (0, 2): 2}, spacings=(0.1, 0.1))

        expected = {(0, 0): -800, (-1, 0): 200, (1, 0): 200, (0, 1): 200, (0, -1): 200}

        self.assertEqual(len(expected), len(stencil.values))
        for off, coeff in stencil.values.items():
            self.assertAlmostEqual(coeff, expected[off])
        self.assertEqual(2, stencil.accuracy)

    def test_apply_laplacian_laplacian(self):

        x = y = np.linspace(0, 1, 21)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = X**3 + Y**3
        expected = 6 * X + 6 * Y

        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]
        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(dx, dy))
        at = (3, 4)
        actual = stencil(f, at)
        self.assertAlmostEqual(expected[at], actual)

    def test_apply_laplacian_laplacian_stencil_x_form(self):

        x = y = np.linspace(0, 1, 21)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = X**3 + Y**3
        expected = 6 * X + 6 * Y

        offsets = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(dx, dy))
        at = (3, 4)
        actual = stencil(f, at)
        self.assertAlmostEqual(expected[at], actual)

    def test_apply_laplacian_laplacian_stencil_outside_grid(self):

        x = y = np.linspace(0, 1, 21)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = X**3 + Y**3

        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]
        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(dx, dy))
        at = (0, 1)
        with pytest.raises(Exception):
            stencil(f, at)

        at = (3, 20)
        with pytest.raises(Exception):
            stencil(f, at)

    def test_apply_mixed_deriv(self):

        x = y = np.linspace(0, 1, 101)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = np.exp(-(X**2) - Y**2)
        expected = 4 * X * Y * f

        offsets = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
        stencil = Stencil(offsets, partials={(1, 1): 1}, spacings=(dx, dy))
        at = (3, 4)
        actual = stencil(f, at)
        self.assertAlmostEqual(expected[at], actual, abs=1e-6)

    def test_laplace_1d_9points(self):
        x = np.linspace(0, 1, 101)
        f = x**3
        expected = 6 * x
        offsets = list(range(-4, 5))
        stencil = Stencil(offsets, partials={(2,): 1}, spacings=(x[1] - x[0],))
        at = (8,)
        actual = stencil(f, at)
        self.assertAlmostEqual(expected[at], actual, abs=1.0e-6)

    def tests_apply_stencil_on_multislice(self):
        x = y = np.linspace(0, 1, 21)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = X**3 + Y**3
        expected = 6 * X + 6 * Y

        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]
        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(dx, dy))

        on_slice = slice(1, -1), slice(1, -1)
        actual = stencil(f, on=on_slice)
        np.testing.assert_array_almost_equal(expected[on_slice], actual[on_slice])

    def tests_apply_stencil_on_mask(self):
        x = y = np.linspace(0, 1, 21)
        dx = dy = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = X**3 + Y**3
        expected = 6 * X + 6 * Y

        offsets = [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)]
        stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(dx, dy))

        mask = np.full_like(f, fill_value=False, dtype=bool)
        mask[1:-1, 1:-1] = True
        actual = stencil(f, on=mask)
        np.testing.assert_array_almost_equal(expected[mask], actual[mask])

    def test_helmholtz_stencil_issue_60(self):
        # This is a regression test for issue #60.

        H = Identity() - FinDiff(0, 1, 2)

        stencil_set = H.stencil((10,))

        expected = {
            ("L",): {(0,): -1.0, (1,): 5.0, (2,): -4.0, (3,): 1.0},
            ("C",): {(-1,): -1.0, (0,): 3.0, (1,): -1.0},
            ("H",): {(-3,): 1.0, (-2,): -4.0, (-1,): 5.0, (0,): -1.0},
        }

        actual = stencil_set.data
        self.assertEqual(len(expected), len(actual))
        self.assertEqual(expected.keys(), actual.keys())
        for key, expected_stencil in expected.items():
            actual_stencil = actual[key]

            self.assertEqual(expected_stencil.keys(), actual_stencil.keys())
            for offset, expected_coef in expected_stencil.items():
                actual_coef = actual_stencil[offset]
                self.assertAlmostEqual(expected_coef, actual_coef)


class TestStencilSliceBugs:
    """Test cases for reproducing slice handling bugs in Stencil class. (Issue #99)"""

    def test_negative_slice_indices_bug(self):

        # Create a simple 3D grid
        grid_shape = (3, 3, 3)
        x = y = z = np.linspace(0, 1, 3)

        # Create a level set that varies linearly along x-axis
        level_set = np.zeros(grid_shape)
        for i in range(3):
            level_set[i, :, :] = x[i]

        dx = dy = dz = x[1] - x[0]  # 0.5
        spacings = (dx, dy, dz)

        # Set up forward difference stencil for first derivative along x-axis
        offsets = [(0, 0, 0), (1, 0, 0)]
        partials = {(1, 0, 0): 1}  # First derivative in x direction

        stencil = Stencil(offsets=offsets, partials=partials, spacings=spacings)

        # slice(0, -1) should select all elements except the last along axis 0
        slices = (slice(0, -1), slice(None), slice(None))

        derivative = stencil(level_set, on=slices)

        assert derivative.shape == (3, 3, 3)
        expected_derivative = 1.0
        np.testing.assert_allclose(derivative[0:2, :, :], expected_derivative)

    def test_slice_none_canonicalization_bug(self):
        # Create a simple 3D array
        level_set = np.ones((3, 3, 3))

        # Create a simple stencil
        offsets = [(0, 0, 0), (1, 0, 0)]
        partials = {(1, 0, 0): 1}
        spacings = (0.5, 0.5, 0.5)

        stencil = Stencil(offsets=offsets, partials=partials, spacings=spacings)

        # Test slice(None) handling - this should select all elements
        slices = (slice(0, -1), slice(None), slice(None))

        derivative = stencil(level_set, on=slices)

        # Should return a result with the expected shape
        assert derivative.shape == (3, 3, 3)

    def test_workaround_explicit_slice_bounds_works(self):
        """Test that explicit slice bounds work as expected (user's workaround)."""
        # Create a simple 3D grid
        grid_shape = (3, 3, 3)
        x = y = z = np.linspace(0, 1, 3)

        # Create a level set that varies linearly along x-axis
        level_set = np.zeros(grid_shape)
        for i in range(3):
            level_set[i, :, :] = x[i]

        dx = dy = dz = x[1] - x[0]  # 0.5
        spacings = (dx, dy, dz)

        # Set up forward difference stencil for first derivative along x-axis
        offsets = [(0, 0, 0), (1, 0, 0)]
        partials = {(1, 0, 0): 1}  # First derivative in x direction

        stencil = Stencil(offsets=offsets, partials=partials, spacings=spacings)

        # Workaround: Use explicit bounds instead of slice(None) or slice(0, -1)
        slices = (
            slice(0, level_set.shape[0] - 1),  # Instead of slice(0, -1)
            slice(0, level_set.shape[1]),  # Instead of slice(None)
            slice(0, level_set.shape[2]),  # Instead of slice(None)
        )

        # This should work fine
        derivative = stencil(level_set, on=slices)

        # The derivative should be 1.0 everywhere except the last slice along x-axis
        expected_derivative = 1.0
        assert derivative.shape == (3, 3, 3)

        # First two slices should have derivative = 1.0
        np.testing.assert_allclose(derivative[0:2, :, :], expected_derivative)

        # Last slice should be 0 (not computed)
        np.testing.assert_allclose(derivative[2, :, :], 0.0)

    def test_canonic_slice_method_bugs(self):

        # Create a dummy stencil to access the _canonic_slice method
        offsets = [(0,), (1,)]
        partials = {(1,): 1}
        stencil = Stencil(offsets=offsets, partials=partials)

        length = 5

        # slice(None) should become slice(0, length)
        canonical = stencil._canonic_slice(slice(None), length)
        assert canonical.start == 0
        assert canonical.stop == length

        # slice(0, -1) should become slice(0, 4)
        canonical = stencil._canonic_slice(slice(0, -1), length)
        assert canonical.start == 0
        assert canonical.stop == length - 1

        # slice(1, -1) should become slice(1, 4)
        canonical = stencil._canonic_slice(slice(1, -1), length)
        assert canonical.start == 1
        assert canonical.stop == length - 1


def _rank_based_taylor_terms(stencil):
    """Reference selection of Taylor terms via repeated rank computations."""
    rows, terms = [], []
    for order in range(stencil.max_order):
        for term in stencil._multinomial_powers(order):
            candidate = rows + [stencil._system_matrix_row(term)]
            if np.linalg.matrix_rank(np.array(candidate, dtype=float)) == len(
                candidate
            ):
                rows, terms = candidate, terms + [term]
            if len(rows) == len(stencil.offsets):
                return terms


class TestStencilSystemMatrix:
    @pytest.mark.parametrize(
        "offsets",
        [
            [(-1,), (0,), (1,)],
            [(0,), (1,), (2,), (3,), (4,)],
            [(-1, 0), (0, 0), (1, 0), (0, 1), (0, -1)],
            [(i, j) for i in range(-1, 2) for j in range(-1, 2)],
            [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 2), (-1, 1)],
            [
                (i, j, k)
                for i in range(-1, 2)
                for j in range(-1, 2)
                for k in range(-1, 2)
            ],
            [
                (-2, 0, 0),
                (-1, 0, 0),
                (0, 0, 0),
                (1, 0, 0),
                (2, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ],
        ],
    )
    def test_taylor_terms_match_rank_based_selection(self, offsets):
        partials = {tuple(1 if j == 0 else 0 for j in range(len(offsets[0]))): 1}
        stencil = Stencil(offsets, partials)

        _, terms = stencil._system_matrix()

        assert terms == _rank_based_taylor_terms(stencil)

    def test_dependent_taylor_terms_are_skipped(self):
        # All points lie on the x-axis, so every term with a y-power vanishes.
        stencil = Stencil([(-1, 0), (0, 0), (1, 0)], {(2, 0): 1})

        _, terms = stencil._system_matrix()

        assert terms == [(0, 0), (1, 0), (2, 0)]
        assert stencil.values == pytest.approx({(-1, 0): 1, (0, 0): -2, (1, 0): 1})

    def test_large_3d_stencil_is_exact_for_polynomials(self):
        offsets = [
            (i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)
        ]
        spacings = (0.5, 1.0, 2.0)
        stencil = Stencil(offsets, {(2, 0, 0): 1, (0, 2, 0): 1, (0, 0, 2): 1}, spacings)

        x, y, z = [np.arange(-2, 3) * h for h in spacings]
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        f = X**4 + X**2 * Y**2 + Y**3 * Z + Z**4

        # Laplacian at the origin: 12x^2 + 2y^2 + 2x^2 + 6yz + 12z^2 = 0
        assert stencil(f, at=(2, 2, 2)) == pytest.approx(0, abs=1e-8)
        g = X**2 + 3 * Y**2 - Z**2
        assert stencil(g, at=(2, 2, 2)) == pytest.approx(2 + 6 - 2)

    def test_duplicate_offsets_raise(self):
        with pytest.raises(Exception, match="Not enough terms"):
            Stencil([(0,), (0,), (1,)], {(1,): 1})


class TestStencilOnMask:
    """The symmetric stencils used above are blind to the sign of the offsets."""

    def test_first_derivative_on_mask_has_correct_sign(self):
        x = np.linspace(0, 1, 21)
        dx = x[1] - x[0]
        f = x**2
        stencil = Stencil([-1, 0, 1], {(1,): 1}, spacings=dx)

        mask = np.zeros_like(x, dtype=bool)
        mask[1:-1] = True
        actual = stencil(f, on=mask)

        np.testing.assert_allclose(actual[mask], 2 * x[mask])
        np.testing.assert_array_equal(actual[~mask], 0)

    def test_one_sided_stencil_on_mask(self):
        x = np.linspace(0, 1, 21)
        dx = x[1] - x[0]
        f = x**2
        stencil = Stencil([0, 1, 2], {(1,): 1}, spacings=dx)

        mask = np.zeros_like(x, dtype=bool)
        mask[:-2] = True
        actual = stencil(f, on=mask)

        np.testing.assert_allclose(actual[mask], 2 * x[mask], atol=1e-12)

    def test_asymmetric_2d_stencil_on_scattered_mask(self):
        x = y = np.linspace(0, 1, 15)
        dx = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")
        f = X**2 * Y + 3 * Y**2
        offsets = [(0, 0), (1, 0), (2, 0), (0, -1), (0, -2)]
        stencil = Stencil(offsets, {(1, 0): 1, (0, 1): 2}, spacings=[dx, dx])

        rng = np.random.default_rng(0)
        mask = np.zeros_like(X, dtype=bool)
        mask[:-2, 2:] = rng.random((13, 13)) < 0.3
        actual = stencil(f, on=mask)

        expected = 2 * X * Y + 2 * (X**2 + 6 * Y)
        np.testing.assert_allclose(actual[mask], expected[mask], atol=1e-10)

    def test_mask_agrees_with_slices_and_single_points(self):
        rng = np.random.default_rng(1)
        f = rng.random((9, 8))
        offsets = [(0, 0), (1, 0), (-1, 1), (0, -1), (1, 1)]
        stencil = Stencil(offsets, {(1, 0): 1, (0, 1): 1})

        mask = np.zeros_like(f, dtype=bool)
        mask[1:-1, 1:-1] = True
        on_mask = stencil(f, on=mask)
        on_slices = stencil(f, on=(slice(1, -1), slice(1, -1)))

        np.testing.assert_allclose(on_mask, on_slices)
        for at in [(1, 1), (4, 3), (7, 6)]:
            np.testing.assert_allclose(on_mask[at], stencil(f, at=at))

    def test_mask_reaching_outside_of_grid_raises(self):
        f = np.arange(10.0)
        stencil = Stencil([-1, 0, 1], {(1,): 1})
        mask = np.ones_like(f, dtype=bool)

        with pytest.raises(IndexError, match="outside of grid"):
            stencil(f, on=mask)

    def test_slices_reaching_outside_of_grid_raise(self):
        f = np.arange(10.0)
        stencil = Stencil([-1, 0, 1], {(1,): 1})

        with pytest.raises(IndexError, match="outside of grid"):
            stencil(f, on=(slice(0, 5),))
        with pytest.raises(IndexError, match="outside of grid"):
            stencil(f, on=(slice(5, None),))

    def test_single_slice_is_accepted_in_1d(self):
        f = np.arange(10.0) ** 2
        stencil = Stencil([-1, 0, 1], {(2,): 1})

        np.testing.assert_allclose(stencil(f, on=slice(1, -1))[1:-1], 2)

    def test_mask_with_wrong_shape_raises(self):
        stencil = Stencil([-1, 0, 1], {(1,): 1})
        with pytest.raises(ValueError, match="boolean mask"):
            stencil(np.arange(10.0), on=np.ones(9, dtype=bool))

    @pytest.mark.parametrize("kwargs", [{}, {"at": (2,), "on": (slice(1, -1),)}])
    def test_needs_exactly_one_of_at_and_on(self, kwargs):
        stencil = Stencil([-1, 0, 1], {(1,): 1})
        with pytest.raises(ValueError, match="exactly one"):
            stencil(np.arange(10.0), **kwargs)

    def test_integer_arrays_are_not_truncated(self):
        f = np.arange(10) ** 2
        stencil = Stencil([-1, 0, 1], {(1,): 1})

        actual = stencil(f, on=(slice(1, -1),))

        np.testing.assert_allclose(actual[1:-1], 2 * np.arange(1, 9))

    def test_stencil_is_exported(self):
        import findiff

        assert findiff.Stencil is Stencil


class TestStencilSet:
    @pytest.mark.parametrize("acc", [2, 4, 6])
    @pytest.mark.parametrize("order", [1, 2, 3])
    def test_apply_matches_operator_at_every_point_1d(self, order, acc):
        from findiff import Diff

        x = np.linspace(0, 1, 25)
        f = np.exp(x)
        op = Diff(0, x[1] - x[0], acc=acc) ** order
        stencils = op.stencil(f.shape)
        expected = op(f)

        actual = np.array([stencils.apply(f, i) for i in range(len(x))])

        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-8 * np.abs(expected).max()
        )
        np.testing.assert_allclose(
            stencils.apply_all(f),
            expected,
            rtol=1e-8,
            atol=1e-8 * np.abs(expected).max(),
        )

    def test_apply_matches_operator_near_boundary_2d(self):
        from findiff import Diff

        x = np.linspace(0, 1, 12)
        y = np.linspace(0, 2, 14)
        X, Y = np.meshgrid(x, y, indexing="ij")
        f = np.sin(X) * np.cos(Y)
        op = Diff(0, x[1] - x[0], acc=4) ** 2 + Diff(1, y[1] - y[0], acc=4) ** 2
        stencils = op.stencil(f.shape)
        expected = op(f)

        for idx in [(0, 0), (1, 1), (1, 6), (5, 12), (10, 12), (11, 13), (-1, -2)]:
            np.testing.assert_allclose(
                stencils.apply(f, idx), expected[idx], rtol=1e-9, atol=1e-11
            )
        np.testing.assert_allclose(
            stencils.apply_all(f), expected, rtol=1e-9, atol=1e-11
        )

    def test_apply_rejects_bad_index(self):
        from findiff import Diff

        stencils = (Diff(0, 0.1) ** 2).stencil((10,))
        f = np.arange(10.0)

        with pytest.raises(IndexError):
            stencils.apply(f, 10)
        with pytest.raises(ValueError):
            stencils.apply(f, (1, 2))
        with pytest.raises(ValueError):
            stencils.apply_all(np.arange(11.0))
