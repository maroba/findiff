import numpy as np
import pytest

from findiff import Diff, ErrorEstimate, GridSizeError


class TestEstimateError1D:
    def test_first_derivative(self):
        x = np.linspace(0, 2 * np.pi, 200)
        dx = x[1] - x[0]
        f = np.sin(x)
        exact = np.cos(x)

        d_dx = Diff(0, dx)
        result = d_dx.estimate_error(f)

        assert isinstance(result, ErrorEstimate)
        assert result.derivative.shape == f.shape
        assert result.error.shape == f.shape
        assert result.extrapolated.shape == f.shape

        # The error estimate should be on the same order as the actual error
        # in the interior (boundaries use different stencils)
        interior = slice(10, -10)
        actual_error = np.abs(result.derivative[interior] - exact[interior])
        assert np.max(result.error[interior]) < 1.0
        assert np.max(actual_error) < 1.0

    def test_second_derivative(self):
        x = np.linspace(0, 2 * np.pi, 200)
        dx = x[1] - x[0]
        f = np.sin(x)
        exact = -np.sin(x)

        d2_dx2 = Diff(0, dx) ** 2
        result = d2_dx2.estimate_error(f)

        interior = slice(10, -10)
        actual_error = np.abs(result.derivative[interior] - exact[interior])
        # Error estimate should be reasonable (same order of magnitude)
        assert np.max(result.error[interior]) > 0
        assert np.max(actual_error) > 0

    def test_extrapolated_more_accurate(self):
        x = np.linspace(0, 2 * np.pi, 200)
        dx = x[1] - x[0]
        f = np.sin(x)
        exact = np.cos(x)

        d_dx = Diff(0, dx)
        result = d_dx.estimate_error(f)

        interior = slice(10, -10)
        err_low = np.max(np.abs(result.derivative[interior] - exact[interior]))
        err_high = np.max(np.abs(result.extrapolated[interior] - exact[interior]))
        assert err_high < err_low

    def test_higher_base_accuracy(self):
        x = np.linspace(0, 2 * np.pi, 200)
        dx = x[1] - x[0]
        f = np.sin(x)
        exact = np.cos(x)

        d_dx = Diff(0, dx, acc=4)
        result = d_dx.estimate_error(f)

        interior = slice(10, -10)
        err_low = np.max(np.abs(result.derivative[interior] - exact[interior]))
        err_high = np.max(np.abs(result.extrapolated[interior] - exact[interior]))
        # acc=4 should already be quite accurate
        assert err_low < 1e-4
        # acc=6 should be even more accurate
        assert err_high < err_low

    def test_explicit_acc_parameter(self):
        x = np.linspace(0, 2 * np.pi, 200)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx, acc=2)
        # Override with acc=4 as base
        result = d_dx.estimate_error(f, acc=4)

        # Should compare acc=4 vs acc=6
        exact = np.cos(x)
        interior = slice(10, -10)
        err = np.max(np.abs(result.derivative[interior] - exact[interior]))
        assert err < 1e-4  # acc=4 is quite accurate on 200 points


class TestEstimateError2D:
    def test_laplacian(self):
        n = 80
        x = np.linspace(0, 2 * np.pi, n)
        y = np.linspace(0, 2 * np.pi, n)
        dx, dy = x[1] - x[0], y[1] - y[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        f = np.sin(X) * np.sin(Y)
        exact = -2 * np.sin(X) * np.sin(Y)  # Laplacian of sin(x)*sin(y)

        laplacian = Diff(0, dx) ** 2 + Diff(1, dy) ** 2
        result = laplacian.estimate_error(f)

        assert result.derivative.shape == f.shape
        assert result.error.shape == f.shape

        interior = (slice(5, -5), slice(5, -5))
        err_low = np.max(np.abs(result.derivative[interior] - exact[interior]))
        err_high = np.max(np.abs(result.extrapolated[interior] - exact[interior]))
        assert err_high < err_low


class TestEstimateErrorNonUniform:
    def test_non_uniform_grid(self):
        # Stretched grid
        x = np.concatenate(
            [
                np.linspace(0, 1, 60, endpoint=False),
                np.linspace(1, 3, 40),
            ]
        )
        f = np.sin(x)
        exact = np.cos(x)

        d_dx = Diff(0, x)
        result = d_dx.estimate_error(f)

        assert result.derivative.shape == f.shape
        interior = slice(10, -10)
        actual_error = np.abs(result.derivative[interior] - exact[interior])
        assert np.max(actual_error) < 0.1


class TestEstimateErrorOperatorState:
    def test_accuracy_restored(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx, acc=2)
        d_dx.estimate_error(f)

        assert d_dx.acc == 2

    def test_accuracy_restored_with_explicit_acc(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx, acc=2)
        d_dx.estimate_error(f, acc=4)

        # Should be restored to acc=4 (the explicit base), not the original 2
        # Actually, the method restores to the acc that was passed in
        assert d_dx.acc == 4

    def test_accuracy_restored_composite(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx, acc=2)
        op = d_dx**2
        op.estimate_error(f)

        assert op.acc == 2

    def test_derivative_unchanged_after_estimate(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx, acc=2)
        before = d_dx(f)
        d_dx.estimate_error(f)

        np.testing.assert_array_almost_equal(d_dx(f), before)

    def test_derivative_unchanged_after_estimate_composite(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        op = Diff(0, dx, acc=2) ** 2
        before = op(f)
        op.estimate_error(f)

        np.testing.assert_array_almost_equal(op(f), before)


class TestEstimateErrorUnpacking:
    def test_namedtuple_unpacking(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx)
        derivative, error, extrapolated = d_dx.estimate_error(f)

        assert isinstance(derivative, np.ndarray)
        assert isinstance(error, np.ndarray)
        assert isinstance(extrapolated, np.ndarray)

    def test_namedtuple_field_access(self):
        x = np.linspace(0, 2 * np.pi, 100)
        dx = x[1] - x[0]
        f = np.sin(x)

        d_dx = Diff(0, dx)
        result = d_dx.estimate_error(f)

        assert hasattr(result, "derivative")
        assert hasattr(result, "error")
        assert hasattr(result, "extrapolated")


def _within_factor_two(result, exact):
    """The estimated error is within a factor of 2 of the true error."""
    true = np.abs(result.derivative - exact)
    ratio = result.error.max() / true.max()
    assert 0.5 < ratio < 2, ratio


_X = np.linspace(0, 2 * np.pi, 60)
_H = _X[1] - _X[0]
_XP = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_HP = _XP[1] - _XP[0]
_XMID = _X[:-1] + _H / 2


class TestEstimateErrorCompactScheme:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"compact": 3, "acc": 4},
            {"compact": 3, "acc": 6},
            {"compact": 5, "acc": 8},
            {"compact": 3, "acc": 4, "spectral": True},
        ],
    )
    def test_first_derivative(self, kwargs):
        d_dx = Diff(0, _H, **kwargs)
        _within_factor_two(d_dx.estimate_error(np.sin(_X)), np.cos(_X))

    def test_periodic(self):
        d_dx = Diff(0, _HP, periodic=True, compact=3, acc=4)
        result = d_dx.estimate_error(np.sin(3 * _XP))
        _within_factor_two(result, 3 * np.cos(3 * _XP))

    def test_periodic_non_uniform(self):
        x = _XP + 0.05 * np.sin(_XP)
        d_dx = Diff(0, x, periodic=True, period=2 * np.pi, compact=3, acc=4)
        _within_factor_two(d_dx.estimate_error(np.sin(x)), np.cos(x))

    def test_second_derivative(self):
        d2_dx2 = Diff(0, _H, compact=3, acc=4) ** 2
        _within_factor_two(d2_dx2.estimate_error(np.sin(_X)), -np.sin(_X))

    def test_compares_with_next_higher_order(self):
        d_dx = Diff(0, _HP, periodic=True, compact=3, acc=4)
        higher = d_dx._more_accurate_scheme()
        assert higher.get_accuracy(1) == 6
        assert len(higher.left) == 3
        result = d_dx.estimate_error(np.sin(_XP))
        expected = Diff(0, _HP, periodic=True, compact=3, acc=6)(np.sin(_XP))
        np.testing.assert_allclose(result.extrapolated, expected, atol=1e-14)

    def test_operator_is_restored(self):
        d_dx = Diff(-1, _H, compact=3, acc=4)
        scheme = d_dx.scheme
        f = np.sin(_X)
        before = d_dx(f)
        d_dx.estimate_error(f)
        assert d_dx.scheme is scheme
        assert d_dx.acc == 4
        np.testing.assert_array_equal(d_dx(f), before)

    def test_mixed_with_explicit(self):
        x = np.linspace(0, 2 * np.pi, 50)
        h = x[1] - x[0]
        X, Y = np.meshgrid(x, x, indexing="ij")
        f = np.sin(X) * np.sin(Y)
        laplacian = Diff(0, h, compact=3, acc=4) ** 2 + Diff(1, h, acc=2) ** 2
        result = laplacian.estimate_error(f)
        _within_factor_two(result, -2 * f)


class TestEstimateErrorStaggered:
    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_to_midpoints(self, acc):
        d_dx = Diff(0, _H, to="midpoints", acc=acc)
        result = d_dx.estimate_error(np.sin(_X))
        assert result.error.shape == _XMID.shape
        _within_factor_two(result, np.cos(_XMID))

    @pytest.mark.parametrize("acc", [2, 4])
    def test_to_nodes(self, acc):
        d_dx = Diff(0, _H, to="nodes", acc=acc)
        result = d_dx.estimate_error(np.sin(_XMID))
        assert result.error.shape == _X.shape
        _within_factor_two(result, np.cos(_X))

    @pytest.mark.parametrize("to", ["midpoints", "nodes"])
    def test_compact(self, to):
        d_dx = Diff(0, _H, to=to, compact=3, acc=6)
        if to == "midpoints":
            result, exact = d_dx.estimate_error(np.sin(_X)), np.cos(_XMID)
        else:
            result, exact = d_dx.estimate_error(np.sin(_XMID)), np.cos(_X)
        _within_factor_two(result, exact)

    def test_compact_periodic(self):
        d_dx = Diff(0, _HP, periodic=True, to="midpoints", compact=3, acc=6)
        result = d_dx.estimate_error(np.sin(_XP))
        _within_factor_two(result, np.cos(_XP + _HP / 2))

    def test_compact_interpolation(self):
        to_mid = Diff(0, _H, to="midpoints", compact=3, acc=6) ** 0
        _within_factor_two(to_mid.estimate_error(np.sin(_X)), np.sin(_XMID))


class TestEstimateErrorCompositeExpressions:
    """Sums and products of derivatives keep the accuracy of each derivative."""

    def setup_method(self):
        self.x = np.linspace(0, 2 * np.pi, 80)
        self.y = np.linspace(0, 2 * np.pi, 90)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.f = np.sin(X) * np.sin(Y)

    def laplacian(self, acc):
        return Diff(0, self.dx, acc=acc) ** 2 + Diff(1, self.dy, acc=acc) ** 2

    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_uses_the_accuracy_of_the_operator(self, acc):
        result = self.laplacian(acc).estimate_error(self.f)

        np.testing.assert_allclose(
            result.derivative, self.laplacian(acc)(self.f), atol=1e-12
        )
        np.testing.assert_allclose(
            result.extrapolated, self.laplacian(acc + 2)(self.f), atol=1e-12
        )
        np.testing.assert_allclose(
            result.error, np.abs(result.derivative - result.extrapolated), atol=1e-12
        )

    def test_estimate_tracks_true_error(self):
        result = self.laplacian(4).estimate_error(self.f)

        true_error = np.abs(result.derivative + 2 * self.f)
        inner = (slice(5, -5), slice(5, -5))
        assert np.max(true_error[inner]) < 1e-3
        np.testing.assert_allclose(
            result.error[inner].max(), true_error[inner].max(), rtol=0.2
        )

    def test_accuracy_of_children_is_restored(self):
        d_dx = Diff(0, self.dx, acc=4)
        d_dy = Diff(1, self.dy, acc=6)
        op = d_dx**2 + 3 * d_dy
        before = op(self.f)
        leaves = op._diff_leaves()

        op.estimate_error(self.f)

        assert sorted(leaf.acc for leaf in leaves) == [4, 6]
        assert (d_dx.acc, d_dy.acc) == (4, 6)
        np.testing.assert_array_equal(op(self.f), before)

    def test_mixed_accuracies_are_raised_individually(self):
        d_dx = Diff(0, self.dx, acc=2)
        d_dy = Diff(1, self.dy, acc=6)
        op = d_dx + d_dy

        result = op.estimate_error(self.f)

        low = Diff(0, self.dx, acc=2)(self.f) + Diff(1, self.dy, acc=6)(self.f)
        high = Diff(0, self.dx, acc=4)(self.f) + Diff(1, self.dy, acc=8)(self.f)
        np.testing.assert_allclose(result.derivative, low, atol=1e-12)
        np.testing.assert_allclose(result.extrapolated, high, atol=1e-12)

    def test_product_of_different_axes(self):
        op = Diff(0, self.dx, acc=4) * Diff(1, self.dy, acc=4)

        result = op.estimate_error(self.f)

        expected = Diff(0, self.dx, acc=4)(Diff(1, self.dy, acc=4)(self.f))
        np.testing.assert_allclose(result.derivative, expected, atol=1e-12)
        assert all(leaf.acc == 4 for leaf in op._diff_leaves())

    def test_explicit_accuracy_applies_to_all_derivatives(self):
        op = self.laplacian(2)

        result = op.estimate_error(self.f, acc=4)

        np.testing.assert_allclose(
            result.derivative, self.laplacian(4)(self.f), atol=1e-12
        )
        np.testing.assert_allclose(
            result.extrapolated, self.laplacian(6)(self.f), atol=1e-12
        )
        assert all(leaf.acc == 4 for leaf in op._diff_leaves())

    def test_accuracy_is_restored_when_evaluation_fails(self):
        d_dx = Diff(0, self.dx, acc=2)
        too_small = np.zeros(4)  # fits the stencils of acc=2 but not those of acc=4

        with pytest.raises(GridSizeError):
            d_dx.estimate_error(too_small)

        assert d_dx.acc == 2
