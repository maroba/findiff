import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from findiff import Gradient, Divergence, Curl, Laplacian


class TestGradient:
    def test_3d_gradient_on_scalar_func(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.sin(X) * np.sin(Y) * np.sin(Z)
        grad_f_ex = np.array(
            [
                np.cos(X) * np.sin(Y) * np.sin(Z),
                np.sin(X) * np.cos(Y) * np.sin(Z),
                np.sin(X) * np.sin(Y) * np.cos(Z),
            ]
        )
        grad = Gradient(spac=h, acc=4)
        grad_f = grad(f)
        assert_array_almost_equal(grad_f, grad_f_ex)

    def test_spacing_with_h(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.sin(X) * np.sin(Y) * np.sin(Z)
        grad_f_ex = np.array(
            [
                np.cos(X) * np.sin(Y) * np.sin(Z),
                np.sin(X) * np.cos(Y) * np.sin(Z),
                np.sin(X) * np.sin(Y) * np.cos(Z),
            ]
        )
        grad = Gradient(h=h, acc=4)
        grad_f = grad(f)
        assert_array_almost_equal(grad_f, grad_f_ex)

    def test_3d_gradient_on_scalar_func_non_uni(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.sin(X) * np.sin(Y) * np.sin(Z)
        grad_f_ex = np.array(
            [
                np.cos(X) * np.sin(Y) * np.sin(Z),
                np.sin(X) * np.cos(Y) * np.sin(Z),
                np.sin(X) * np.sin(Y) * np.cos(Z),
            ]
        )
        grad = Gradient(coords=axes, acc=4)
        grad_f = grad(f)
        assert_array_almost_equal(grad_f, grad_f_ex)

    def test_3d_gradient_on_vector_func_should_fail(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.array(
            [np.sin(X) * np.sin(Y) * np.sin(Z), np.sin(X) * np.sin(Y) * np.sin(Z)]
        )
        grad = Gradient(spac=h, acc=4)
        with pytest.raises(ValueError):
            grad(f)


class TestDivergence:
    def test_3d_divergence_on_vector_func(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.array([np.sin(X) * np.sin(Y) * np.sin(Z)] * 3)
        assert f.shape == (3, 50, 50, 50)
        div_f_ex = (
            np.cos(X) * np.sin(Y) * np.sin(Z)
            + np.sin(X) * np.cos(Y) * np.sin(Z)
            + np.sin(X) * np.sin(Y) * np.cos(Z)
        )

        div = Divergence(spac=h, acc=4)
        div_f = div(f)
        assert_array_almost_equal(div_f, div_f_ex)

    def test_3d_divergence_on_vector_func_of_wrong_dim(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.array([np.sin(X) * np.sin(Y) * np.sin(Z)] * 3)
        assert f.shape == (3, 50, 50, 50)
        div = Divergence(spac=[1, 1], acc=4)
        with pytest.raises(ValueError):
            div(f)


class TestCurl:
    def test_curl_on_3d_vector_func(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.array([np.sin(X) * np.sin(Y) * np.sin(Z)] * 3)
        assert f.shape == (3, 50, 50, 50)
        curl_f_ex = np.array(
            [
                np.sin(X) * np.cos(Y) * np.sin(Z) - np.sin(X) * np.sin(Y) * np.cos(Z),
                np.sin(X) * np.sin(Y) * np.cos(Z) - np.cos(X) * np.sin(Y) * np.sin(Z),
                np.cos(X) * np.sin(Y) * np.sin(Z) - np.sin(X) * np.cos(Y) * np.sin(Z),
            ]
        )
        curl = Curl(spac=h, acc=4)
        curl_f = curl(f)
        assert_array_almost_equal(curl_f, curl_f_ex)

    def test_curl_for_2d(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.array(
            [
                -np.sin(Y) * np.cos(X),
                np.sin(X) * np.cos(Y),
            ]
        )
        # scalar curl in 2D: dF_y/dx - dF_x/dy = cos(X)*cos(Y) - (-cos(Y)*cos(X)) = 2*cos(X)*cos(Y)
        curl_f_ex = 2 * np.cos(X) * np.cos(Y)
        curl = Curl(spac=h, acc=4)
        curl_f = curl(f)
        assert_array_almost_equal(curl_f, curl_f_ex, decimal=4)

    def test_curl_for_2d_function(self):
        """2D curl of an irrotational field should be zero."""
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        # gradient of a scalar is irrotational
        f = np.array([2 * X, 2 * Y])  # grad(x^2 + y^2)
        curl = Curl(spac=h, acc=4)
        curl_f = curl(f)
        assert_array_almost_equal(curl_f, np.zeros_like(X), decimal=4)

    def test_curl_for_1d(self):
        with pytest.raises(ValueError):
            Curl(spac=[1], acc=4)

    def test_curl_for_4d(self):
        with pytest.raises(ValueError):
            Curl(spac=[1, 1, 1, 1], acc=4)

    def test_curl_2d_wrong_shape(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.array([np.sin(X) * np.sin(Y)] * 3)  # 3 components but 2D grid
        curl = Curl(spac=h, acc=4)
        with pytest.raises(ValueError):
            curl(f)

    def test_curl_3d_wrong_shape(self):
        axes, h, [X, Y, Z] = init_mesh(3, (50, 50, 50))
        f = np.array([np.sin(X) * np.sin(Y) * np.sin(Z)] * 2)  # 2 components but 3D
        curl = Curl(spac=h, acc=4)
        with pytest.raises(ValueError):
            curl(f)

    def test_curl_2d_non_uniform(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.array(
            [
                -np.sin(Y) * np.cos(X),
                np.sin(X) * np.cos(Y),
            ]
        )
        curl_f_ex = 2 * np.cos(X) * np.cos(Y)
        curl = Curl(coords=axes, acc=4)
        curl_f = curl(f)
        assert_array_almost_equal(curl_f, curl_f_ex, decimal=4)

    def test_curl_2d_returns_scalar_shape(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.array([X, Y])
        curl = Curl(spac=h, acc=4)
        curl_f = curl(f)
        assert curl_f.shape == X.shape

    def test_laplacian(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = X**2 + Y**2
        laplace = Laplacian(h)
        np.testing.assert_array_almost_equal(laplace(f), 4 * np.ones_like(X))


class TestLaplacianNonUniform:
    def test_2d_non_uniform(self):
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.sin(X) * np.sin(Y)
        expected = -2 * np.sin(X) * np.sin(Y)
        laplace = Laplacian(coords=axes, acc=4)
        assert_array_almost_equal(laplace(f), expected, decimal=4)

    def test_3d_non_uniform(self):
        axes, h, [X, Y, Z] = init_mesh(3, (30, 30, 30))
        f = np.sin(X) * np.sin(Y) * np.sin(Z)
        expected = -3 * np.sin(X) * np.sin(Y) * np.sin(Z)
        laplace = Laplacian(coords=axes, acc=4)
        assert_array_almost_equal(laplace(f), expected, decimal=3)

    def test_1d_non_uniform(self):
        x = np.linspace(0, np.pi, 100)
        f = np.sin(x)
        expected = -np.sin(x)
        laplace = Laplacian(coords=[x], acc=4)
        assert_array_almost_equal(laplace(f), expected, decimal=4)

    def test_uniform_grid_gives_correct_laplacian(self):
        """On a uniform grid the coords= Laplacian is correct and at least as
        accurate as the h= path. Its central stencils are wider (the non-uniform
        scheme cannot rely on the symmetry bonus), so the two paths agree only to
        the uniform scheme's order, not bit-for-bit."""
        axes, h, [X, Y] = init_mesh(2, (50, 50))
        f = np.sin(X) * np.cos(Y)
        expected = -2 * np.sin(X) * np.cos(Y)
        result_uniform = Laplacian(h=h, acc=2)(f)
        result_nonuniform = Laplacian(coords=axes, acc=2)(f)

        interior = (slice(2, -2), slice(2, -2))
        assert_array_almost_equal(
            result_nonuniform[interior], expected[interior], decimal=3
        )
        err_uniform = np.max(np.abs(result_uniform[interior] - expected[interior]))
        err_nonuniform = np.max(
            np.abs(result_nonuniform[interior] - expected[interior])
        )
        assert err_nonuniform <= err_uniform

    def test_h_and_coords_raises(self):
        axes, h, _ = init_mesh(2, (10, 10))
        with pytest.raises(ValueError, match="not both"):
            Laplacian(h=h, coords=axes)


def init_mesh(ndims, npoints):
    axes = [np.linspace(-1, 1, npoints[k]) for k in range(ndims)]
    h = [x[1] - x[0] for x in axes]
    mesh = np.meshgrid(*axes, indexing="ij")
    return axes, h, mesh


class TestVectorOperatorArguments:
    def make_3d(self):
        axes = [np.linspace(0, 1, n) for n in (11, 12, 13)]
        h = [a[1] - a[0] for a in axes]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        return axes, h, X, Y, Z

    @pytest.mark.parametrize("cls", [Gradient, Divergence, Curl])
    def test_neither_h_nor_coords_raises(self, cls):
        with pytest.raises(ValueError, match="exactly one of 'h'"):
            cls()

    @pytest.mark.parametrize("cls", [Gradient, Divergence, Curl])
    def test_h_and_coords_raises(self, cls):
        with pytest.raises(ValueError, match="exactly one of 'h'"):
            cls(h=[0.1, 0.1], coords=[np.linspace(0, 1, 5)] * 2)

    def test_scalar_spacing_raises(self):
        with pytest.raises(ValueError, match="one entry for each axis"):
            Gradient(h=0.1)

    def test_spacings_as_array(self):
        axes, h, X, Y, Z = self.make_3d()
        f = X**2 + Y**2 + Z**2

        np.testing.assert_allclose(Gradient(h=np.array(h))(f), Gradient(h=h)(f))
        np.testing.assert_allclose(Laplacian(h=np.array(h))(f), 6, atol=1e-8)
        np.testing.assert_allclose(Laplacian(h=tuple(h))(f), 6, atol=1e-8)

    def test_keyword_arguments_reach_the_derivatives_for_uniform_grids(self):
        n = 32
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        f = np.sin(X) * np.cos(Y)

        grad = Gradient(h=[x[1] - x[0]] * 2, acc=6, periodic=True)(f)

        np.testing.assert_allclose(grad[0], np.cos(X) * np.cos(Y), atol=1e-5)
        np.testing.assert_allclose(grad[1], -np.sin(X) * np.sin(Y), atol=1e-5)

    def test_unknown_keyword_raises(self):
        with pytest.raises(TypeError):
            Gradient(h=[0.1, 0.1], accuracy=4)

    def test_divergence_of_list_of_arrays(self):
        axes, h, X, Y, Z = self.make_3d()
        div = Divergence(h=h)

        from_list = div([X**2, Y**2, Z**2])

        np.testing.assert_allclose(from_list, 2 * (X + Y + Z), atol=1e-8)
        np.testing.assert_allclose(from_list, div(np.array([X**2, Y**2, Z**2])))

    def test_curl_of_list_of_arrays(self):
        axes, h, X, Y, Z = self.make_3d()
        curl = Curl(h=h)

        result = curl([-Y, X, np.zeros_like(X)])

        np.testing.assert_allclose(result[2], 2, atol=1e-8)
        np.testing.assert_allclose(result[:2], 0, atol=1e-8)

    @pytest.mark.parametrize(
        "shape", [(3, 11, 12), (2, 11, 12, 13), (4, 11, 12, 13), (11, 12, 13)]
    )
    def test_divergence_rejects_fields_of_wrong_shape(self, shape):
        axes, h, X, Y, Z = self.make_3d()
        with pytest.raises(ValueError, match="vector functions of the same dimension"):
            Divergence(h=h)(np.zeros(shape))

    def test_divergence_rejects_non_arrays(self):
        with pytest.raises(TypeError):
            Divergence(h=[0.1, 0.1])(3.0)
        with pytest.raises(TypeError):
            Divergence(h=[0.1, 0.1])([1.0, 2.0])

    def test_complex_fields(self):
        axes, h, X, Y, Z = self.make_3d()
        f = np.array([X**2, 1j * Y**2, Z**2])

        np.testing.assert_allclose(Divergence(h=h)(f), 2 * (X + 1j * Y + Z), atol=1e-8)
