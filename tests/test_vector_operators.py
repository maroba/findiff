"""Hessian, Jacobian, vector Laplacian, directional derivative, biharmonic
operator and the divergence of tensor fields."""

import numpy as np
import pytest

from findiff import (
    Biharmonic,
    Diff,
    DirectionalDerivative,
    Divergence,
    Gradient,
    Hessian,
    Jacobian,
    Laplacian,
    VectorLaplacian,
)


def _grid_2d(n=9, m=11, uniform=True):
    x = np.linspace(0, 1, n)
    y = np.linspace(-1, 1, m)
    if not uniform:
        x = x + 0.15 * x * (1 - x)
        y = y + 0.1 * (1 - y**2)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return x, y, X, Y


def _grid_kwargs(x, y, uniform):
    if uniform:
        return {"h": [x[1] - x[0], y[1] - y[0]]}
    return {"coords": [x, y]}


def _poly(X, Y, degree):
    """A polynomial of the given total degree and its derivatives."""
    a = degree // 2
    b = degree - a
    f = X**a * Y**b + X**degree - 0.5 * Y**degree
    fx = a * X ** max(a - 1, 0) * Y**b + degree * X ** (degree - 1)
    fy = b * X**a * Y ** max(b - 1, 0) - 0.5 * degree * Y ** (degree - 1)
    if a == 0:
        fx = degree * X ** (degree - 1)
    return f, fx, fy


# Hessian


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("acc", [2, 4, 6])
def test_hessian_is_exact_for_polynomials(acc, uniform):
    x, y, X, Y = _grid_2d(13, 15, uniform)
    kwargs = _grid_kwargs(x, y, uniform)
    for degree in range(2, acc + 1):
        a = degree // 2
        b = degree - a
        f = X**a * Y**b + X**degree
        fxx = a * (a - 1) * X ** max(a - 2, 0) * Y**b + degree * (degree - 1) * X ** (
            degree - 2
        )
        fyy = b * (b - 1) * X**a * Y ** max(b - 2, 0)
        fxy = a * b * X ** max(a - 1, 0) * Y ** max(b - 1, 0)
        H = Hessian(acc=acc, **kwargs)(f)
        assert H.shape == (2, 2) + f.shape
        scale = np.abs(f).max() + 1
        np.testing.assert_allclose(H[0, 0], fxx, atol=1e-8 * scale)
        np.testing.assert_allclose(H[1, 1], fyy, atol=1e-8 * scale)
        np.testing.assert_allclose(H[0, 1], fxy, atol=1e-8 * scale)
        np.testing.assert_array_equal(H[0, 1], H[1, 0])


def test_hessian_in_three_dimensions_and_periodic():
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    f = np.sin(X) * np.cos(Y) * np.sin(2 * Z)
    H = Hessian(h=[h, h, h], acc=6, periodic=True)(f)
    exact_xz = 2 * np.cos(X) * np.cos(Y) * np.cos(2 * Z)
    exact_zz = -4 * f
    np.testing.assert_allclose(H[0, 2], exact_xz, atol=1e-4)
    np.testing.assert_allclose(H[2, 2], exact_zz, atol=1e-4)
    # the trace is the Laplacian
    np.testing.assert_allclose(
        H[0, 0] + H[1, 1] + H[2, 2], Laplacian(h=[h, h, h], acc=6, periodic=True)(f)
    )


# Jacobian


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("acc", [2, 4])
def test_jacobian_is_exact_for_polynomials(acc, uniform):
    x, y, X, Y = _grid_2d(11, 13, uniform)
    kwargs = _grid_kwargs(x, y, uniform)
    for degree in range(1, acc + 1):
        f, fx, fy = _poly(X, Y, degree)
        g, gx, gy = _poly(Y, X, degree)  # the roles of x and y swapped
        J = Jacobian(acc=acc, **kwargs)([f, g, 3 * f])
        assert J.shape == (3, 2) + f.shape
        np.testing.assert_allclose(J[0, 0], fx, atol=1e-9)
        np.testing.assert_allclose(J[0, 1], fy, atol=1e-9)
        np.testing.assert_allclose(J[1, 0], gy, atol=1e-9)
        np.testing.assert_allclose(J[1, 1], gx, atol=1e-9)
        np.testing.assert_allclose(J[2], 3 * J[0], atol=1e-9)


def test_jacobian_rows_are_gradients_and_trace_is_divergence():
    x, y, X, Y = _grid_2d(15, 17)
    h = [x[1] - x[0], y[1] - y[0]]
    v = np.array([np.sin(X) * Y, np.exp(X - Y)])
    J = Jacobian(h=h, acc=4)(v)
    np.testing.assert_allclose(J[0], Gradient(h=h, acc=4)(v[0]))
    np.testing.assert_allclose(J[0, 0] + J[1, 1], Divergence(h=h, acc=4)(v))


# divergence of tensor fields


@pytest.mark.parametrize("acc", [2, 4])
def test_divergence_of_tensor_field(acc):
    x, y, X, Y = _grid_2d(11, 13)
    h = [x[1] - x[0], y[1] - y[0]]
    T = np.array([[X**2, X * Y], [Y**2, X + Y], [X * Y**2, X**2 * Y]])
    exact = np.array([2 * X + X, 0 * X + 1, Y**2 + X**2])
    result = Divergence(h=h, acc=acc)(T)
    assert result.shape == (3,) + X.shape
    np.testing.assert_allclose(result, exact, atol=1e-10)


def test_divergence_of_the_gradient_of_a_jacobian_is_vector_laplacian():
    x, y, X, Y = _grid_2d(15, 17)
    h = [x[1] - x[0], y[1] - y[0]]
    v = np.array([X**3 * Y, X * Y**2])
    via_tensor = Divergence(h=h, acc=4)(Jacobian(h=h, acc=4)(v))
    np.testing.assert_allclose(via_tensor, [6 * X * Y, 2 * X], atol=1e-9)


def test_divergence_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="tensor fields"):
        Divergence(h=[0.1, 0.1])(np.zeros((3, 4, 4)))


# vector Laplacian


@pytest.mark.parametrize("acc", [2, 4])
def test_vector_laplacian(acc):
    x, y, X, Y = _grid_2d(11, 13)
    h = [x[1] - x[0], y[1] - y[0]]
    v = [X**2 * Y, X * Y**3]
    result = VectorLaplacian(h=h, acc=acc)(v)
    np.testing.assert_allclose(result, [2 * Y, 6 * X * Y], atol=1e-9)
    # grad div - curl curl in 2D: the identity holds exactly for the
    # discrete operators in the interior with periodic grids
    mat = VectorLaplacian(h=h, acc=acc).matrix(X.shape)
    np.testing.assert_allclose(
        (mat @ np.ravel(v)).reshape(result.shape), result, atol=1e-9
    )
    assert VectorLaplacian(h=h).matrix(X.shape, components=3).shape == (
        3 * X.size,
        3 * X.size,
    )


def test_vector_laplacian_in_three_dimensions():
    x = np.linspace(0, 1, 9)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    v = np.array([X**2, Y * Z**2, X * Y * Z])
    result = VectorLaplacian(h=[h, h, h])(v)
    np.testing.assert_allclose(result, [2 + 0 * X, 2 * Y, 0 * X], atol=1e-10)
    with pytest.raises(ValueError, match="spatial axes"):
        VectorLaplacian(h=[h, h, h])(np.zeros((3, 4, 4)))
    with pytest.raises(ValueError, match="spatial axes"):
        Jacobian(h=[h, h, h])(np.zeros((3, 4, 4)))
    with pytest.raises(ValueError, match="scalar functions"):
        Hessian(h=[h, h, h])(np.zeros((4, 4)))
    with pytest.raises(TypeError, match="array"):
        Hessian(h=[h, h, h])("f")


# directional derivative


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("acc", [2, 4, 6])
def test_directional_derivative_is_exact_for_polynomials(acc, uniform):
    x, y, X, Y = _grid_2d(13, 15, uniform)
    kwargs = _grid_kwargs(x, y, uniform)
    n = np.array([3.0, -4.0]) / 5
    d = DirectionalDerivative([3, -4], acc=acc, **kwargs)
    for degree in range(1, acc + 1):
        f, fx, fy = _poly(X, Y, degree)
        np.testing.assert_allclose(d(f), n[0] * fx + n[1] * fy, atol=1e-9)


def test_directional_derivative_with_a_field_and_without_normalization():
    x, y, X, Y = _grid_2d(11, 13)
    h = [x[1] - x[0], y[1] - y[0]]
    f = X**2 + X * Y
    # the radial derivative r . grad f, not normalized
    d = DirectionalDerivative([X, Y], h=h, normalize=False)
    np.testing.assert_allclose(d(f), X * (2 * X + Y) + Y * X, atol=1e-10)
    # the direction as an array
    d = DirectionalDerivative(np.array([0.0, 2.0]), h=h)
    np.testing.assert_allclose(d(f), X, atol=1e-10)
    np.testing.assert_allclose(d.direction[1], 1.0)


def test_directional_derivative_is_an_operator():
    x, y, X, Y = _grid_2d(11, 13)
    h = [x[1] - x[0], y[1] - y[0]]
    d = DirectionalDerivative([1, 1], h=h, acc=4)
    f = np.sin(X) * np.cos(Y)
    np.testing.assert_allclose((d.matrix(f.shape) @ f.ravel()).reshape(f.shape), d(f))
    expected = (Diff(0, h[0], acc=4)(f) + Diff(1, h[1], acc=4)(f)) / np.sqrt(2)
    np.testing.assert_allclose(d(f), expected)
    # combines with other operators
    np.testing.assert_allclose((d + 2)(f), d(f) + 2 * f)
    assert "DirectionalDerivative" in str(d)


def test_directional_derivative_input_validation():
    with pytest.raises(ValueError, match="one component per axis"):
        DirectionalDerivative([1, 0, 0], h=[0.1, 0.1])
    with pytest.raises(ValueError, match="one component per axis"):
        DirectionalDerivative(1.0, h=[0.1])
    with pytest.raises(ValueError, match="zero"):
        DirectionalDerivative([0, 0], h=[0.1, 0.1])
    with pytest.raises(ValueError, match="not both"):
        DirectionalDerivative([1], h=[0.1], coords=[np.linspace(0, 1, 5)])
    with pytest.raises(ValueError, match="Specify one"):
        DirectionalDerivative([1])


# biharmonic operator


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("acc", [2, 4])
def test_biharmonic_is_exact_for_polynomials(acc, uniform):
    x, y, X, Y = _grid_2d(13, 15, uniform)
    kwargs = _grid_kwargs(x, y, uniform)
    B = Biharmonic(acc=acc, **kwargs)
    cases = [
        (X**4, 24 + 0 * X),
        (X**2 * Y**2, 8 + 0 * X),
        (X**4 * Y + Y**5 / 5, 24 * Y + 24 * Y),
        (X**3 * Y**2 + X * Y, 24 * X),
    ]
    for f, exact in cases:
        np.testing.assert_allclose(B(f), exact, atol=1e-6)


def test_biharmonic_is_the_laplacian_squared_in_the_interior():
    x = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = np.sin(X) * np.cos(2 * Y)
    B = Biharmonic(h=[h, h], acc=4, periodic=True)
    np.testing.assert_allclose(B(f), 25 * f, atol=0.05)
    np.testing.assert_allclose(B.matrix(f.shape) @ f.ravel(), B(f).ravel(), atol=1e-11)
    # order of accuracy
    errors = []
    for n in (16, 32):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        f = np.sin(X) * np.cos(2 * Y)
        B = Biharmonic(h=[x[1] - x[0]] * 2, acc=4, periodic=True)
        errors.append(np.abs(B(f) - 25 * f).max())
    assert np.log2(errors[0] / errors[1]) > 3.8
    assert "Biharmonic" in str(B)


def test_biharmonic_in_one_and_three_dimensions():
    x = np.linspace(0, 1, 15)
    h = x[1] - x[0]
    np.testing.assert_allclose(Biharmonic(h=h)(x**4), 24, atol=1e-6)
    np.testing.assert_allclose(Biharmonic(coords=[x], acc=4)(x**5), 120 * x, atol=1e-5)
    g = np.linspace(0, 1, 9)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    hg = g[1] - g[0]
    np.testing.assert_allclose(
        Biharmonic(h=[hg] * 3)(X**2 * Z**2 + Y**2 * Z**2), 16, atol=1e-7
    )
    g = np.linspace(0, 1, 11)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    B = Biharmonic(h=[g[1] - g[0]] * 3)
    B.set_accuracy(4)
    np.testing.assert_allclose(B(X**4 * Y), 24 * Y, atol=1e-6)
