import numpy as np
import pytest

from findiff import (
    PDE,
    BoundaryConditions,
    CurvilinearGrid,
    Diff,
    GridSizeError,
    Interpolation,
    Laplacian,
)

TWO_PI = 2 * np.pi


def clustered(n, strength=0.5):
    """Points on [0, 2 pi) that cluster near pi."""
    xi = np.linspace(0, TWO_PI, n, endpoint=False)
    return xi + strength * np.sin(xi)


def periodic_function(x):
    return np.exp(np.sin(x))


def periodic_derivative(x, order):
    f = periodic_function(x)
    if order == 1:
        return np.cos(x) * f
    return (np.cos(x) ** 2 - np.sin(x)) * f


# --- periodic non-uniform grids -------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("acc", [2, 4, 6])
def test_periodic_nonuniform_order(order, acc):
    errors = []
    for n in (40, 80):
        x = clustered(n)
        d = Diff(0, x, acc=acc, period=TWO_PI) ** order
        f = periodic_function(x)
        errors.append(np.abs(d(f) - periodic_derivative(x, order)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(acc, abs=0.3)


def test_periodic_nonuniform_matches_uniform_on_uniform_points():
    n = 32
    x = np.linspace(0, TWO_PI, n, endpoint=False)
    f = periodic_function(x)
    uniform = Diff(0, x[1], periodic=True, acc=4)
    nonuniform = Diff(0, x, periodic=True, period=TWO_PI, acc=4)
    np.testing.assert_allclose(nonuniform(f), uniform(f), atol=1e-12)


def test_periodic_nonuniform_matrix_and_2d():
    x = clustered(24)
    y = np.linspace(0, 1, 7)
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = periodic_function(X) * Y
    d = Diff(0, x, period=TWO_PI, acc=4)
    np.testing.assert_allclose(
        d.matrix(f.shape) @ f.reshape(-1), d(f).reshape(-1), atol=1e-12
    )
    # wraps around: the first row reaches the last points
    row = d.matrix(x.shape).toarray()[0]
    assert row[-1] != 0 and row[-2] != 0


def test_periodic_nonuniform_shifted_coordinates():
    # the grid does not have to start at 0
    x = clustered(40) + 10.0
    f = periodic_function(x)
    d = Diff(0, x, period=TWO_PI, acc=4)
    assert np.abs(d(f) - periodic_derivative(x, 1)).max() < 1e-3


def test_periodic_nonuniform_poisson():
    # u'' - u = f with a periodic solution
    errors = []
    for n in (32, 64):
        x = clustered(n, 0.6)
        u = periodic_function(x)
        f = periodic_derivative(x, 2) - u
        L = Diff(0, x, period=TWO_PI, acc=4) ** 2 - 1
        solution = PDE(L, f, BoundaryConditions(x.shape)).solve()
        errors.append(np.abs(solution - u).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.3)


def test_periodic_nonuniform_with_other_operators():
    n = 48
    x = clustered(n)
    f = periodic_function(x)
    mid = 0.5 * (x + np.append(x[1:], x[0] + TWO_PI))
    to_mid = Diff(0, x, period=TWO_PI, acc=4, to="midpoints")
    assert to_mid(f).shape == (n,)
    assert np.abs(to_mid(f) - periodic_derivative(mid, 1)).max() < 1e-3
    to_nodes = Diff(0, x, period=TWO_PI, acc=4, to="nodes")
    g = periodic_function(mid)
    assert np.abs(to_nodes(g) - periodic_derivative(x, 1)).max() < 1e-3
    interp = Interpolation(0, x, period=TWO_PI, acc=4)
    assert np.abs(interp(f) - g).max() < 1e-3
    upwind = Diff(0, x, period=TWO_PI, acc=3, upwind=1)
    assert np.abs(upwind(f) - periodic_derivative(x, 1)).max() < 1e-2
    laplace = Laplacian(coords=[x], period=TWO_PI, acc=4)
    assert np.abs(laplace(f) - periodic_derivative(x, 2)).max() < 1e-2


def test_periodic_nonuniform_set_grid():
    x = clustered(40)
    f = periodic_function(x)
    d = Diff(0, acc=4)
    d.set_grid({0: {"coords": x, "period": TWO_PI}})
    expected = Diff(0, x, period=TWO_PI, acc=4)(f)
    np.testing.assert_allclose(d(f), expected)
    # products of operators with the same periodic grid keep it
    d2 = Diff(0, x, period=TWO_PI, acc=4) * Diff(0, x, period=TWO_PI, acc=4)
    np.testing.assert_allclose(d2(f), (Diff(0, x, period=TWO_PI, acc=4) ** 2)(f))
    other = Diff(0, x, period=4 * np.pi, acc=4) * Diff(0, x, period=TWO_PI, acc=4)
    assert np.abs(other(f) - d2(f)).max() > 1e-6


def test_periodic_nonuniform_errors():
    x = clustered(20)
    with pytest.raises(ValueError, match="needs its period"):
        Diff(0, x, periodic=True)
    with pytest.raises(ValueError, match="larger than the distance"):
        Diff(0, x, period=1.0)
    with pytest.raises(ValueError, match="increasing"):
        Diff(0, x[::-1], period=TWO_PI)
    with pytest.raises(TypeError, match="must be a number"):
        Diff(0, x, period="2pi")
    with pytest.raises(TypeError, match="must be a number"):
        Diff(0, x, period=True)
    with pytest.raises(ValueError, match="only needed for the coordinates"):
        Diff(0, 0.1, period=TWO_PI)
    with pytest.raises(ValueError, match="only needed for the coordinates"):
        Interpolation(0, period=TWO_PI)
    with pytest.raises(NotImplementedError, match="Compact schemes"):
        Diff(0, x, period=TWO_PI, compact=3, acc=4)(periodic_function(x))
    with pytest.raises(GridSizeError, match="needs at least 6"):
        Diff(0, x[:5], period=TWO_PI, acc=4) ** 2
        (Diff(0, x[:5], period=TWO_PI, acc=4) ** 2)(np.zeros(5))
    with pytest.raises(ValueError, match="coordinates of that axis have 20"):
        Diff(0, x, period=TWO_PI)(np.zeros(19))
    with pytest.raises(ValueError, match="coordinates of that axis have 20"):
        Diff(0, x, period=TWO_PI, upwind=1, acc=1)(np.zeros(19))


# --- curvilinear grids ------------------------------------------------------


def annulus(n, acc):
    r = np.linspace(1, 2, n)
    phi = np.linspace(0, TWO_PI, 2 * (n - 1), endpoint=False)
    R, Phi = np.meshgrid(r, phi, indexing="ij")
    return CurvilinearGrid(
        [R * np.cos(Phi), R * np.sin(Phi)], acc=acc, periodic=[False, True]
    )


def wavy(n, acc):
    xi = np.linspace(0, 1, n)
    XI, ETA = np.meshgrid(xi, xi, indexing="ij")
    X = XI + 0.1 * np.sin(np.pi * ETA)
    Y = ETA + 0.1 * np.sin(np.pi * XI) * XI
    return CurvilinearGrid([X, Y], h=[xi[1], xi[1]], acc=acc)


def test_annulus_metric():
    grid = annulus(21, 4)
    X, Y = grid.coords
    R = np.hypot(X, Y)
    dphi = TWO_PI / 40
    # dx/dr = cos phi, ... : the Jacobian determinant is r * dr * dphi
    np.testing.assert_allclose(grid.jacobian, R * 0.05 * dphi, rtol=1e-4)
    assert grid.jacobian_matrix.shape == (21, 40, 2, 2)
    assert grid.metric.shape == (21, 40, 2, 2)


@pytest.mark.parametrize("make", [annulus, wavy])
@pytest.mark.parametrize("acc", [2, 4])
def test_first_derivatives(make, acc):
    errors = []
    for n in (21, 41):
        grid = make(n, acc)
        X, Y = grid.coords
        f = np.sin(X) * np.exp(Y)
        error_x = np.abs(grid.diff(0)(f) - np.cos(X) * np.exp(Y)).max()
        error_y = np.abs(grid.diff(1)(f) - f).max()
        errors.append(max(error_x, error_y))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(acc, abs=0.35)


@pytest.mark.parametrize("make", [annulus, wavy])
@pytest.mark.parametrize("acc", [2, 4])
def test_poisson_on_curvilinear_grid(make, acc):
    errors = []
    for n in (41, 81):
        grid = make(n, acc)
        X, Y = grid.coords
        u = X**2 * Y + np.exp(0.5 * X) * np.cos(Y)
        f = 2 * Y - 0.75 * np.exp(0.5 * X) * np.cos(Y)
        bc = BoundaryConditions(u.shape)
        bc[0, :] = u[0, :]
        bc[-1, :] = u[-1, :]
        if not grid.periodic[1]:
            bc[:, 0] = u[:, 0]
            bc[:, -1] = u[:, -1]
        solution = PDE(grid.laplacian(), f, bc).solve()
        errors.append(np.abs(solution - u).max())
    # at least of order acc (the wavy grid converges faster at first)
    assert np.log2(errors[0] / errors[1]) > acc - 0.3


def test_laplacian_stencil_is_compact_for_acc_2():
    grid = wavy(9, 2)
    row = grid.laplacian().matrix(grid.shape).toarray()[4 * 9 + 4].reshape(9, 9)
    assert np.count_nonzero(np.abs(row) > 1e-12) == 9
    np.testing.assert_array_equal(np.nonzero(row)[0], np.repeat([3, 4, 5], 3))


def test_cartesian_grid_gives_standard_operators():
    x = np.linspace(0, 1, 11)
    y = np.linspace(0, 2, 21)
    X, Y = np.meshgrid(x, y, indexing="ij")
    grid = CurvilinearGrid([X, Y], acc=2)
    f = np.sin(X) * np.cos(Y)
    standard = Laplacian(h=[x[1], y[1]])
    np.testing.assert_allclose(
        grid.laplacian()(f)[1:-1, 1:-1], standard(f)[1:-1, 1:-1], atol=1e-10
    )


def test_gradient_and_divergence():
    grid = annulus(41, 4)
    X, Y = grid.coords
    f = X**2 * Y
    gradient = grid.gradient(f)
    assert gradient.shape == (2,) + grid.shape
    np.testing.assert_allclose(gradient[0], 2 * X * Y, atol=1e-3)
    np.testing.assert_allclose(gradient[1], X**2, atol=1e-3)
    divergence = grid.divergence([X**2 * Y, Y**3])
    assert np.abs(divergence - (2 * X * Y + 3 * Y**2)).max() < 2e-3


def test_three_dimensions():
    n = 11
    xi = np.linspace(0, 1, n)
    A, B, C = np.meshgrid(xi, xi, xi, indexing="ij")
    X = A + 0.1 * B * C
    Y = B + 0.1 * np.sin(A)
    Z = C
    grid = CurvilinearGrid([X, Y, Z], acc=4)
    f = X * Y * Z + X**2
    np.testing.assert_allclose(grid.diff(0)(f), Y * Z + 2 * X, atol=1e-4)
    np.testing.assert_allclose(grid.diff(2)(f), X * Y, atol=1e-4)
    inner = (slice(2, -2),) * 3
    np.testing.assert_allclose(grid.laplacian()(f)[inner], 2, atol=1e-3)


def test_curvilinear_errors():
    x = np.linspace(0, 1, 6)
    X, Y = np.meshgrid(x, x, indexing="ij")
    with pytest.raises(TypeError, match="list of arrays"):
        CurvilinearGrid([X, "y"])
    with pytest.raises(ValueError, match="same shape"):
        CurvilinearGrid([X, Y[:-1]])
    with pytest.raises(ValueError, match="same shape"):
        CurvilinearGrid([])
    with pytest.raises(ValueError, match="2 axes"):
        CurvilinearGrid([X[0], Y[0]])
    with pytest.raises(ValueError, match="positive numbers"):
        CurvilinearGrid([X, Y], h=0)
    with pytest.raises(ValueError, match="one entry for each"):
        CurvilinearGrid([X, Y], h=[1.0])
    with pytest.raises(TypeError, match="True or False"):
        CurvilinearGrid([X, Y], periodic=[1, 0])
    with pytest.raises(ValueError, match="singular"):
        CurvilinearGrid([X, X])
    with pytest.raises(ValueError, match="folds"):
        CurvilinearGrid([X, (Y - 0.5) ** 2 + 0.01 * Y])
    grid = CurvilinearGrid([X, Y])
    with pytest.raises(ValueError, match="2 coordinates"):
        grid.diff(2)
    with pytest.raises(TypeError, match="integer"):
        grid.diff(0.0)
    with pytest.raises(ValueError, match="grid has shape"):
        grid.gradient(np.zeros((5, 6)))
    with pytest.raises(ValueError, match="2 components"):
        grid.divergence([X])
    with pytest.raises(ValueError, match="grid has shape"):
        grid.divergence([X, np.zeros(3)])
