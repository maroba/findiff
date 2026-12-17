import numpy as np
import pytest

from findiff import BoundaryConditions, EmbeddedDomain, Laplacian, TimeDependentPDE


def disk(X, Y):
    return X**2 + Y**2 - 1


def flower(X, Y):
    return np.hypot(X, Y) - (0.8 + 0.15 * np.cos(5 * np.arctan2(Y, X)))


def harmonic(X, Y):
    return np.exp(X) * np.sin(Y)


def grid(n, extent=1.2):
    x = np.linspace(-extent, extent, n)
    return [x, x], np.meshgrid(x, x, indexing="ij")


def test_quadratic_solution_is_exact():
    coords, (X, Y) = grid(49)
    domain = EmbeddedDomain(coords, disk, boundary=1)
    u = domain.solve(domain.laplacian(), 4)
    assert np.isnan(u[0, 0])
    np.testing.assert_allclose(
        u[domain.inside], (X**2 + Y**2)[domain.inside], atol=1e-12
    )


@pytest.mark.parametrize("shape", [disk, flower])
def test_poisson_is_of_second_order(shape):
    errors = []
    for n in (41, 81):
        coords, (X, Y) = grid(n, 1.1)
        domain = EmbeddedDomain(coords, shape, boundary=harmonic)
        u = domain.solve(domain.laplacian(), 0)
        errors.append(np.nanmax(np.abs(u - harmonic(X, Y))))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.3)


def test_level_set_as_array_is_second_order_too():
    errors = []
    for n in (41, 81):
        coords, (X, Y) = grid(n, 1.1)
        domain = EmbeddedDomain(coords, disk(X, Y), boundary=harmonic)
        u = domain.solve(domain.laplacian(), 0)
        errors.append(np.nanmax(np.abs(u - harmonic(X, Y))))
    assert np.log2(errors[0] / errors[1]) > 1.7


def test_eigenvalues_of_a_drum_are_of_second_order():
    lowest = 2.404825557695773**2  # first zero of J0, squared
    errors = []
    for n in (41, 81):
        coords, _ = grid(n, 1.1)
        domain = EmbeddedDomain(coords, disk)
        values, modes = (-domain.laplacian()).eigs(
            domain.shape, k=1, sigma=5, bc=domain.boundary_conditions()
        )
        errors.append(abs(values[0].real - lowest))
        assert np.all(modes[~domain.inside] == 0)
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.2)
    assert errors[1] < 2e-3


def test_crossings_are_found_exactly():
    coords, _ = grid(21)
    domain = EmbeddedDomain(coords, disk)
    x, y = domain.boundary_points()
    np.testing.assert_allclose(x**2 + y**2, 1, atol=1e-14)
    # every boundary point lies on a grid line
    on_x = np.isin(np.round(x, 12), np.round(coords[0], 12))
    on_y = np.isin(np.round(y, 12), np.round(coords[1], 12))
    assert np.all(on_x | on_y)


def test_first_and_second_derivatives_near_the_boundary():
    coords, (X, Y) = grid(41)
    domain = EmbeddedDomain(coords, disk, boundary=lambda X, Y: X**2 * Y)
    f = X**2 * Y
    d_dx = domain.diff(0)
    d2_dy2 = domain.diff(1, 2)
    inside = domain.inside
    # three-point formulas are exact for quadratics, with the boundary values
    np.testing.assert_allclose(
        (d_dx(f) + domain.boundary_terms(d_dx))[inside], (2 * X * Y)[inside], atol=1e-10
    )
    np.testing.assert_allclose(
        (d2_dy2(f) + domain.boundary_terms(d2_dy2))[inside], 0, atol=1e-9
    )
    # outside the domain the operators are zero
    assert np.all(d_dx(f)[~inside] == 0)


def test_operator_matches_matrix_and_combines():
    coords, (X, Y) = grid(31)
    domain = EmbeddedDomain(coords, flower, boundary=2.0)
    L = domain.laplacian() + 3 * domain.diff(0) - 4
    rng = np.random.default_rng(0)
    u = rng.normal(size=domain.shape)
    np.testing.assert_allclose(
        L.matrix(domain.shape) @ u.reshape(-1), L(u).reshape(-1), atol=1e-9
    )
    # boundary terms of a combination are the combination of the terms
    terms = domain.boundary_terms(L)
    expected = domain.boundary_terms(domain.laplacian()) + 3 * domain.boundary_terms(
        domain.diff(0)
    )
    np.testing.assert_allclose(terms[domain.inside], expected[domain.inside])
    # and they are only switched on inside boundary_terms
    np.testing.assert_allclose(L(np.zeros(domain.shape)), 0)


def test_helmholtz_and_three_dimensions():
    n = 21
    x = np.linspace(-1.2, 1.2, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def ball(X, Y, Z):
        return X**2 + Y**2 + Z**2 - 1

    exact = np.cos(X) * np.cosh(Y) * (1 + Z)

    def boundary(X, Y, Z):
        return np.cos(X) * np.cosh(Y) * (1 + Z)

    domain = EmbeddedDomain([x, x, x], ball, boundary=boundary)
    u = domain.solve(domain.laplacian() + 2, 2 * exact)
    assert np.nanmax(np.abs(u - exact)) < 2e-3


@pytest.mark.parametrize("level_set", ["callable", "array"])
def test_points_on_the_boundary_are_boundary_points(level_set):
    # (0.8, 0.6) lies on the unit circle up to roundoff: inside, it would
    # get coefficients of about 1e16 / h**2
    coords, (X, Y) = grid(97)
    phi = disk if level_set == "callable" else disk(X, Y)
    domain = EmbeddedDomain(coords, phi, boundary=harmonic)
    i, j = 80, 72
    assert disk(X[i, j], Y[i, j]) < 0 and abs(disk(X[i, j], Y[i, j])) < 1e-15
    assert not domain.inside[i, j] and domain.inside[i - 1, j]
    h = coords[0][1] - coords[0][0]
    L = domain.laplacian()
    assert abs(L.matrix(domain.shape)).max() < 1e7 / h**2
    u = domain.solve(L, 0)
    assert np.nanmax(np.abs(u - harmonic(X, Y))) < 2e-5
    # its neighbor uses it as a boundary point with the boundary value there
    x, y = domain.boundary_points()
    assert np.any((x == X[i, j]) & (y == Y[i, j]))


def test_heat_equation_with_boundary_source():
    # u_t = Laplace u with u = 1 on the boundary relaxes to 1
    coords, _ = grid(31)
    domain = EmbeddedDomain(coords, disk, boundary=1.0)
    L = domain.laplacian()
    t = np.linspace(0, 1.5, 31)
    u = TimeDependentPDE(
        L,
        np.zeros(domain.shape),
        domain.boundary_conditions(),
        t,
        source=domain.boundary_terms(L),
    ).solve(method="backward-euler")
    assert np.abs(u[domain.inside] - 1).max() < 1e-3


def test_far_from_the_boundary_it_is_the_standard_laplacian():
    coords, _ = grid(41)
    domain = EmbeddedDomain(coords, disk)
    h = coords[0][1] - coords[0][0]
    standard = Laplacian(h=[h, h]).matrix(domain.shape).toarray()
    embedded = domain.laplacian().matrix(domain.shape).toarray()
    center = np.ravel_multi_index((20, 20), domain.shape)
    np.testing.assert_allclose(embedded[center], standard[center])


def test_str_and_bc():
    coords, _ = grid(11)
    domain = EmbeddedDomain(coords, disk)
    assert str(domain.diff(1, 2)) == "d2/dx12[embedded]"
    assert str(domain.diff(0)) == "d/dx0[embedded]"
    bc = domain.boundary_conditions()
    assert isinstance(bc, BoundaryConditions)
    assert domain.diff(-1).axis == 1


def test_one_dimension():
    x = np.linspace(0, 1, 21)
    # the interval (0.13, 0.87): boundary points between grid points
    domain = EmbeddedDomain(
        x, lambda X: (X - 0.13) * (X - 0.87), boundary=lambda X: X**2
    )
    u = domain.solve(domain.diff(0, 2), 2)
    np.testing.assert_allclose(u[domain.inside], x[domain.inside] ** 2)


def test_errors():
    coords, (X, Y) = grid(11)
    with pytest.raises(TypeError, match="1D coordinate arrays"):
        EmbeddedDomain([coords[0], "y"], disk)
    with pytest.raises(ValueError, match="increasing"):
        EmbeddedDomain([coords[0], coords[1][::-1]], disk)
    with pytest.raises(ValueError, match="shape"):
        EmbeddedDomain(coords, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        EmbeddedDomain(coords, np.full((11, 11), np.nan))
    with pytest.raises(ValueError, match="No grid point"):
        EmbeddedDomain(coords, lambda X, Y: X**2 + 1)
    with pytest.raises(ValueError, match="edge of the grid along axis 0"):
        EmbeddedDomain(coords, lambda X, Y: Y**2 - 1)
    with pytest.raises(TypeError, match="number or a callable"):
        EmbeddedDomain(coords, disk, boundary="zero")
    domain = EmbeddedDomain(coords, disk)
    with pytest.raises(ValueError, match="2 axes"):
        domain.diff(2)
    with pytest.raises(TypeError, match="integer"):
        domain.diff(0.5)
    with pytest.raises(ValueError, match="order 1 and 2"):
        domain.diff(0, 3)
    with pytest.raises(ValueError, match="order 1 and 2"):
        domain.diff(0, True)
    with pytest.raises(ValueError, match="grid of shape"):
        domain.diff(0)(np.zeros((5, 5)))
    with pytest.raises(ValueError, match="grid of shape"):
        domain.diff(0).matrix(121)
    with pytest.raises(TypeError, match="grid of the domain"):
        domain.diff(0).set_grid({0: 1.0})
    np.testing.assert_allclose(domain.diff(0)(domain.diff(1), X * Y)[5, 5], 1)
