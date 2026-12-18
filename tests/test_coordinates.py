import numpy as np
import pytest

from findiff import (
    PDE,
    BoundaryConditions,
    CurvilinearGrid,
    CylindricalGrid,
    Diff,
    GridOperator,
    PolarGrid,
    SphericalGrid,
)
from findiff.grids import chebyshev_nodes, geometric, tanh_stretched, transfinite

J01_SQUARED = 2.404825557695773**2


def orders(errors, sizes):
    errors, sizes = np.asarray(errors), np.asarray(sizes, dtype=float)
    return np.log(errors[:-1] / errors[1:]) / np.log(sizes[1:] / sizes[:-1])


def polar_basis(grid):
    P = grid.Phi
    return [np.array([np.cos(P), np.sin(P)]), np.array([-np.sin(P), np.cos(P)])]


def cylindrical_basis(grid):
    P = grid.Phi
    zero, one = np.zeros_like(P), np.ones_like(P)
    return [
        np.array([np.cos(P), np.sin(P), zero]),
        np.array([-np.sin(P), np.cos(P), zero]),
        np.array([zero, zero, one]),
    ]


def spherical_basis(grid):
    T, P = grid.Theta, grid.Phi
    return [
        np.array([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)]),
        np.array([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T)]),
        np.array([-np.sin(P), np.cos(P), np.zeros_like(P)]),
    ]


def project(vector, basis):
    return np.array([(vector * e).sum(axis=0) for e in basis])


# --- polar coordinates -------------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4])
def test_polar_laplacian_through_the_origin(acc):
    errors = []
    sizes = (16, 32, 64)
    for n in sizes:
        grid = PolarGrid.disk(1.0, n, 2 * n, acc=acc)
        X, Y = grid.X, grid.Y
        f = np.exp(X) * np.cos(2 * Y) + X**3 * Y
        exact = -3 * np.exp(X) * np.cos(2 * Y) + 6 * X * Y
        errors.append(np.abs(grid.laplacian()(f) - exact).max())
    assert np.all(orders(errors, sizes) > acc - 0.3)


@pytest.mark.parametrize("acc", [2, 4])
def test_polar_laplacian_on_an_annulus(acc):
    errors = []
    sizes = (16, 32, 64)
    for n in sizes:
        grid = PolarGrid(np.linspace(0.5, 1.5, n + 1), 2 * n, acc=acc)
        f = np.exp(grid.X) * np.sin(grid.Y)
        errors.append(np.abs(grid.laplacian()(f)).max())
    assert np.all(orders(errors, sizes) > acc - 0.3)


@pytest.mark.parametrize("acc, expected", [(2, 2), (4, 4)])
def test_eigenvalues_of_the_circular_membrane(acc, expected):
    errors = []
    sizes = (10, 20, 40)
    for n in sizes:
        grid = PolarGrid.disk(1.0, n, 2 * n, acc=acc)
        bc = BoundaryConditions(grid.shape)
        bc[-1, :] = 0
        values, _ = grid.laplacian().eigs(grid.shape, k=3, sigma=0, bc=bc)
        smallest = np.sort(-values.real)[0]
        errors.append(abs(smallest - J01_SQUARED))
    assert errors[-1] < (2.5e-3 if acc == 2 else 2e-6)
    assert orders(errors, sizes)[-1] > expected - 0.4


@pytest.mark.parametrize("acc", [2, 4])
def test_polar_vector_operators(acc):
    sizes = (16, 32)
    errors = {"gradient": [], "divergence": [], "curl": []}
    for n in sizes:
        grid = PolarGrid.disk(1.0, n, 2 * n, acc=acc)
        X, Y = grid.X, grid.Y
        basis = polar_basis(grid)
        f = np.exp(X) * np.sin(Y)
        gradient = np.array([np.exp(X) * np.sin(Y), np.exp(X) * np.cos(Y)])
        errors["gradient"].append(
            np.abs(grid.gradient(f) - project(gradient, basis)).max()
        )
        F = project(np.array([X * Y**2, np.sin(X)]), basis)
        errors["divergence"].append(np.abs(grid.divergence(F) - Y**2).max())
        errors["curl"].append(np.abs(grid.curl(F) - (np.cos(X) - 2 * X * Y)).max())
    for name, values in errors.items():
        assert orders(values, sizes)[0] > acc - 0.3, name


def test_polar_solution_of_the_poisson_equation():
    errors = []
    sizes = (16, 32)
    for n in sizes:
        grid = PolarGrid.disk(1.0, n, 2 * n, acc=4)
        X, Y = grid.X, grid.Y
        exact = np.exp(X) * np.cos(2 * Y) + X**3 * Y
        rhs = -3 * np.exp(X) * np.cos(2 * Y) + 6 * X * Y
        bc = BoundaryConditions(grid.shape)
        bc[-1, :] = exact[-1]
        u = PDE(grid.laplacian(), rhs, bc).solve()
        errors.append(np.abs(u - exact).max())
    assert orders(errors, sizes)[0] > 3.7


def test_polar_grid_coordinates():
    grid = PolarGrid.disk(2.0, 4, 8)
    assert grid.shape == (4, 8)
    np.testing.assert_allclose(grid.r, [2 / 7, 6 / 7, 10 / 7, 2.0])
    np.testing.assert_allclose(grid.phi, np.arange(8) * np.pi / 4)
    np.testing.assert_allclose(grid.X**2 + grid.Y**2, grid.R**2)
    assert grid.origin and grid.acc == 2
    assert "PolarGrid" in repr(grid)


def test_derivatives_by_name_and_index():
    grid = PolarGrid(np.linspace(1, 2, 21), 40, acc=4)
    f = grid.R**3 * np.sin(2 * grid.Phi)
    np.testing.assert_allclose(
        grid.diff("r")(f), 3 * grid.R**2 * np.sin(2 * grid.Phi), atol=1e-6
    )
    np.testing.assert_allclose(grid.diff(0)(f), grid.diff("r")(f))
    np.testing.assert_allclose(
        grid.diff("phi", 2)(f), -4 * f, atol=1e-2 * np.abs(f).max()
    )
    assert str(grid.diff("phi", 2)) == "d^2/dphi^2"
    assert str(grid.diff("r")) == "d/dr"


# --- cylindrical coordinates -------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4])
def test_cylindrical_operators(acc):
    sizes = (8, 16)
    errors = {"laplacian": [], "gradient": [], "divergence": [], "curl": []}
    for n in sizes:
        grid = CylindricalGrid.cylinder(1.0, n, 2 * n, np.linspace(0, 1, n + 1), acc)
        X, Y, Z = grid.X, grid.Y, grid.Z
        basis = cylindrical_basis(grid)
        f = np.exp(X) * np.sin(Y) * np.cos(Z) + X * Y * Z**2
        laplacian = -np.exp(X) * np.sin(Y) * np.cos(Z) + 2 * X * Y
        errors["laplacian"].append(np.abs(grid.laplacian()(f) - laplacian).max())
        f = X**2 * Y + np.sin(Z)
        gradient = np.array([2 * X * Y, X**2, np.cos(Z)])
        errors["gradient"].append(
            np.abs(grid.gradient(f) - project(gradient, basis)).max()
        )
        F = project(np.array([Y * Z, X**2, np.sin(X) * Z]), basis)
        errors["divergence"].append(np.abs(grid.divergence(F) - np.sin(X)).max())
        curl = np.array([0 * X, Y - np.cos(X) * Z, 2 * X - Z])
        errors["curl"].append(np.abs(grid.curl(F) - project(curl, basis)).max())
    for name, values in errors.items():
        assert orders(values, sizes)[0] > acc - 0.4, name


def test_cylindrical_grid_on_a_shell_with_non_uniform_z():
    z = np.linspace(0, 1, 21) ** 1.5
    grid = CylindricalGrid(np.linspace(1, 2, 21), 32, z, acc=4)
    assert grid.shape == (21, 32, 21) and not grid.origin
    f = grid.R**2 * np.cos(grid.Phi) * grid.Z
    gradient = grid.gradient(f)
    np.testing.assert_allclose(gradient[2], grid.R**2 * np.cos(grid.Phi), atol=1e-6)
    assert "CylindricalGrid" in repr(grid)


# --- spherical coordinates ---------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize(
    "harmonic, degree",
    [
        (lambda T, P: np.sin(T) * np.cos(T) * np.cos(P), 2),
        (lambda T, P: np.sin(T) ** 2 * np.cos(T) * np.cos(2 * P), 3),
        (lambda T, P: 3 * np.cos(T) ** 2 - 1, 2),
    ],
)
def test_spherical_harmonics_are_eigenfunctions(acc, harmonic, degree):
    errors, away = [], []
    sizes = (16, 32, 64)
    for n in sizes:
        grid = SphericalGrid(np.linspace(1, 2, 9), n, 2 * n, acc=acc)
        Y = harmonic(grid.Theta, grid.Phi)
        residual = grid.laplacian()(Y) + degree * (degree + 1) * Y / grid.R**2
        errors.append(np.abs(residual).max())
        middle = (grid.Theta > np.pi / 6) & (grid.Theta < 5 * np.pi / 6)
        away.append(np.abs(residual[middle]).max())
    # one order less in the rings next to the poles, as next to the origin
    assert orders(errors, sizes)[-1] > acc - 1.3
    assert orders(away, sizes)[-1] > acc - 0.4


def test_eigenvalues_of_a_ball_have_the_multiplicities_of_spherical_harmonics():
    from scipy.optimize import brentq
    from scipy.special import spherical_jn

    # (j_l,1)^2, the first zero of the spherical Bessel function j_l
    exact = [
        brentq(lambda x, degree=degree: spherical_jn(degree, x), a, b) ** 2
        for degree, a, b in ((0, 3, 3.5), (1, 4, 5), (2, 5, 6.5))
    ]
    errors = []
    sizes = (8, 12)
    for n in sizes:
        grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=2)
        bc = BoundaryConditions(grid.shape)
        bc[-1, :, :] = 0
        values, _ = grid.laplacian().eigs(grid.shape, k=9, sigma=0, bc=bc)
        values = np.sort(-values.real)
        groups = [values[:1], values[1:4], values[4:9]]  # 2l + 1 each
        for group, value in zip(groups, exact):
            assert np.ptp(group) < 0.05 * value
        errors.append([abs(g.mean() - v) for g, v in zip(groups, exact)])
    errors = np.array(errors)
    assert np.all(errors[1] < errors[0])
    assert orders(errors[:, 0], sizes)[0] > 1.6


@pytest.mark.parametrize("acc", [2, 4])
def test_spherical_vector_operators_through_the_origin(acc):
    sizes = (8, 16)
    errors = {"gradient": [], "divergence": [], "curl": []}
    for n in sizes:
        grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=acc)
        X, Y, Z = grid.X, grid.Y, grid.Z
        basis = spherical_basis(grid)
        f = X**2 * Y + np.sin(Z)
        gradient = np.array([2 * X * Y, X**2, np.cos(Z)])
        errors["gradient"].append(
            np.abs(grid.gradient(f) - project(gradient, basis)).max()
        )
        F = project(np.array([Y * Z, X**2, np.sin(X) * Z]), basis)
        errors["divergence"].append(np.abs(grid.divergence(F) - np.sin(X)).max())
        curl = np.array([0 * X, Y - np.cos(X) * Z, 2 * X - Z])
        errors["curl"].append(np.abs(grid.curl(F) - project(curl, basis)).max())
    for name, values in errors.items():
        assert orders(values, sizes)[0] > acc - 0.5, name


@pytest.mark.parametrize("acc, expected", [(2, 2), (4, 4)])
def test_poisson_equation_in_a_ball(acc, expected):
    errors = []
    sizes = (8, 12)
    for n in sizes:
        grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=acc)
        X, Y, Z = grid.X, grid.Y, grid.Z
        exact = np.exp(X) * np.sin(Y) * np.cos(Z) + X * Y * Z**2
        rhs = -np.exp(X) * np.sin(Y) * np.cos(Z) + 2 * X * Y
        bc = BoundaryConditions(grid.shape)
        bc[-1, :, :] = exact[-1]
        u = PDE(grid.laplacian(), rhs, bc).solve()
        errors.append(np.abs(u - exact).max())
    assert orders(errors, sizes)[0] > expected - 0.5


def test_spherical_grid_coordinates():
    grid = SphericalGrid(np.linspace(1, 2, 3), 4, 8)
    assert grid.shape == (3, 4, 8)
    np.testing.assert_allclose(grid.theta, (np.arange(4) + 0.5) * np.pi / 4)
    np.testing.assert_allclose(grid.X**2 + grid.Y**2 + grid.Z**2, grid.R**2)
    assert "SphericalGrid" in repr(grid)


# --- operators ---------------------------------------------------------------


def test_grid_operators_combine():
    grid = PolarGrid.disk(1.0, 8, 16)
    f = grid.X**2 + grid.Y
    L = grid.laplacian()

    def close(a, b):
        np.testing.assert_allclose(a, b, atol=1e-10 * np.abs(b).max())

    d_r = grid.diff("r")
    close((L + d_r)(f), L(f) + d_r(f))
    close((L - d_r)(f), L(f) - d_r(f))
    close((L + 2)(f), L(f) + 2 * f)
    close((2 + L)(f), L(f) + 2 * f)
    close((L - 2)(f), L(f) - 2 * f)
    close((2 - L)(f), 2 * f - L(f))
    close((-L)(f), -L(f))
    close((3 * L)(f), 3 * L(f))
    close((grid.R * d_r)(f), grid.R * d_r(f))
    close((d_r * d_r)(f), d_r(d_r(f)))
    close((L + Diff(1, 0.1))(f), L(f) + Diff(1, 0.1)(f))
    assert isinstance(L + d_r, GridOperator)
    assert L.matrix(grid.shape).shape == (128, 128)
    assert "laplacian" in str(L)


def test_grid_operator_errors():
    grid = PolarGrid.disk(1.0, 8, 16)
    L = grid.laplacian()
    with pytest.raises(ValueError, match="shape"):
        L(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="shape"):
        L.matrix((8, 8))
    with pytest.raises(ValueError, match="shape"):
        L + PolarGrid.disk(1.0, 6, 16).laplacian()
    with pytest.raises(TypeError, match="grid"):
        L.set_grid({0: 0.1})
    with pytest.raises(NotImplementedError, match="acc"):
        L.set_accuracy(4)


def test_operators_apply_to_expressions():
    grid = PolarGrid.disk(1.0, 8, 16)
    f = grid.X**2
    d_r = grid.diff("r")
    np.testing.assert_allclose(d_r(d_r, f), d_r(d_r(f)))


@pytest.mark.parametrize(
    "make, error, match",
    [
        (lambda: PolarGrid([0.0, 1.0], 8), ValueError, "positive"),
        (lambda: PolarGrid([1.0, 0.5], 8), ValueError, "increasing"),
        (lambda: PolarGrid([1.0], 8), ValueError, "two radii"),
        (lambda: PolarGrid("abc", 8), TypeError, "radii"),
        (lambda: PolarGrid([0.5, 1.5], 7, origin=True), ValueError, "even"),
        (lambda: PolarGrid([0.5, 1.5], 2), ValueError, "n_phi"),
        (lambda: PolarGrid([0.5, 1.5], 8.0), TypeError, "n_phi"),
        (lambda: PolarGrid([0.5, 1.5], 8, acc=3), ValueError, "acc"),
        (lambda: PolarGrid([0.5, 1.5], 8, acc=2.0), TypeError, "acc"),
        (lambda: PolarGrid([0.5, 1.5], 8, origin="yes"), TypeError, "origin"),
        (lambda: PolarGrid.disk(-1.0, 8, 8), ValueError, "radius"),
        (lambda: SphericalGrid([1, 2], 4, 7), ValueError, "even"),
        (lambda: SphericalGrid([1, 2], 1, 8), ValueError, "n_theta"),
        (lambda: CylindricalGrid([1, 2], 8, [1, 0]), ValueError, "z"),
        (lambda: CylindricalGrid([1, 2], 8, "abc"), TypeError, "z"),
    ],
)
def test_invalid_grids(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_invalid_fields():
    grid = PolarGrid.disk(1.0, 8, 16)
    with pytest.raises(ValueError, match="shape"):
        grid.gradient(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="2 components"):
        grid.divergence([grid.X])
    with pytest.raises(ValueError, match="shape"):
        grid.curl([grid.X, np.zeros(3)])
    with pytest.raises(ValueError, match="Unknown coordinate"):
        grid.diff("z")
    with pytest.raises(ValueError, match="2 axes"):
        grid.diff(2)
    with pytest.raises(TypeError, match="coordinate"):
        grid.diff(1.0)
    with pytest.raises(ValueError, match="order"):
        grid.diff("r", 0)


# --- curvilinear grids -------------------------------------------------------


def test_curl_on_a_curvilinear_grid_in_2d():
    r = np.linspace(1, 2, 41)
    phi = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    R, Phi = np.meshgrid(r, phi, indexing="ij")
    grid = CurvilinearGrid(
        [R * np.cos(Phi), R * np.sin(Phi)], acc=4, periodic=[False, True]
    )
    X, Y = grid.coords
    curl = grid.curl([-Y * X**2, X * Y**2])
    np.testing.assert_allclose(curl, Y**2 + X**2, atol=1e-3)


def test_curl_on_a_curvilinear_grid_in_3d():
    xi = np.linspace(0, 1, 21)
    A, B, C = np.meshgrid(xi, xi, xi, indexing="ij")
    X, Y, Z = A + 0.1 * B**2, B + 0.1 * C, C + 0.05 * A**2
    grid = CurvilinearGrid([X, Y, Z], acc=4)
    curl = grid.curl([Y * Z, X**2, np.sin(X) * Z])
    np.testing.assert_allclose(curl[0], 0 * X, atol=1e-5)
    np.testing.assert_allclose(curl[1], Y - np.cos(X) * Z, atol=1e-5)
    np.testing.assert_allclose(curl[2], 2 * X - Z, atol=1e-5)


def test_curl_errors_on_a_curvilinear_grid():
    x = np.linspace(0, 1, 11)
    with pytest.raises(ValueError, match="2 and 3"):
        CurvilinearGrid([x]).curl([x])
    X, Y = np.meshgrid(x, x, indexing="ij")
    grid = CurvilinearGrid([X, Y])
    with pytest.raises(ValueError, match="2 components"):
        grid.curl([X])
    with pytest.raises(ValueError, match="shape"):
        grid.curl([X, x])


# --- grid generation ---------------------------------------------------------


@pytest.mark.parametrize("cluster", ["both", "start", "end"])
def test_tanh_stretched(cluster):
    x = tanh_stretched(-1, 2, 41, strength=3, cluster=cluster)
    assert x[0] == -1 and x[-1] == 2 and np.all(np.diff(x) > 0)
    steps = np.diff(x)
    if cluster in ("both", "start"):
        assert steps[0] < steps[20] / 4
    if cluster in ("both", "end"):
        assert steps[-1] < steps[20] / 4
    if cluster == "both":
        np.testing.assert_allclose(steps, steps[::-1], rtol=1e-12)


def test_derivatives_keep_their_order_on_stretched_grids():
    errors = []
    sizes = (41, 81, 161)
    for n in sizes:
        x = tanh_stretched(0, 1, n, strength=3)
        errors.append(
            np.abs(Diff(0, x, acc=4)(np.sin(5 * x)) - 5 * np.cos(5 * x)).max()
        )
    assert np.all(orders(errors, np.array(sizes) - 1) > 3.7)


def test_chebyshev_nodes():
    x = chebyshev_nodes(0, 2, 9)
    np.testing.assert_allclose(x, 1 - np.cos(np.pi * np.arange(9) / 8), atol=1e-15)
    assert x[0] == 0 and x[-1] == 2 and x[4] == 1
    assert np.all(np.diff(x) > 0)


def test_geometric():
    x = geometric(0, 1, 6, ratio=1.5)
    steps = np.diff(x)
    np.testing.assert_allclose(steps[1:] / steps[:-1], 1.5)
    assert x[0] == 0 and x[-1] == 1
    np.testing.assert_allclose(geometric(0, 1, 5, ratio=1), np.linspace(0, 1, 5))
    shrinking = np.diff(geometric(0, 1, 6, ratio=0.5))
    assert shrinking[-1] < shrinking[0]


def test_transfinite_reproduces_the_boundary_and_an_annulus():
    t = np.linspace(0, np.pi / 2, 9)
    r = np.linspace(1, 2, 5)
    inner = np.stack([np.cos(t), np.sin(t)], axis=1)
    outer = 2 * inner
    X, Y = transfinite(
        np.stack([r, 0 * r], axis=1),
        np.stack([0 * r, r], axis=1),
        inner,
        outer,
    )
    assert X.shape == (9, 5)
    np.testing.assert_allclose(X[:, 0], np.cos(t), atol=1e-14)
    np.testing.assert_allclose(Y[:, -1], 2 * np.sin(t), atol=1e-14)
    np.testing.assert_allclose(X[0], r)
    # a bilinear map is reproduced everywhere
    s = np.linspace(0, 1, 4)
    u = np.linspace(0, 1, 3)
    corner = lambda a, b: np.array([1 + a + 0.5 * a * b, b + 0.2 * a])  # noqa: E731
    X, Y = transfinite(
        np.array([corner(0, b) for b in u]),
        np.array([corner(1, b) for b in u]),
        np.array([corner(a, 0) for a in s]),
        np.array([corner(a, 1) for a in s]),
    )
    S, U = np.meshgrid(s, u, indexing="ij")
    np.testing.assert_allclose(X, 1 + S + 0.5 * S * U)
    np.testing.assert_allclose(Y, U + 0.2 * S)
    grid = CurvilinearGrid([X, Y])
    assert grid.shape == (4, 3)


@pytest.mark.parametrize(
    "call, error, match",
    [
        (lambda: tanh_stretched(1, 0, 5), ValueError, "larger"),
        (lambda: tanh_stretched(0, 1, 1), ValueError, "at least 2"),
        (lambda: tanh_stretched(0, 1, 5.0), TypeError, "integer"),
        (lambda: tanh_stretched(0, 1, 5, strength=0), ValueError, "strength"),
        (lambda: tanh_stretched(0, 1, 5, cluster="middle"), ValueError, "cluster"),
        (lambda: tanh_stretched([0], 1, 5), TypeError, "numbers"),
        (lambda: geometric(0, 1, 5, ratio=-1), ValueError, "ratio"),
        (lambda: chebyshev_nodes(0, np.inf, 5), ValueError, "larger"),
        (
            lambda: transfinite(
                [[0, 0], [0, 1]], [[1, 0], [1, 1]], [[0, 0], [1, 0]], [[0, 1], [2, 1]]
            ),  # fmt: skip
            ValueError,
            "meet",
        ),
        (
            lambda: transfinite(
                [[0, 0], [0, 1]],
                [[1, 0], [1, 1], [1, 2]],
                [[0, 0], [1, 0]],
                [[0, 1], [1, 1]],
            ),  # fmt: skip
            ValueError,
            "same number",
        ),
        (
            lambda: transfinite(
                [[0, 0], [0, 1]],
                [[1, 0, 0], [1, 1, 0]],
                [[0, 0], [1, 0]],
                [[0, 1], [1, 1]],
            ),  # fmt: skip
            ValueError,
            "dimension",
        ),
        (
            lambda: transfinite([[0, 0]], [[1, 0]], [[0, 0]], [[0, 1]]),
            ValueError,
            "shape",
        ),
        (lambda: transfinite("a", "b", "c", "d"), TypeError, "points"),
    ],
)
def test_invalid_grid_generation(call, error, match):
    with pytest.raises(error, match=match):
        call()


def test_grid_operators_with_other_operators():
    grid = PolarGrid(np.linspace(1, 2, 11), 16)
    f = grid.R**2 * np.cos(grid.Phi)
    d_phi = grid.diff("phi")
    np.testing.assert_allclose(
        (d_phi * Diff(0, 0.1))(f), d_phi(Diff(0, 0.1)(f)), atol=1e-12
    )
    with pytest.raises(TypeError, match="arrays"):
        grid.divergence(5)


def test_transfinite_with_scalar_curves():
    (values,) = transfinite([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 1.0], [2.0, 3.0])
    np.testing.assert_allclose(values, [[0, 1, 2], [1, 2, 3]])
