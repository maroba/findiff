import numpy as np
import pytest

from findiff import (
    PDE,
    BoundaryConditions,
    Diff,
    Laplacian,
    MehrstellenLaplacian,
)


def _dirichlet(grids, exact):
    bc = BoundaryConditions(exact.shape)
    for axis in range(exact.ndim):
        for edge in (0, -1):
            index = [slice(None)] * exact.ndim
            index[axis] = edge
            bc[tuple(index)] = exact[tuple(index)]
    return bc


def _solve(n, dims, spacing_ratio=1.0):
    axes = [np.linspace(0, 1, n)] + [
        np.linspace(0, spacing_ratio, n) for _ in range(dims - 1)
    ]
    grids = np.meshgrid(*axes, indexing="ij")
    if dims == 1:
        exact = np.sin(3 * grids[0])
        f = -9 * exact
    else:
        # harmonic functions would come out of sixth order
        exact = np.sin(2 * grids[0] + 0.5)
        for g in grids[1:]:
            exact = exact * np.cos(1.5 * g + 0.2)
        f = -(4 + 2.25 * (dims - 1)) * exact
    L = MehrstellenLaplacian(h=[a[1] - a[0] for a in axes])
    u = PDE(L, L.rhs(f), _dirichlet(grids, exact)).solve()
    return np.abs(u - exact).max()


@pytest.mark.parametrize("dims, sizes", [(1, (11, 21)), (2, (11, 21)), (3, (7, 13))])
def test_fourth_order(dims, sizes):
    errors = [_solve(n, dims) for n in sizes]
    order = np.log(errors[0] / errors[1]) / np.log((sizes[1] - 1) / (sizes[0] - 1))
    assert order == pytest.approx(4, abs=0.15)


def test_fourth_order_with_different_spacings():
    errors = [_solve(n, 2, spacing_ratio=0.6) for n in (11, 21)]
    order = np.log2(errors[0] / errors[1])
    assert order == pytest.approx(4, abs=0.15)


def test_beats_the_five_point_laplacian():
    n = 21
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    f = -5 * np.pi**2 * exact
    bc = _dirichlet(None, exact)
    standard = PDE(Laplacian(h=[h, h]), f, bc).solve()
    L = MehrstellenLaplacian(h=[h, h])
    mehrstellen = PDE(L, L.rhs(f), bc).solve()
    assert np.abs(mehrstellen - exact).max() < np.abs(standard - exact).max() / 50


def test_nine_point_stencil():
    h = 0.5
    L = MehrstellenLaplacian(h=[h, h])
    matrix = L.matrix((5, 5)).toarray()
    center = np.unravel_index(np.arange(25), (5, 5))
    row = matrix[12].reshape(5, 5)
    expected = np.zeros((5, 5))
    expected[1:4, 1:4] = np.array([[1, 4, 1], [4, -20, 4], [1, 4, 1]]) / (6 * h**2)
    np.testing.assert_allclose(row, expected)
    assert center[0].size == 25
    rhs_row = L.rhs_operator.matrix((5, 5)).toarray()[12].reshape(5, 5)
    expected_rhs = np.zeros((5, 5))
    expected_rhs[1:4, 1:4] = np.array([[0, 1, 0], [1, 8, 1], [0, 1, 0]]) / 12
    np.testing.assert_allclose(rhs_row, expected_rhs)


def test_numerov_in_1d():
    h = 0.1
    L = MehrstellenLaplacian(h=h)
    row = L.matrix(7).toarray()[3]
    np.testing.assert_allclose(row[2:5], np.array([1, -2, 1]) / h**2)
    rhs_row = L.rhs_operator.matrix(7).toarray()[3]
    np.testing.assert_allclose(rhs_row[2:5], [1 / 12, 10 / 12, 1 / 12])


def test_apply_matches_matrix_and_periodic():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(8, 6))
    L = MehrstellenLaplacian(h=[0.3, 0.2], periodic=[True, False])
    np.testing.assert_allclose(
        L.matrix(f.shape) @ f.reshape(-1), L(f).reshape(-1), atol=1e-10
    )
    d_dx = Diff(0, 1.0)
    np.testing.assert_allclose(L(d_dx, f), L(d_dx(f)))


def test_periodic_poisson_is_fourth_order():
    errors = []
    for n in (16, 32):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        exact = np.sin(X) * np.cos(2 * Y)
        f = -5 * exact
        L = MehrstellenLaplacian(h=[x[1], x[1]], periodic=True)
        # the matrix is singular (constants), so compare L u with R f instead
        errors.append(np.abs(L(exact) - L.rhs(f)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.15)


def test_helmholtz_with_weighted_term():
    k = 2.0
    errors = []
    for n in (11, 21):
        x = np.linspace(0, 1, n)
        h = x[1] - x[0]
        X, Y = np.meshgrid(x, x, indexing="ij")
        exact = np.sin(2 * X) * np.cos(1.5 * Y + 0.2)
        f = (k**2 - 6.25) * exact
        L = MehrstellenLaplacian(h=[h, h])
        u = PDE(L + k**2 * L.rhs_operator, L.rhs(f), _dirichlet(None, exact)).solve()
        errors.append(np.abs(u - exact).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.2)


def test_generalized_eigenvalues_are_of_fourth_order():
    errors = []
    for n in (11, 21):
        x = np.linspace(0, 1, n)
        h = x[1] - x[0]
        zero = BoundaryConditions((n, n))
        for edge in (0, -1):
            zero[edge, :] = 0
            zero[:, edge] = 0
        L = MehrstellenLaplacian(h=[h, h])
        values, _ = L.eigs((n, n), k=1, sigma=-20, bc=zero, M=L.rhs_operator)
        errors.append(abs(values[0].real + 2 * np.pi**2))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.1)


def test_str_and_errors():
    assert (
        str(MehrstellenLaplacian(h=[1.0, 2.0])) == "MehrstellenLaplacian(h=[1.0, 2.0])"
    )
    L = MehrstellenLaplacian(h=[0.1, 0.1])
    with pytest.raises(ValueError, match="2 dimensions"):
        L(np.zeros(5))
    with pytest.raises(ValueError, match="2 dimensions"):
        L.matrix(5)
    with pytest.raises(ValueError, match="2 dimensions"):
        L.rhs(np.zeros((3, 3, 3)))
    with pytest.raises(TypeError, match="grid spacings when it is created"):
        L.set_grid({0: 0.1, 1: 0.1})
    with pytest.raises(TypeError, match="grid spacing"):
        MehrstellenLaplacian(h=None)
    with pytest.raises(ValueError, match="positive"):
        MehrstellenLaplacian(h=[0.1, -0.1])
    with pytest.raises(ValueError, match="positive"):
        MehrstellenLaplacian(h=[])
    with pytest.raises(ValueError, match="list of 2"):
        MehrstellenLaplacian(h=[0.1, 0.1], periodic=[True])
    with pytest.raises(ValueError, match="list of 2"):
        MehrstellenLaplacian(h=[0.1, 0.1], periodic=[1, 0])
