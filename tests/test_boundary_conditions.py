"""Ways to specify boundary conditions and right hand sides of a PDE."""

import numpy as np
import pytest

from findiff import PDE, BoundaryConditions, Diff


def laplace_2d(nx=21, ny=26):
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 2, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    L = Diff(0, x[1] - x[0]) ** 2 + Diff(1, y[1] - y[0]) ** 2
    return x, y, X, Y, L


class TestDirichletArrays:

    def test_boundary_shaped_arrays_2d(self):
        # u = x^2 - y^2 is harmonic and reproduced exactly by second order schemes.
        x, y, X, Y, L = laplace_2d()
        exact = X**2 - Y**2
        bc = BoundaryConditions(X.shape)
        bc[0, :] = -(y**2)
        bc[-1, :] = 1 - y**2
        bc[:, 0] = x**2
        bc[:, -1] = x**2 - 4

        u = PDE(L, np.zeros_like(X), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-10)

    def test_boundary_shaped_and_full_grid_arrays_agree(self):
        x, y, X, Y, L = laplace_2d()
        g = np.sin(X) * np.cosh(Y)
        selections = [np.s_[0, :], np.s_[-1, :], np.s_[1:-1, 0], np.s_[1:-1, -1]]

        full, boundary = BoundaryConditions(X.shape), BoundaryConditions(X.shape)
        for sel in selections:
            full[sel] = g
            boundary[sel] = g[sel]

        np.testing.assert_array_equal(full.rhs.toarray(), boundary.rhs.toarray())
        np.testing.assert_array_equal(full.lhs.toarray(), boundary.lhs.toarray())

    def test_1d_array_values(self):
        x = np.linspace(0, 1, 11)
        bc = BoundaryConditions(x.shape)
        bc[0] = np.array(1.0)
        bc[-1] = np.array([3.0])

        u = PDE(Diff(0, x[1] - x[0]) ** 2, np.zeros_like(x), bc).solve()

        np.testing.assert_allclose(u, 1 + 2 * x, atol=1e-12)

    def test_list_of_values(self):
        x = np.linspace(0, 1, 11)
        bc = BoundaryConditions(x.shape)
        bc[[0, -1]] = [1.0, 3.0]

        u = PDE(Diff(0, x[1] - x[0]) ** 2, np.zeros_like(x), bc).solve()

        np.testing.assert_allclose(u, 1 + 2 * x, atol=1e-12)

    def test_values_are_broadcast_to_the_selection(self):
        bc = BoundaryConditions((4, 5))
        bc[:2, :] = np.arange(5.0)

        np.testing.assert_array_equal(
            bc.rhs.toarray().reshape(4, 5)[:2], [np.arange(5.0)] * 2
        )

    def test_boolean_mask_with_values_per_point(self):
        x, y, X, Y, L = laplace_2d()
        exact = X**2 - Y**2
        mask = np.zeros(X.shape, dtype=bool)
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
        bc = BoundaryConditions(X.shape)
        bc[mask] = exact[mask]

        u = PDE(L, np.zeros_like(X), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-10)

    def test_complex_values(self):
        x = np.linspace(0, 1, 11)
        bc = BoundaryConditions(x.shape)
        bc[0] = 1 + 2j
        bc[-1] = np.array([3 - 1j])

        u = PDE(Diff(0, x[1] - x[0]) ** 2, np.zeros_like(x), bc).solve()

        np.testing.assert_allclose(u, (1 + 2j) + (2 - 3j) * x, atol=1e-12)

    def test_array_of_wrong_shape_raises(self):
        bc = BoundaryConditions((4, 5))
        with pytest.raises(ValueError, match="fit neither"):
            bc[0, :] = np.zeros(4)

    def test_non_numeric_value_raises(self):
        bc = BoundaryConditions((5,))
        with pytest.raises(TypeError, match="numbers"):
            bc[0] = "one"

    def test_tuple_of_values_raises(self):
        bc = BoundaryConditions((5,))
        with pytest.raises(ValueError, match="as an array"):
            bc[0:3] = (1.0, 2.0, 3.0)
        with pytest.raises(TypeError, match="operator"):
            bc[0:2] = (1.0, 2.0)


class TestNeumannAndRobinArrays:

    def test_neumann_with_boundary_shaped_array(self):
        # u = x^2 - y^2, du/dx = 2 at x = 1.
        x, y, X, Y, L = laplace_2d()
        exact = X**2 - Y**2
        dx = x[1] - x[0]
        bc = BoundaryConditions(X.shape)
        bc[0, :] = -(y**2)
        bc[-1, :] = Diff(0, dx), np.full(len(y), 2.0)
        bc[:, 0] = x**2
        bc[:, -1] = x**2 - 4

        u = PDE(L, np.zeros_like(X), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-9)

    def test_neumann_1d_with_array_value(self):
        x = np.linspace(0, 1, 11)
        dx = x[1] - x[0]
        bc = BoundaryConditions(x.shape)
        bc[0] = 1
        bc[-1] = Diff(0, dx), np.array([2.0])

        u = PDE(Diff(0, dx) ** 2, np.zeros_like(x), bc).solve()

        np.testing.assert_allclose(u, 1 + 2 * x, atol=1e-10)

    def test_robin_with_boundary_shaped_array(self):
        # u = x^2 - y^2: u + 3 du/dx = 7 - y^2 at x = 1.
        x, y, X, Y, L = laplace_2d()
        exact = X**2 - Y**2
        dx = x[1] - x[0]
        bc = BoundaryConditions(X.shape)
        bc[0, :] = -(y**2)
        bc[-1, :] = 1, Diff(0, dx), 3, 7 - y**2
        bc[:, 0] = x**2
        bc[:, -1] = x**2 - 4

        u = PDE(L, np.zeros_like(X), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-9)


class TestThreeDimensions:

    def make(self):
        shape = (9, 10, 11)
        axes = [np.linspace(0, 1, n) for n in shape]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        L = sum(Diff(i, axes[i][1] - axes[i][0]) ** 2 for i in range(3))
        return shape, axes, (X, Y, Z), L

    def test_dirichlet_on_faces(self):
        shape, axes, (X, Y, Z), L = self.make()
        exact = X**2 + Y**2 - 2 * Z**2 + X * Y * Z
        bc = BoundaryConditions(shape)
        bc[0, :, :] = exact[0, :, :]
        bc[-1, :, :] = exact[-1, :, :]
        bc[:, 0, :] = exact
        bc[:, -1, :] = exact
        bc[:, :, 0] = exact[:, :, 0]
        bc[:, :, -1] = exact[:, :, -1]

        u = PDE(L, np.zeros(shape), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-9)

    def test_scalar_on_faces(self):
        shape, axes, (X, Y, Z), L = self.make()
        bc = BoundaryConditions(shape)
        for axis in range(3):
            for end in (0, -1):
                key = [slice(None)] * 3
                key[axis] = end
                bc[tuple(key)] = 1.5

        u = PDE(L, np.zeros(shape), bc).solve()

        np.testing.assert_allclose(u, 1.5, atol=1e-10)

    def test_neumann_and_robin_on_faces(self):
        shape, axes, (X, Y, Z), L = self.make()
        exact = X**2 + Y**2 - 2 * Z**2
        dz = axes[2][1] - axes[2][0]
        bc = BoundaryConditions(shape)
        bc[0, :, :] = exact
        bc[-1, :, :] = exact
        bc[:, 0, :] = exact
        bc[:, -1, :] = exact
        bc[1:-1, 1:-1, 0] = Diff(2, dz), 0  # du/dz = -4 z = 0 at z = 0
        # u + du/dz = x^2 + y^2 - 6 at z = 1
        bc[1:-1, 1:-1, -1] = 1, Diff(2, dz), 1, (X**2 + Y**2 - 6)[1:-1, 1:-1, -1]

        u = PDE(L, np.zeros(shape), bc).solve()

        np.testing.assert_allclose(u, exact, atol=1e-8)

    def test_edges_points_and_masks(self):
        shape = (4, 5, 6)
        bc = BoundaryConditions(shape)
        bc[0, 0, :] = np.arange(6.0)
        bc[1, 2, 3] = 7
        mask = np.zeros(shape, dtype=bool)
        mask[3, 4, :2] = True
        bc[mask] = [8.0, 9.0]

        rhs = bc.rhs.toarray().reshape(shape)
        np.testing.assert_array_equal(rhs[0, 0, :], np.arange(6.0))
        assert rhs[1, 2, 3] == 7
        np.testing.assert_array_equal(rhs[3, 4, :2], [8.0, 9.0])
        assert len(np.unique(bc.row_inds())) == 6 + 1 + 2


class TestRightHandSide:

    def make(self):
        x = np.linspace(0, 1, 11)
        bc = BoundaryConditions(x.shape)
        bc[0] = 0
        bc[-1] = 0
        return x, Diff(0, x[1] - x[0]) ** 2, bc

    @pytest.mark.parametrize("rhs", [2, 2.0, np.float64(2), np.array(2.0)])
    def test_scalar_rhs(self, rhs):
        x, L, bc = self.make()

        u = PDE(L, rhs, bc).solve()

        np.testing.assert_allclose(u, x * (x - 1), atol=1e-12)

    def test_list_rhs(self):
        x, L, bc = self.make()

        u = PDE(L, [2.0] * len(x), bc).solve()

        np.testing.assert_allclose(u, x * (x - 1), atol=1e-12)

    def test_rhs_of_wrong_shape_raises(self):
        x, L, bc = self.make()
        with pytest.raises(ValueError, match="right hand side has shape"):
            PDE(L, np.zeros(len(x) + 1), bc).solve()

    def test_transposed_rhs_raises(self):
        x, y, X, Y, L = laplace_2d()
        bc = BoundaryConditions(X.shape)
        bc[0, :] = bc[-1, :] = bc[:, 0] = bc[:, -1] = 0
        with pytest.raises(ValueError, match="right hand side has shape"):
            PDE(L, np.zeros(X.T.shape), bc).solve()

    def test_shape_may_be_an_int_or_a_list(self):
        x = np.linspace(0, 1, 11)
        L = Diff(0, x[1] - x[0]) ** 2
        for shape in (11, [11], (np.int64(11),)):
            bc = BoundaryConditions(shape)
            bc[0] = 0
            bc[-1] = 0
            assert bc.shape == (11,)
            u = PDE(L, np.full(11, 2.0), bc).solve()
            np.testing.assert_allclose(u, x * (x - 1), atol=1e-12)
