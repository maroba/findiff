"""Cell-centered grids and boundary conditions by ghost cells."""

import warnings

import numpy as np
import pytest

from findiff import (
    PDE,
    WENO,
    BlockOperator,
    BoundaryConditions,
    CellBoundaryConditions,
    Diff,
    DivGrad,
    Filter,
    Identity,
    Interpolation,
    Laplacian,
    NonlinearPDE,
    TimeDependentPDE,
)


def _orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


def _centers(n, length=1.0):
    return (np.arange(n) + 0.5) * length / n


def _set(bc, axis, side, kind, value, derivative):
    if kind == "dirichlet":
        bc.dirichlet(axis, side, value)
    else:
        bc.neumann(axis, side, derivative)


def test_linear_function_is_exact():
    n = 10
    x = _centers(n)
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 0.0)
    bc.neumann(0, -1, 1.0)
    u = PDE(Diff(0, 1 / n) ** 2, np.zeros(n), bc).solve()
    np.testing.assert_allclose(u, x, atol=1e-13)


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize(
    "kinds",
    [
        ("dirichlet", "dirichlet"),
        ("neumann", "dirichlet"),
        ("dirichlet", "neumann"),
    ],
)
def test_poisson_1d_has_the_order_of_the_operator(acc, kinds):
    errors = []
    for n in (16, 32, 64):
        x = _centers(n)
        exact = np.sin(3 * x) + x**2
        bc = CellBoundaryConditions(n)
        for side, kind in zip((0, -1), kinds):
            face = 0.0 if side == 0 else 1.0
            _set(
                bc,
                0,
                side,
                kind,
                np.sin(3 * face) + face**2,
                3 * np.cos(3 * face) + 2 * face,
            )
        f = -9 * np.sin(3 * x) + 2
        u = PDE(Diff(0, 1 / n, acc=acc) ** 2, f, bc).solve()
        errors.append(np.abs(u - exact).max())
    assert np.all(_orders(errors) > acc - 0.25)


def _poisson_2d(n, acc):
    x = _centers(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.exp(X) * np.sin(2 * Y)
    bc = CellBoundaryConditions((n, n))
    bc.dirichlet(0, 0, np.sin(2 * x))
    bc.neumann(0, -1, np.e * np.sin(2 * x))
    bc.neumann(1, 0, 2 * np.exp(x))
    bc.dirichlet(1, -1, np.exp(x) * np.sin(2))
    return PDE(Laplacian(h=[1 / n, 1 / n], acc=acc), -3 * exact, bc), exact


@pytest.mark.parametrize("acc", [2, 4])
def test_poisson_2d_with_dirichlet_and_neumann_faces(acc):
    errors = []
    for n in (16, 32, 64):
        pde, exact = _poisson_2d(n, acc)
        errors.append(np.abs(pde.solve() - exact).max())
    assert np.all(_orders(errors) > acc - 0.6)
    assert _orders(errors)[-1] > acc - 0.1


def test_iterative_solver_gives_the_same_solution():
    pde, _ = _poisson_2d(16, 2)
    direct = pde.solve()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        iterative = pde.solve("gmres", preconditioner="ilu", rtol=1e-12, x0=direct * 0)
    np.testing.assert_allclose(iterative, direct, atol=1e-9)


@pytest.mark.parametrize("acc", [2, 4])
def test_div_grad_in_cells_with_variable_coefficient(acc):
    errors = []
    for n in (16, 32, 64):
        h = 1 / n
        x = _centers(n)
        X, Y = np.meshgrid(x, x, indexing="ij")
        a = 1 + X * Y
        exact = np.sin(2 * X) * np.cos(Y)
        ux = 2 * np.cos(2 * X) * np.cos(Y)
        uy = -np.sin(2 * X) * np.sin(Y)
        f = -5 * a * exact + Y * ux + X * uy
        bc = CellBoundaryConditions((n, n))
        bc.dirichlet(0, 0, 0.0)
        bc.neumann(0, -1, 2 * np.cos(2) * np.cos(x))
        bc.neumann(1, 0, 0.0)
        bc.dirichlet(1, -1, np.sin(2 * x) * np.cos(1))
        L = DivGrad(a, h=[h, h], location="cells", acc=acc)
        errors.append(np.abs(PDE(L, f, bc).solve() - exact).max())
    assert _orders(errors)[-1] > acc - 0.25


def test_sum_of_divergence_is_flux_through_neumann_faces():
    n = 20
    h = 1 / n
    x = _centers(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    a = 1 + X * Y
    rng = np.random.default_rng(0)
    u = rng.standard_normal((n, n))
    g = [rng.standard_normal(n) for _ in range(4)]
    bc = CellBoundaryConditions((n, n))
    bc.neumann(0, 0, g[0])
    bc.neumann(0, -1, g[1])
    bc.neumann(1, 0, g[2])
    bc.neumann(1, -1, g[3])
    divergence = bc.apply(DivGrad(a, h=[h, h], location="cells"), u)

    a0 = Interpolation(0, h, to="nodes")(a)  # the coefficient at the faces
    a1 = Interpolation(1, h, to="nodes")(a)
    flux = h * (
        (a0[-1] * g[1] - a0[0] * g[0]).sum()
        + (a1[:, -1] * g[3] - a1[:, 0] * g[2]).sum()
    )
    assert abs(divergence.sum() * h * h - flux) < 1e-12 * np.abs(divergence).sum()


def test_sum_of_divergence_is_flux_through_dirichlet_faces():
    n = 16
    h = 1 / n
    rng = np.random.default_rng(1)
    u = rng.standard_normal(n)
    a = 1 + _centers(n) ** 2
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 0.5)
    bc.dirichlet(0, -1, -1.5)
    divergence = bc.apply(DivGrad(a, h=h, location="cells"), u)
    faces = Interpolation(0, h, to="nodes")(a)
    # the flux through a face half a cell away from the value
    flux = faces[-1] * (-1.5 - u[-1]) / (h / 2) - faces[0] * (u[0] - 0.5) / (h / 2)
    assert abs(divergence.sum() * h - flux) < 1e-12 * np.abs(divergence).sum()


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize("form", ["diff", "divgrad"])
def test_non_uniform_cells_from_their_faces(acc, form):
    errors = []
    for n in (16, 32, 64):
        t = np.linspace(0, 1, n + 1)
        faces = t + 0.2 * np.sin(np.pi * t) / np.pi
        x = (faces[:-1] + faces[1:]) / 2
        exact = np.sin(3 * x) + x**2
        bc = CellBoundaryConditions(n)
        bc.dirichlet(0, 0, 0.0)
        bc.neumann(0, -1, 3 * np.cos(3) + 2)
        if form == "diff":
            L = Diff(0, faces, location="cells", acc=acc) ** 2
        else:
            L = DivGrad(1.0, coords=faces, location="cells", acc=acc)
        u = PDE(L, -9 * np.sin(3 * x) + 2, bc).solve()
        errors.append(np.abs(u - exact).max())
    assert np.all(_orders(errors) > acc - 0.25)


def test_cell_centers_as_coordinates():
    n = 32
    x = _centers(n)
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 1.0)
    bc.dirichlet(0, -1, np.e)
    u = PDE(Diff(0, x) ** 2 - Identity(), np.zeros(n), bc).solve()
    assert np.abs(u - np.exp(x)).max() < 1e-3


def test_pure_neumann_problem_needs_pin():
    n = 32
    x = _centers(n)
    bc = CellBoundaryConditions(n)
    bc.neumann(0, 0, 0.0)
    bc.neumann(0, -1, 0.0)
    pde = PDE(Diff(0, 1 / n) ** 2, -(np.pi**2) * np.cos(np.pi * x), bc)
    with pytest.warns(RuntimeWarning, match="pin"):
        pde.solve()
    u = pde.solve(pin=(0, np.cos(np.pi * x[0])))
    assert np.abs(u - np.cos(np.pi * x)).max() < 2e-3


def test_periodic_axis_and_mixed_derivative():
    n = 32
    x = _centers(n)
    y = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    h, k = 1 / n, y[1] - y[0]
    exact = np.exp(X) * np.sin(Y)
    a = 1 + X
    L = (
        a * Diff(0, h) ** 2
        + a * Diff(1, k, periodic=True) ** 2
        + Diff(0, h) * Diff(1, k, periodic=True)
    )
    f = np.exp(X) * np.cos(Y)  # u_xx + u_yy = 0
    bc = CellBoundaryConditions((n, n))
    bc.dirichlet(0, 0, np.sin(y))
    bc.dirichlet(0, -1, np.e * np.sin(y))
    u = PDE(L, f, bc).solve()
    assert np.abs(u - exact).max() < 5e-3


def test_upwind_convection_diffusion():
    errors = []
    for n in (32, 64, 128):
        x = _centers(n)
        h = 1 / n
        exact = np.sin(np.pi * x)
        f = -(np.pi**2) * exact + np.pi * np.cos(np.pi * x)
        bc = CellBoundaryConditions(n)
        bc.dirichlet(0, 0, 0.0)
        bc.dirichlet(0, -1, 0.0)
        L = Diff(0, h) ** 2 + Diff(0, h, upwind=1, acc=2)
        errors.append(np.abs(PDE(L, f, bc).solve() - exact).max())
    assert np.all(_orders(errors) > 1.8)


def test_optimized_stencils_take_more_ghost_cells():
    n = 16
    bc = _dirichlet(n)
    h = 1 / n
    x = _centers(n)
    first = bc.apply(Diff(0, h, acc=4, optimized=7), np.sin(np.pi * x))
    assert np.abs(first - np.pi * np.cos(np.pi * x)).max() < 0.05


def test_apply_and_matrix_agree_with_the_ghost_values():
    n = 8
    h = 1 / n
    u = np.random.default_rng(2).standard_normal(n)
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 2.0)
    bc.neumann(0, -1, 3.0 + 1j)
    result = bc.apply(Diff(0, h) ** 2, u)
    ghost_low = 2 * 2.0 - u[0]
    ghost_high = u[-1] + h * (3.0 + 1j)
    extended = np.concatenate([[ghost_low], u, [ghost_high]])
    expected = (extended[2:] - 2 * extended[1:-1] + extended[:-2]) / h**2
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    A, b = bc.matrix(Diff(0, h) ** 2)
    assert A.shape == (n, n)
    assert np.iscomplexobj(b)
    np.testing.assert_allclose(A @ u + b, expected, rtol=1e-12)


def test_eigenvalues_with_cell_conditions():
    n = 200
    h = np.pi / n
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 0.0)
    bc.dirichlet(0, -1, 0.0)
    values, vectors = (Diff(0, h) ** 2).eigsh((n,), k=3, which="SM", bc=bc)
    np.testing.assert_allclose(np.sort(values)[::-1], [-1, -4, -9], rtol=1e-3)
    assert vectors.shape == (n, 3)
    bc = CellBoundaryConditions(n)
    bc.neumann(0, 0, 0.0)
    bc.neumann(0, -1, 0.0)
    values, _ = (Diff(0, h) ** 2).eigs((n,), k=3, which="SM", bc=bc)
    np.testing.assert_allclose(np.sort(values.real)[::-1], [0, -1, -4], atol=1e-3)


def test_location_of_derivatives():
    assert Diff(0, 0.1).location == "nodes"
    assert Diff(0, 0.1, location="cells").location == "cells"
    assert (Diff(0, 0.1, location="cells") ** 2).location == "cells"
    faces = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    d = Diff(0, faces, location="cells")
    centers = (faces[:-1] + faces[1:]) / 2
    np.testing.assert_allclose(d(2 * centers), 2.0)
    # periodic faces with a period
    faces = np.linspace(0, 2 * np.pi, 32, endpoint=False) + 0.05 * np.sin(
        np.linspace(0, 2 * np.pi, 32, endpoint=False)
    )
    d = Diff(0, faces, location="cells", period=2 * np.pi, acc=4)
    following = np.append(faces[1:], faces[0] + 2 * np.pi)
    centers = (faces + following) / 2
    assert np.abs(d(np.sin(centers)) - np.cos(centers)).max() < 1e-3


def test_repr():
    bc = CellBoundaryConditions((3, 4))
    assert repr(bc) == "CellBoundaryConditions((3, 4))"
    bc.dirichlet(1, -1, 0)
    assert "dirichlet on axis 1 at side -1" in repr(bc)
    x = _centers(3)
    assert "grid shape (3, 4)" in repr(PDE(Diff(0, 0.1), np.zeros((3, 4)), bc))
    del x


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda bc: bc.dirichlet(2, 0, 0), "axis must be"),
        (lambda bc: bc.dirichlet(True, 0, 0), "axis must be"),
        (lambda bc: bc.dirichlet(0, 1, 0), "side must be"),
        (lambda bc: bc.neumann(0, False, 0), "side must be"),
        (lambda bc: bc.dirichlet(0, 0, np.zeros(3)), "shape"),
        (lambda bc: bc.dirichlet(0, 0, "a"), "number"),
    ],
)
def test_invalid_conditions(call, message):
    bc = CellBoundaryConditions((4, 5))
    with pytest.raises(ValueError, match=message):
        call(bc)


def test_invalid_shape():
    with pytest.raises(ValueError, match="positive"):
        CellBoundaryConditions((3, 0))


def test_invalid_locations():
    with pytest.raises(ValueError, match="Unknown location"):
        Diff(0, 0.1, location="faces")
    with pytest.raises(ValueError, match="to"):
        Diff(0, 0.1, location="cells", to="nodes")
    with pytest.raises(ValueError, match="needs the grid"):
        Diff(0, location="cells")
    with pytest.raises(ValueError, match="increasing"):
        Diff(0, [0.0, 0.2, 0.1], location="cells")
    with pytest.raises(ValueError, match="period"):
        Diff(0, [0.0, 0.5, 1.0], location="cells", period=0.5)
    with pytest.raises(ValueError, match="Unknown location"):
        DivGrad(1.0, h=0.1, location="faces")


def _dirichlet(n):
    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 0.0)
    bc.dirichlet(0, -1, 0.0)
    return bc


def test_operators_and_conditions_that_do_not_fit():
    n = 8
    bc = _dirichlet(n)
    with pytest.raises(ValueError, match="no derivative along"):
        bc.matrix(Identity())
    with pytest.raises(ValueError, match="periodic"):
        bc.matrix(Diff(0, 0.1, periodic=True) ** 2)
    with pytest.raises(ValueError, match="Compact"):
        bc.matrix(Diff(0, 0.1, compact=3, acc=4))
    with pytest.raises(ValueError, match="linear"):
        bc.matrix(WENO(0, 0.1))
    with pytest.raises(ValueError, match="not available with cell"):
        bc.matrix(Filter(0, acc=4) * Diff(0, 0.1))
    with pytest.raises(TypeError, match="operator"):
        bc.matrix(np.ones(n))
    with pytest.raises(ValueError, match="different grids"):
        bc.matrix(Diff(0, 0.1) ** 2 + Diff(0, 0.2))
    with pytest.raises(ValueError, match="needs 5 ghost cells"):
        _dirichlet(4).matrix(Diff(0, 0.1) ** 10)
    with pytest.raises(ValueError, match="no grid"):
        bc.matrix(Diff(0) ** 2)
    with pytest.raises(ValueError, match="cannot be extended"):
        bc.matrix(Diff(0, 0.1) ** 2 + Diff(0, 0.1) * Identity() * np.ones((n, 2)))
    with pytest.raises(ValueError, match="need at least 5"):
        _dirichlet(4).matrix(Diff(0, 0.1, acc=6) ** 2)
    with pytest.raises(ValueError, match="shape"):
        bc.apply(Diff(0, 0.1) ** 2, np.zeros(n + 1))

    corner = CellBoundaryConditions((n, n))
    corner.dirichlet(0, 0, 0.0)
    corner.dirichlet(1, 0, 0.0)
    with pytest.raises(ValueError, match="corner"):
        corner.matrix(Diff(0, 0.1) * Diff(1, 0.1))


def test_solvers_and_problems_that_do_not_take_cell_conditions():
    n = 8
    bc = _dirichlet(n)
    pde = PDE(Diff(0, 1 / n) ** 2, np.ones(n), bc)
    for kwargs in (
        {"solver": "fft"},
        {"solver": "multigrid"},
        {"solver": "gmres", "preconditioner": "multigrid"},
    ):
        with pytest.raises(ValueError, match="FFT and multigrid"):
            pde.solve(**kwargs)
    with pytest.raises(ValueError, match="matrix_free and correct"):
        pde.solve("gmres", matrix_free=True)
    with pytest.raises(ValueError, match="matrix_free and correct"):
        pde.solve(correct=4)
    with pytest.raises(ValueError, match="right hand side"):
        PDE(Diff(0, 1 / n) ** 2, np.ones(n + 1), bc).solve()
    with pytest.raises(ValueError, match="initial guess"):
        pde.solve("gmres", x0=np.zeros(n + 1))
    np.testing.assert_allclose(
        PDE(Diff(0, 1 / n) ** 2, 1.0, bc).solve(), pde.solve(), atol=1e-14
    )
    with pytest.raises(ValueError, match="TimeDependentPDE"):
        TimeDependentPDE(Diff(0, 1 / n) ** 2, np.zeros(n), bc, [0, 0.1])
    with pytest.raises(ValueError, match="NonlinearPDE"):
        NonlinearPDE(Diff(0, 1 / n) ** 2, np.zeros(n), bc)
    system = BlockOperator([[Diff(0, 1 / n) ** 2, None], [None, Identity()]])
    with pytest.raises(ValueError, match="system"):
        PDE(system, (np.ones(n), np.ones(n)), (bc, BoundaryConditions(n))).solve()
