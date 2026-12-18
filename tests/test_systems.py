"""Systems of PDEs with block operators."""

import warnings

import numpy as np
import pytest

from findiff import (
    PDE,
    BlockOperator,
    BoundaryConditions,
    Diff,
    Identity,
    Laplacian,
)


def _dirichlet(shape, values):
    bc = BoundaryConditions(shape)
    if len(shape) == 1:
        bc[0] = values[0]
        bc[-1] = values[-1]
    else:
        for side in (
            (0, slice(None)),
            (-1, slice(None)),
            (slice(None), 0),
            (slice(None), -1),
        ):
            bc[side] = values[side]
    return bc


def _coupled_1d(n, acc):
    x = np.linspace(0, 1, n)
    d2 = Diff(0, x[1] - x[0], acc=acc) ** 2
    system = BlockOperator([[d2, -1], [1, d2]])
    u = np.sin(2 * x)
    v = np.exp(x)
    f = -4 * np.sin(2 * x) - v
    g = v + u
    return system, (u, v), (f, g), x


@pytest.mark.parametrize("acc, order", [(2, 2), (4, 4)])
def test_coupled_system_converges_with_its_order(acc, order):
    errors = []
    for n in (41, 81, 161):
        system, (u, v), rhs, x = _coupled_1d(n, acc)
        bcs = (_dirichlet(x.shape, u), _dirichlet(x.shape, v))
        su, sv = PDE(system, rhs, bcs).solve()
        errors.append(max(np.abs(su - u).max(), np.abs(sv - v).max()))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > order - 0.2)


def test_biharmonic_equation_as_a_system():
    errors = []
    for n in (17, 33):
        x = y = np.linspace(0, 1, n)
        h = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")
        u = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v = -2 * np.pi**2 * u  # the Laplacian of u
        f = 4 * np.pi**4 * u  # the Laplacian of v
        laplace = Laplacian(h=[h, h])
        system = BlockOperator([[laplace, -1], [None, laplace]])
        bcs = (_dirichlet(X.shape, 0 * u), _dirichlet(X.shape, 0 * v))
        su, sv = PDE(system, (0, f), bcs).solve()
        errors.append(np.abs(su - u).max())
        np.testing.assert_allclose(sv, v, atol=0.2)
    assert errors[-1] < 2e-3
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.1)


def test_one_by_one_system_is_the_pde():
    x = np.linspace(0, 1, 31)
    h = x[1] - x[0]
    L = Diff(0, h, acc=4) ** 2 - 3 * Identity()
    f = np.cos(3 * x)
    bc = _dirichlet(x.shape, np.array([1.0] + [0] * 29 + [2.0]))
    (single,) = PDE(BlockOperator([[L]]), (f,), (bc,)).solve()
    np.testing.assert_array_equal(single, PDE(L, f, bc).solve())


def test_field_without_boundary_conditions():
    # v is defined by an algebraic equation, v = u, and needs no boundary values
    x = np.linspace(0, 1, 21)
    d2 = Diff(0, x[1] - x[0]) ** 2
    system = BlockOperator([[d2, None], [-1, 1]])
    u_exact = x**2
    su, sv = PDE(
        system, (2, np.zeros_like(x)), (_dirichlet(x.shape, u_exact), None)
    ).solve()
    np.testing.assert_allclose(su, u_exact, atol=1e-12)
    np.testing.assert_allclose(sv, su, atol=1e-12)


def test_call_and_matrix_agree():
    x = np.linspace(0, 1, 15)
    y = np.linspace(0, 2, 12)
    X, Y = np.meshgrid(x, y, indexing="ij")
    dx = Diff(0, x[1] - x[0], acc=4)
    dy = Diff(1, y[1] - y[0])
    system = BlockOperator([[dx, 2 * dy, None], [None, X * dx**2, 3], [dy, None, -1]])
    fields = (np.sin(X) * Y, X**2 + Y, np.cos(X * Y))
    result = system(fields)
    flat = system.matrix([X.shape] * 3) @ np.concatenate([f.ravel() for f in fields])
    np.testing.assert_allclose(
        np.concatenate([r.ravel() for r in result]), flat, atol=1e-12
    )
    np.testing.assert_allclose(result[2], dy(fields[0]) - fields[2])
    assert system.shape == (3, 3)


def test_arithmetic():
    x = np.linspace(0, 1, 11)
    d = Diff(0, x[1] - x[0])
    a = BlockOperator([[d, None], [1, d**2]])
    b = BlockOperator([[None, 2], [d, -1]])
    fields = (np.sin(x), np.cos(x))

    def apply(op):
        return np.concatenate(op(fields))

    np.testing.assert_allclose(apply(a + b), apply(a) + apply(b), atol=1e-12)
    np.testing.assert_allclose(apply(a - b), apply(a) - apply(b), atol=1e-12)
    np.testing.assert_allclose(apply(b - a), apply(b) - apply(a), atol=1e-12)
    np.testing.assert_allclose(apply(2.5 * a), 2.5 * apply(a), atol=1e-12)
    np.testing.assert_allclose(apply(a * 2), 2 * apply(a), atol=1e-12)
    np.testing.assert_allclose(apply(-a), -apply(a), atol=1e-12)
    assert BlockOperator(a).blocks == a.blocks
    assert "BlockOperator" in repr(a)
    with pytest.raises(ValueError, match="Cannot combine"):
        a + BlockOperator([[d]])
    with pytest.raises(TypeError):
        a + 1
    with pytest.raises(TypeError):
        a * "2"


def test_eigenvalues_of_a_coupled_system():
    n = 41
    x = np.linspace(0, 1, n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    # [[d2, 1], [1, d2]] has the eigenvalues of d2 plus and minus 1
    system = BlockOperator([[d2, 1], [1, d2]])
    bc = _dirichlet(x.shape, np.zeros(n))
    values, (u, v) = system.eigsh([x.shape, x.shape], k=4, which="LA", bcs=[bc, bc])
    discrete = (2 * np.cos(np.pi * np.arange(1, 3) / (n - 1)) - 2) / (x[1] - x[0]) ** 2
    expected = np.sort(np.concatenate([discrete + 1, discrete - 1]))
    np.testing.assert_allclose(values, expected, rtol=1e-8)
    assert u.shape == (n, 4) and v.shape == (n, 4)
    # the eigenvectors vanish on the boundary and solve the problem
    assert np.all(u[0] == 0) and np.all(v[-1] == 0)
    k = 3
    lhs = system((u[:, k], v[:, k]))
    np.testing.assert_allclose(lhs[0][1:-1], values[k] * u[1:-1, k], atol=1e-8)

    values_general, _ = system.eigs([n, n], k=2, sigma=0.5, bcs=[bc, bc])
    assert values_general.shape == (2,)
    # a generalized problem with M = 2 I halves the eigenvalues
    M = BlockOperator([[2, None], [None, 2]])
    halved, _ = system.eigsh([n, n], k=2, which="LA", bcs=[bc, bc], M=M)
    np.testing.assert_allclose(halved, expected[-2:] / 2, rtol=1e-8)
    halved, _ = system.eigs([n, n], k=2, which="LR", bcs=[bc, bc], M=M)
    np.testing.assert_allclose(np.sort(halved.real), expected[-2:] / 2, rtol=1e-6)
    with pytest.raises(TypeError, match="BlockOperator"):
        system.eigs([n, n], M=Identity())
    # shift-invert with eigsh, and a field without boundary conditions
    near, _ = system.eigsh([n, n], k=2, sigma=expected[-1] + 0.1, bcs=[bc, bc])
    assert near[-1] == pytest.approx(expected[-1], rel=1e-8)
    values, (u, v) = system.eigs([n, n], k=2, sigma=-3.0, bcs=[bc, None])
    assert u.shape == (n, 2) and v.shape == (n, 2)


def test_iterative_solvers_and_initial_guess():
    system, (u, v), rhs, x = _coupled_1d(81, 2)
    bcs = (_dirichlet(x.shape, u), _dirichlet(x.shape, v))
    direct = PDE(system, rhs, bcs).solve()
    for options in (
        {"preconditioner": "ilu", "rtol": 1e-12},
        {"preconditioner": "ilu", "rtol": 1e-12, "x0": direct},
        {"preconditioner": "ilu", "rtol": 1e-12, "x0": np.concatenate(direct)},
    ):
        iterative = PDE(system, rhs, bcs).solve("gmres", **options)
        np.testing.assert_allclose(iterative[0], direct[0], atol=1e-8)
        np.testing.assert_allclose(iterative[1], direct[1], atol=1e-8)

    def solver(A, b):
        from scipy.sparse.linalg import spsolve

        return spsolve(A.tocsc(), b)

    custom = PDE(system, rhs, bcs).solve(solver)
    np.testing.assert_allclose(custom[0], direct[0], atol=1e-10)
    with pytest.raises(ValueError, match="Multigrid"):
        PDE(system, rhs, bcs).solve("multigrid")
    with pytest.raises(ValueError, match="Multigrid"):
        PDE(system, rhs, bcs).solve("gmres", preconditioner="multigrid")
    with pytest.raises(ValueError, match="has 1 fields"):
        PDE(system, rhs, bcs).solve("gmres", x0=[direct[0]])
    with pytest.raises(ValueError, match="unknowns"):
        PDE(system, rhs, bcs).solve("gmres", x0=np.zeros(5))


def test_singular_system_warns():
    x = np.linspace(0, 1, 11)
    d2 = Diff(0, x[1] - x[0]) ** 2
    system = BlockOperator([[d2, None], [None, d2]])
    # no boundary conditions for v: only determined up to a linear function
    with pytest.warns(RuntimeWarning, match="each field"):
        PDE(
            system, (0, np.zeros(11)), (_dirichlet(x.shape, np.zeros(11)), None)
        ).solve()


def test_complex_right_hand_side():
    x = np.linspace(0, 1, 21)
    d2 = Diff(0, x[1] - x[0]) ** 2
    system = BlockOperator([[d2, None], [None, d2]])
    bc = _dirichlet(x.shape, np.zeros(21))
    su, sv = PDE(system, (2j * np.ones(21), 2), (bc, bc)).solve()
    np.testing.assert_allclose(su, 1j * (x**2 - x), atol=1e-12)
    np.testing.assert_allclose(sv, x**2 - x, atol=1e-12)


def test_input_validation():
    x = np.linspace(0, 1, 11)
    d = Diff(0, x[1] - x[0])
    bc = _dirichlet(x.shape, np.zeros(11))
    with pytest.raises(ValueError, match="non-empty"):
        BlockOperator([])
    with pytest.raises(ValueError, match="list of blocks"):
        BlockOperator([d])
    with pytest.raises(ValueError, match="same number"):
        BlockOperator([[d, d], [d]])
    with pytest.raises(ValueError, match="only zero blocks"):
        BlockOperator([[d, None], [None, None]])
    with pytest.raises(TypeError, match="row 0 and column 1"):
        BlockOperator([[d, "u"]])
    with pytest.raises(TypeError, match="row 0 and column 0"):
        BlockOperator([[True]])
    system = BlockOperator([[d, 1], [1, d]])
    with pytest.raises(ValueError, match="2 fields, but 1"):
        system((x,))
    with pytest.raises(TypeError, match="tuple of arrays"):
        system(np.float64(1.0))
    with pytest.raises(ValueError, match="one shape per field"):
        system.matrix(11)
    with pytest.raises(ValueError, match="one shape per field"):
        system.matrix((11, 11, 11))
    with pytest.raises(ValueError, match="one entry per field"):
        PDE(system, (0, 0), bc).solve()
    with pytest.raises(ValueError, match="one entry per field"):
        PDE(system, 0, (bc, bc)).solve()
    with pytest.raises(ValueError, match="shape is unknown"):
        PDE(system, (0, 0), (bc, None)).solve()
    with pytest.raises(ValueError, match="right hand side of equation 1"):
        PDE(system, (0, np.zeros(5)), (bc, bc)).solve()
    with pytest.raises(ValueError, match="as many equations as fields"):
        PDE(BlockOperator([[d, 1]]), (0, 0), (bc, bc)).solve()
    with pytest.raises(ValueError, match="shape"):
        system.eigs([11, 11], bcs=[_dirichlet((5,), np.zeros(5)), None])
    # blocks that map to different shapes
    staggered = BlockOperator([[Diff(0, 0.1, to="midpoints"), 1]])
    with pytest.raises(ValueError, match="different shapes"):
        staggered((x, x))
    # equation on other points than its field
    to_mid = BlockOperator([[Diff(0, 0.1, to="midpoints"), None], [None, d]])
    with pytest.raises(ValueError, match="on the points of field 0"):
        PDE(to_mid, (0, 0), (bc, bc)).solve()
    # nonlinear blocks are refused
    from findiff import WENO

    with pytest.raises(TypeError, match="linear"):
        PDE(
            BlockOperator(
                [[WENO(0, 0.1, flux=lambda u: u**2 / 2, speed=lambda u: u), 1], [1, d]]
            ),
            (0, 0),
            (bc, bc),
        ).solve()
    tdbc = BoundaryConditions(x.shape)
    tdbc[0] = lambda t: t
    with pytest.raises(ValueError, match="Time-dependent"):
        PDE(system, (0, 0), (tdbc, bc)).solve()
    assert "grid shapes" in repr(PDE(system, (0, 0), (bc, None)))


def test_single_equation_checks_after_refactoring():
    x = np.linspace(0, 1, 11)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = _dirichlet(x.shape, np.zeros(11))
    np.testing.assert_allclose(PDE(d2, 2, bc).solve(), x**2 - x, atol=1e-12)
    with pytest.raises(ValueError, match="right hand side has shape"):
        PDE(d2, np.zeros(5), bc).solve()
    tdbc = BoundaryConditions(x.shape)
    tdbc[0] = lambda t: t
    with pytest.raises(ValueError, match="Time-dependent"):
        PDE(d2, 0, tdbc).solve()


def _stokes(n, lid=None):
    """Stokes flow on a MAC grid with one layer of ghost points around the
    unit square, for the manufactured solution or the lid-driven cavity."""
    pi = np.pi
    h = 1 / n
    nodes = np.arange(-1, n + 2) * h
    cells = (np.arange(-1, n + 1) + 0.5) * h
    U = np.meshgrid(nodes, cells, indexing="ij")
    V = np.meshgrid(cells, nodes, indexing="ij")
    P = np.meshgrid(cells, cells, indexing="ij")
    exact = (
        pi * np.sin(pi * U[0]) ** 2 * np.sin(2 * pi * U[1]),
        -pi * np.sin(2 * pi * V[0]) * np.sin(pi * V[1]) ** 2,
        np.cos(pi * P[0]) * np.cos(pi * P[1]),
    )
    x, y = U
    lap_u = 2 * pi**3 * np.cos(2 * pi * x) * np.sin(2 * pi * y) - 4 * pi**3 * np.sin(
        pi * x
    ) ** 2 * np.sin(2 * pi * y)
    x, y = V
    lap_v = 4 * pi**3 * np.sin(2 * pi * x) * np.sin(pi * y) ** 2 - 2 * pi**3 * np.sin(
        2 * pi * x
    ) * np.cos(2 * pi * y)
    fx = -lap_u - pi * np.sin(pi * U[0]) * np.cos(pi * U[1])
    fy = -lap_v - pi * np.cos(pi * V[0]) * np.sin(pi * V[1])
    if lid is not None:
        fx, fy = 0 * fx, 0 * fy

    lap = Diff(0, h) ** 2 + Diff(1, h) ** 2
    stokes = BlockOperator(
        [
            [-lap, None, Diff(0, h, to="nodes")],
            [None, -lap, Diff(1, h, to="nodes")],
            [Diff(0, h, to="midpoints"), Diff(1, h, to="midpoints"), None],
        ]
    )
    bu = BoundaryConditions(U[0].shape)
    bu[:, 0] = Identity() + h / 2 * Diff(1, h), 0
    bu[:, -1] = Identity() - h / 2 * Diff(1, h), 0 if lid is None else lid
    bu[[0, 1, -2, -1], :] = 0
    bv = BoundaryConditions(V[0].shape)
    bv[0, :] = Identity() + h / 2 * Diff(0, h), 0
    bv[-1, :] = Identity() - h / 2 * Diff(0, h), 0
    bv[:, [0, 1, -2, -1]] = 0
    bp = BoundaryConditions(P[0].shape)
    bp[[0, -1], :] = 0
    bp[:, [0, -1]] = 0
    pde = PDE(stokes, (fx, fy, 0), (bu, bv, bp))
    return pde, exact, h


def test_stokes_on_a_mac_grid():
    errors = []
    for n in (16, 32):
        pde, exact, h = _stokes(n)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            u, v, p = pde.solve(pin=(2, (1, 1), exact[2][1, 1]))
        inner = (slice(1, -1), slice(1, -1))
        divergence = Diff(0, h, to="midpoints")(u) + Diff(1, h, to="midpoints")(v)
        assert np.abs(divergence[inner]).max() < 1e-11
        errors.append([np.abs(a - b)[inner].max() for a, b in zip((u, v, p), exact)])
    orders = np.log2(np.array(errors[0]) / np.array(errors[1]))
    assert np.all(orders > 1.8), orders


def test_stokes_without_pin_is_singular():
    pde, exact, h = _stokes(8)
    with pytest.warns(RuntimeWarning, match="singular"):
        pde.solve()


def test_pin_fixes_the_constant_of_a_neumann_problem():
    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    bc = BoundaryConditions((n,))
    bc[0] = Diff(0, h), 0
    bc[-1] = Diff(0, h), 0
    f = -(np.pi**2) * np.cos(np.pi * x)
    u = PDE(d2, f, bc).solve(pin=(20, 5.0))
    assert u[20] == pytest.approx(5.0)
    assert np.abs(u - (np.cos(np.pi * x) + 5.0)).max() < 1e-2

    # several points of a 2D grid, and an iterative solver
    shape = (21, 21)
    bc2 = BoundaryConditions(shape)
    bc2[0, :] = Diff(0, 0.05), 0
    bc2[-1, :] = Diff(0, 0.05), 0
    bc2[:, 0] = Diff(1, 0.05), 0
    bc2[:, -1] = Diff(1, 0.05), 0
    u2 = PDE(Laplacian(h=[0.05, 0.05]), 0.0, bc2).solve(pin=[((10, 10), 1.0)])
    np.testing.assert_allclose(u2, 1.0, atol=1e-10)
    u3 = PDE(Laplacian(h=[0.05, 0.05]), 0.0, bc2).solve(
        "gmres", pin=((10, 10), 1.0), preconditioner="ilu", rtol=1e-10
    )
    np.testing.assert_allclose(u3, 1.0, atol=1e-8)


def test_pin_input_validation():
    pde, exact, h = _stokes(4)
    with pytest.raises(ValueError, match=r"\(field, index, value\)"):
        pde.solve(pin=((1, 1), 0.0))
    with pytest.raises(ValueError, match="fields 0 to 2"):
        pde.solve(pin=(3, (1, 1), 0.0))
    with pytest.raises(ValueError, match="not a point of the grid"):
        pde.solve(pin=(2, (10, 1), 0.0))
    with pytest.raises(ValueError, match="not a point of the grid"):
        pde.solve(pin=(2, (1,), 0.0))
    with pytest.raises(ValueError, match="has a boundary condition"):
        pde.solve(pin=(2, (0, 1), 0.0))

    bc = BoundaryConditions((11,))
    bc[0] = 0
    bc[-1] = 0
    scalar = PDE(Diff(0, 0.1) ** 2, 1.0, bc)
    with pytest.raises(ValueError, match=r"\(index, value\)"):
        scalar.solve(pin=(0, 5, 1.0))
    with pytest.raises(ValueError, match=r"\(index, value\)"):
        scalar.solve(pin=[5, 1.0])
    with pytest.raises(ValueError, match="has a boundary condition"):
        scalar.solve(pin=(-1, 1.0))
    u = scalar.solve(pin=(5, 2.0j))
    assert u[5] == 2.0j
