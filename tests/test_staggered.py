import numpy as np
import pytest

from findiff import (
    PDE,
    BoundaryConditions,
    Diff,
    GridSizeError,
    Interpolation,
    TimeDependentPDE,
)


def _grid(n, periodic=False):
    if periodic:
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        h = x[1] - x[0]
        return x, x + h / 2, h
    x = np.linspace(0, 1, n)
    return x, 0.5 * (x[:-1] + x[1:]), x[1] - x[0]


def _order(errors, ns):
    return np.log(errors[0] / errors[1]) / np.log((ns[1] - 1) / (ns[0] - 1))


@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("to", ["midpoints", "nodes"])
@pytest.mark.parametrize("periodic", [False, True])
def test_first_derivative_converges_with_order_acc(acc, to, periodic):
    ns = (41, 81)
    errors = []
    for n in ns:
        nodes, mid, h = _grid(n, periodic)
        src, tgt = (nodes, mid) if to == "midpoints" else (mid, nodes)
        d_dx = Diff(0, h, acc=acc, periodic=periodic, to=to)
        result = d_dx(np.sin(3 * src))
        assert result.shape == tgt.shape
        errors.append(np.max(np.abs(result - 3 * np.cos(3 * tgt))))
    assert _order(errors, ns) > acc - 0.2


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize("to", ["midpoints", "nodes"])
def test_interpolation_and_higher_derivatives_converge(acc, to):
    ns = (41, 81)
    errors = {0: [], 2: [], 3: []}
    for n in ns:
        nodes, mid, h = _grid(n)
        src, tgt = (nodes, mid) if to == "midpoints" else (mid, nodes)
        f = np.sin(3 * src)
        d_dx = Diff(0, h, acc=acc, to=to)
        errors[0].append(np.max(np.abs((d_dx**0)(f) - np.sin(3 * tgt))))
        errors[2].append(np.max(np.abs((d_dx**2)(f) + 9 * np.sin(3 * tgt))))
        errors[3].append(np.max(np.abs((d_dx**3)(f) + 27 * np.cos(3 * tgt))))
    for deriv, errs in errors.items():
        assert _order(errs, ns) > acc - 0.3, deriv


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize("to", ["midpoints", "nodes"])
def test_non_uniform_grid(acc, to):
    ns = (41, 81)
    errors = []
    for n in ns:
        nodes = np.linspace(0, 1, n) ** 1.5
        mid = 0.5 * (nodes[:-1] + nodes[1:])
        src, tgt = (nodes, mid) if to == "midpoints" else (mid, nodes)
        d_dx = Diff(0, nodes, acc=acc, to=to)
        errors.append(np.max(np.abs(d_dx(np.sin(3 * src)) - 3 * np.cos(3 * tgt))))
    assert _order(errors, ns) > acc - 0.3


def test_two_point_stencil_at_midpoints_of_non_uniform_grid():
    # the midpoint lies exactly between two nodes, so two points suffice
    nodes = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    d_dx = Diff(0, nodes, to="midpoints")
    expected = np.diff(nodes**2) / np.diff(nodes)
    np.testing.assert_allclose(d_dx(nodes**2), expected)
    assert d_dx.matrix(5).getnnz(axis=1).max() == 2


def test_classic_coefficients():
    d4 = Diff(0, 1.0, acc=4, to="midpoints").matrix(10).toarray() * 24
    np.testing.assert_allclose(d4[3, 2:6], [1, -27, 27, -1])
    i4 = Interpolation(0, acc=4).matrix(10).toarray() * 16
    np.testing.assert_allclose(i4[3, 2:6], [-1, 9, 9, -1])
    d2 = Diff(0, 0.5, to="nodes").matrix(4).toarray()
    np.testing.assert_allclose(d2[1:-1], [[-2, 2, 0, 0], [0, -2, 2, 0], [0, 0, -2, 2]])


def test_exact_for_polynomials():
    x, xm, h = _grid(12)
    for acc in (2, 4, 6):
        d = Diff(0, h, acc=acc, to="midpoints")
        f = x**acc
        np.testing.assert_allclose(d(f), acc * xm ** (acc - 1), atol=1e-10)


@pytest.mark.parametrize("acc", [2, 4, 6])
def test_periodic_operators_are_adjoint(acc):
    n = 24
    h = 1 / n
    d_mid = Diff(0, h, acc=acc, periodic=True, to="midpoints").matrix(n)
    d_nodes = Diff(0, h, acc=acc, periodic=True, to="nodes").matrix(n)
    np.testing.assert_allclose((d_nodes + d_mid.T).toarray(), 0, atol=1e-12)


def test_staggered_laplacian_has_no_checkerboard_mode():
    n = 32
    h = 2 * np.pi / n
    checkerboard = (-1.0) ** np.arange(n)
    d = Diff(0, h, periodic=True)
    np.testing.assert_allclose(d(d(checkerboard)), 0, atol=1e-12)
    lap = Diff(0, h, periodic=True, to="nodes") * Diff(
        0, h, periodic=True, to="midpoints"
    )
    np.testing.assert_allclose(lap(checkerboard), -4 / h**2 * checkerboard)
    eigenvalues = np.linalg.eigvalsh(lap.matrix(n).toarray())
    assert np.sum(np.abs(eigenvalues) < 1e-8) == 1


def test_matrix_matches_application_in_two_dimensions():
    x = np.linspace(0, 1, 13)
    y = np.linspace(0, 2, 9) ** 1.2
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(X) * np.cos(Y)
    dx = Diff(0, x[1] - x[0], acc=4, to="midpoints")
    dy = Diff(1, y, to="midpoints")
    for op in (dx * dy, dy * dx, 2 * (dx * dy) - dy * dx):
        result = op(f)
        assert result.shape == op.output_shape(f.shape) == (12, 8)
        mat = op.matrix(f.shape)
        assert mat.shape == (result.size, f.size)
        np.testing.assert_allclose(mat @ f.ravel(), result.ravel(), atol=1e-11)
    for op, shape in ((dx, (12, 9)), (dy, (13, 8))):
        assert op(f).shape == op.output_shape(f.shape) == shape
        np.testing.assert_allclose(op.matrix(f.shape) @ f.ravel(), op(f).ravel())
    # mixed derivatives along different axes commute exactly
    np.testing.assert_allclose((dx * dy)(f), (dy * dx)(f), atol=1e-12)


def test_yee_grid_divergence_of_curl_vanishes():
    # 2D: H on the nodes, E on the edges, as in the Yee scheme
    n, m = 17, 13
    h = 0.1
    rng = np.random.default_rng(1)
    hz = rng.standard_normal((n, m))
    dx_mid = Diff(0, h, to="midpoints", acc=4)
    dy_mid = Diff(1, h, to="midpoints", acc=4)
    ex = dy_mid(hz)  # (n, m - 1)
    ey = -dx_mid(hz)  # (n - 1, m)
    div = dx_mid(ex) + dy_mid(ey)  # (n - 1, m - 1)
    assert np.max(np.abs(div)) < 1e-12 * np.max(np.abs(ex))


def test_operator_algebra_and_errors():
    x, xm, h = _grid(21)
    d_mid = Diff(0, h, to="midpoints")
    d_nodes = Diff(0, h, to="nodes")
    assert str(d_mid) == "d/dx[->midpoints]"
    assert str(d_mid**2) == "d2/dx2[->midpoints]"
    assert str(d_mid**0) == "I_x[->midpoints]"
    assert (d_mid * d_mid).order == 2
    assert d_mid.output_shape(21) == (20,)
    assert d_nodes.output_shape((20, 3)) == (21, 3)
    with pytest.raises(ValueError, match="different shapes"):
        (d_mid + Diff(0, h)).matrix(21)
    with pytest.raises(ValueError, match="eigenvalue"):
        d_mid.eigs(21)
    with pytest.raises(ValueError, match="`to`"):
        Diff(0, h, to="faces")
    with pytest.raises(ValueError, match="staggered"):
        Diff(0, h, to="nodes", compact=3, spectral=True)(np.ones(10))
    with pytest.raises(ValueError, match="staggered"):
        Diff(0, h, to="nodes", boundary="centered")
    with pytest.raises(ValueError, match="`to`"):
        Interpolation(0, to=None)
    with pytest.raises(GridSizeError):
        Diff(0, h, acc=6, to="midpoints")(np.ones(5))
    with pytest.raises(ValueError, match="midpoints"):
        Diff(0, x, to="nodes")(np.ones(21))
    with pytest.raises(ValueError, match="needs its period"):
        Diff(0, x, periodic=True, to="nodes")
    with pytest.raises(ValueError, match="21 midpoints"):
        Diff(0, x, period=10.0, to="nodes")(np.ones(20))


def test_estimate_error_and_accuracy_per_call():
    x, xm, h = _grid(41)
    d = Diff(0, h, to="midpoints")
    f = np.sin(3 * x)
    estimate = d.estimate_error(f)
    actual = np.abs(estimate.derivative - 3 * np.cos(3 * xm))
    np.testing.assert_allclose(estimate.error, actual, rtol=0.05)
    np.testing.assert_allclose(d(f, acc=4), Diff(0, h, acc=4, to="midpoints")(f))


def test_single_precision_and_integer_input():
    d = Diff(0, 1.0, to="midpoints")
    assert d(np.arange(5, dtype=np.float32)).dtype == np.float32
    np.testing.assert_allclose(d(np.arange(5)), 1)


def test_pde_with_staggered_laplacian():
    x = np.linspace(0, 1, 41)
    h = x[1] - x[0]
    lap = Diff(0, h, to="nodes") * Diff(0, h, to="midpoints")
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    u = PDE(lap, -(np.pi**2) * np.sin(np.pi * x), bc).solve()
    assert np.max(np.abs(u - np.sin(np.pi * x))) < 1e-3
    with pytest.raises(ValueError, match="PDE"):
        PDE(Diff(0, h, to="midpoints"), np.zeros(41), bc).solve()
    with pytest.raises(ValueError, match="time-dependent"):
        TimeDependentPDE(Diff(0, h, to="midpoints"), np.zeros(41), bc, [0, 1])


def test_set_grid_keeps_staggering():
    d = Diff(0, to="midpoints")
    d.set_grid({0: 0.5})
    np.testing.assert_allclose(d(np.arange(5.0) ** 2), [2, 6, 10, 14])


def test_interpolation_operators():
    x, xm, h = _grid(21)
    to_mid = Interpolation(0, h, acc=4)
    to_nodes = Interpolation(0, h, acc=4, to="nodes")
    round_trip = to_nodes * to_mid
    assert round_trip.output_shape(21) == (21,)
    np.testing.assert_allclose(round_trip(np.sin(x)), np.sin(x), atol=1e-5)
    # powers of an interpolation apply it repeatedly
    periodic = Interpolation(0, 1.0, periodic=True)
    np.testing.assert_allclose((periodic**2)(np.arange(4.0)), [1, 2, 2, 1])
    # an interpolation and a derivative are not merged into one operator
    d_mid = Diff(0, h, to="midpoints")
    assert not isinstance(d_mid**0 * d_mid, Diff)
    with pytest.raises(TypeError, match="periodic"):
        Interpolation(0, h, periodic=1)


def test_invalid_arguments_of_staggered_operators():
    with pytest.raises(TypeError, match="grid"):
        Diff(0, to="midpoints")(np.ones(5))
    with pytest.raises(ValueError, match="acc"):
        Diff(0, 1.0, acc=3, to="midpoints")(np.ones(5))
    with pytest.raises(ValueError, match="axis 1"):
        Diff(1, 1.0, to="midpoints")(np.ones(5))
    with pytest.raises(ValueError, match="arrays"):
        Diff(0, 1.0, to="midpoints")(5.0)


def test_stability_check_skips_staggered_derivatives():
    from findiff.ivp import _warn_if_unstable

    h = 0.1
    op = Interpolation(0, h, to="nodes", acc=6) * Diff(0, h, acc=6, to="midpoints") ** 2
    assert op.output_shape(21) == (21,)
    _warn_if_unstable(op, True, (21,))  # no error, no warning


# stencils on staggered grids


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("to", ["midpoints", "nodes"])
def test_stencils_match_operator(to, acc, periodic):
    x, x_mid, h = _grid(24, periodic)
    src = x if to == "midpoints" else x_mid
    if not periodic and to == "nodes":
        src = x_mid
    f = np.sin(src)
    d = Diff(0, h, periodic=periodic, to=to, acc=acc)
    stencils = d.stencil(f.shape)
    expected = d(f)
    assert stencils.output_shape == expected.shape
    np.testing.assert_allclose(stencils.apply_all(f), expected, atol=1e-12)
    for i in [0, 1, len(expected) // 2, -1]:
        np.testing.assert_allclose(stencils.apply(f, i), expected[i], atol=1e-12)
    with pytest.raises(IndexError):
        stencils.apply(f, len(expected))


def test_stencils_have_half_integer_offsets():
    h = 0.1
    stencils = Diff(0, h, to="midpoints", acc=4).stencil((20,))
    center = stencils.data[("C",)]
    assert list(center) == [(-1.5,), (-0.5,), (0.5,), (1.5,)]
    np.testing.assert_allclose(
        list(center.values()), np.array([1, -27, 27, -1]) / (24 * h)
    )
    assert list(stencils.data[("L",)]) == [(-0.5,), (0.5,), (1.5,), (2.5,), (3.5,)]
    # the first node lies half a cell below the first midpoint
    nodes = Diff(0, h, to="nodes").stencil((20,))
    assert list(nodes.data[("L",)]) == [(0.5,), (1.5,), (2.5,)]
    assert list(nodes.data[("C",)]) == [(-0.5,), (0.5,)]
    assert type(nodes.data[("C",)][(0.5,)]) is float


def test_stencils_2d_and_back_to_the_nodes():
    h = 0.1
    stencils = Diff(1, h, to="midpoints").stencil((6, 8))
    assert stencils.output_shape == (6, 7)
    assert stencils.data[("C", "C")] == {(0, -0.5): -10.0, (0, 0.5): 10.0}
    # to the midpoints and back: integer offsets again
    laplacian = Diff(0, h, to="nodes") * Diff(0, h, to="midpoints")
    stencils = laplacian.stencil((10,))
    assert list(stencils.data[("C",)]) == [(-1,), (0,), (1,)]
    np.testing.assert_allclose(
        list(stencils.data[("C",)].values()), np.array([1, -2, 1]) / h**2
    )


def test_stencils_of_sums_on_staggered_grids():
    x, x_mid, h = _grid(16, periodic=True)
    d_mid = Diff(0, h, periodic=True, to="midpoints")
    to_mid = d_mid**0
    stencils = (d_mid + 2 * to_mid).stencil((16,))
    assert set(stencils.data[("C",)]) == {(-0.5,), (0.5,)}
    d_nodes = Diff(0, h, periodic=True, to="nodes")
    with pytest.raises(ValueError, match="different points"):
        (d_mid + d_nodes).stencil((16,))


def test_no_stencils_for_compact_schemes():
    h = 0.1
    for d in [
        Diff(0, h, compact=3, acc=4),
        Diff(0, h, to="midpoints", compact=3, acc=6),
        Diff(0, h) + Diff(1, h, compact=3) ** 2,
    ]:
        with pytest.raises(NotImplementedError, match="matrix()"):
            d.stencil((12, 12))
