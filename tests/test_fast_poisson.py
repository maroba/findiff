"""Fast solvers with the Fourier and sine transforms."""

import warnings

import numpy as np
import pytest
from scipy import sparse

from findiff import (
    PDE,
    BlockOperator,
    BoundaryConditions,
    Diff,
    FastPoisson,
    Identity,
    Laplacian,
    NonlinearPDE,
    TimeDependentPDE,
)
from findiff.fast_poisson import _MatrixSolver


def _dirichlet(shape, values):
    """Dirichlet conditions with the given values on all faces."""
    bc = BoundaryConditions(shape)
    for axis in range(len(shape)):
        for side in (0, -1):
            index = [slice(None)] * len(shape)
            index[axis] = side
            bc[tuple(index)] = values[tuple(index)]
    return bc


def _grid(*sizes, periodic=()):
    axes = [
        np.linspace(0, 1, n, endpoint=k not in periodic) for k, n in enumerate(sizes)
    ]
    return axes, np.meshgrid(*axes, indexing="ij")


@pytest.mark.parametrize("sizes", [(41,), (33, 25), (9, 11, 13)])
def test_dirichlet_agrees_with_the_direct_solver(sizes):
    axes, X = _grid(*sizes)
    h = [a[1] - a[0] for a in axes]
    f = np.exp(X[0]) * np.cos(3 * X[-1])
    boundary = np.sin(sum(X)) + 1
    direct = PDE(Laplacian(h=h), f, _dirichlet(f.shape, boundary)).solve()
    fast = FastPoisson(f.shape, h).solve(f, boundary=boundary)
    assert np.abs(fast - direct).max() < 1e-10 * np.abs(direct).max()
    assert fast.shape == f.shape
    via_pde = PDE(Laplacian(h=h), f, _dirichlet(f.shape, boundary)).solve(solver="fft")
    assert np.abs(via_pde - direct).max() < 1e-10 * np.abs(direct).max()


@pytest.mark.parametrize("acc", [2, 4, 6])
def test_periodic_and_mixed_axes(acc):
    (x, y), (X, Y) = _grid(24, 30, periodic=(1,))
    hx, hy = x[1] - x[0], y[1] - y[0]
    f = np.sin(np.pi * X) * np.cos(2 * np.pi * Y)
    boundary = 1 + X * np.sin(2 * np.pi * Y)
    bc = BoundaryConditions(f.shape)
    bc[0, :] = boundary[0]
    bc[-1, :] = boundary[-1]
    L = Diff(0, hx) ** 2 + Diff(1, hy, periodic=True, acc=acc) ** 2
    direct = PDE(L, f, bc).solve()
    fast = FastPoisson(f.shape, (hx, hy), bc=("dirichlet", "periodic"), acc=2)
    if acc == 2:
        np.testing.assert_allclose(fast.solve(f, boundary), direct, atol=1e-11)
    np.testing.assert_allclose(PDE(L, f, bc).solve(solver="fft"), direct, atol=1e-11)


def test_measured_order():
    errors = {2: [], 4: []}
    for n in (32, 64):
        (x, y), (X, Y) = _grid(n, n, periodic=(0, 1))
        exact = np.sin(2 * np.pi * X) * np.cos(4 * np.pi * Y)
        f = -20 * np.pi**2 * exact
        for acc in errors:
            u = FastPoisson(X.shape, x[1] - x[0], bc="periodic", acc=acc).solve(f)
            errors[acc].append(np.abs(u - exact).max())
    for acc, (coarse, fine) in errors.items():
        assert np.log2(coarse / fine) == pytest.approx(acc, abs=0.1)
    # Dirichlet: second order
    measured = []
    for n in (33, 65):
        (x, y), (X, Y) = _grid(n, n)
        exact = np.sin(np.pi * X) * np.sinh(np.pi * Y) + X**2
        fp = FastPoisson(X.shape, x[1] - x[0])
        measured.append(np.abs(fp.solve(2 + 0 * X, boundary=exact) - exact).max())
    assert measured[1] < 1e-13 or np.log2(measured[0] / measured[1]) > 1.9


def test_general_constant_coefficient_operators():
    (x, y), (X, Y) = _grid(20, 16, periodic=(0, 1))
    h = x[1] - x[0]
    dx, dy = Diff(0, h, periodic=True), Diff(1, y[1] - y[0], periodic=True)
    f = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    bc = BoundaryConditions(X.shape)
    # mixed derivatives, first derivatives (not symmetric) and a shift
    for L in (
        dx**2 + dy**2 + 0.3 * dx * dy + 2 * dx - 5 * Identity(),
        dx**2 - 4 * Identity() + 1j * dy,
    ):
        direct = PDE(L, f, bc).solve()
        np.testing.assert_allclose(
            PDE(L, f, bc).solve(solver="fft"), direct, atol=1e-12
        )


def test_singular_periodic_problems():
    (x, y), (X, Y) = _grid(16, 16, periodic=(0, 1))
    h = x[1] - x[0]
    lap = Laplacian(h=[h, h], periodic=True)
    f = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    bc = BoundaryConditions(X.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = PDE(lap, f, bc).solve(pin=((3, 4), 1.5))
    u = PDE(lap, f, bc).solve(solver="fft", pin=((3, 4), 1.5))
    np.testing.assert_allclose(u, direct, atol=1e-12)
    assert u[3, 4] == pytest.approx(1.5)
    # without a pin: the solution of mean zero
    u = PDE(lap, f, bc).solve(solver="fft")
    assert abs(u.mean()) < 1e-14
    u = FastPoisson(X.shape, h, bc="periodic").solve(f)
    assert abs(u.mean()) < 1e-14
    # a right hand side with a mean has no solution
    with pytest.warns(RuntimeWarning, match="vanishing mean"):
        PDE(lap, f + 1, bc).solve(solver="fft")
    with pytest.warns(RuntimeWarning, match="vanishing mean"):
        FastPoisson(X.shape, h, bc="periodic").solve(f + 1)


def test_singular_dirichlet_problem_and_complex_preconditioner():
    (x,), (X,) = _grid(21)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    # d2 + lambda_1 has the eigenvalue 0, with the mode sin(pi x)
    shift = (2 / h * np.sin(np.pi * h / 2)) ** 2
    bc = _dirichlet(X.shape, 0 * X)
    with pytest.warns(RuntimeWarning, match="singular"):
        PDE(d2 + shift * Identity(), np.sin(np.pi * X), bc).solve(solver="fft")
    # a complex operator
    L = d2 + (5 + 20j) * Identity() + (1 + X) * Identity()
    direct = PDE(L, X + 0j, bc).solve()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        u = PDE(L, X + 0j, bc).solve(solver="gmres", preconditioner="fft", rtol=1e-12)
    np.testing.assert_allclose(u, direct, atol=1e-10)


def test_pin_checks():
    (x,), (X,) = _grid(21)
    h = x[1] - x[0]
    bc = _dirichlet(X.shape, 0 * X)
    with pytest.raises(ValueError, match="determined up to a constant"):
        PDE(Diff(0, h) ** 2, X, bc).solve(solver="fft", pin=(3, 1.0))
    (x,), (X,) = _grid(20, periodic=(0,))
    periodic = PDE(Diff(0, h, periodic=True) ** 2, np.sin(2 * np.pi * X), None)
    periodic.bcs = BoundaryConditions(X.shape)
    with pytest.raises(ValueError, match="single tuple"):
        periodic.solve(solver="fft", pin=[(1, 0.0), (2, 0.0)])
    with pytest.raises(ValueError, match="not a point of the grid"):
        periodic.solve(solver="fft", pin=(40, 0.0))
    with pytest.raises(ValueError, match="not a single point"):
        periodic.solve(solver="fft", pin=(slice(None), 0.0))


def test_unsuited_problems_are_explained():
    (x, y), (X, Y) = _grid(17, 17)
    h = x[1] - x[0]
    f = X * Y
    bc = _dirichlet(X.shape, 0 * X)
    cases = [
        (Diff(0, h) ** 2 + (1 + X) * Diff(1, h) ** 2, bc, "vary over the grid"),
        (
            Diff(0, h, acc=4) ** 2 + Diff(1, h, acc=4) ** 2,
            bc,
            "wider than 3 points",
        ),
        (Diff(0, h) + Diff(1, h) ** 2, bc, "not symmetric"),
    ]
    neumann = BoundaryConditions(X.shape)
    neumann[0, :] = Diff(0, h), 0
    neumann[-1, :] = 0
    neumann[:, 0] = 0
    neumann[:, -1] = 0
    cases.append((Laplacian(h=[h, h]), neumann, "not all of Dirichlet type"))
    partial = BoundaryConditions(X.shape)
    partial[0, :] = 0
    partial[-1, :] = 0
    partial[:, 0] = 0
    cases.append((Laplacian(h=[h, h]), partial, "whole faces"))
    for L, conditions, message in cases:
        with pytest.raises(ValueError, match=message):
            PDE(L, f, conditions).solve(solver="fft")
    # a non-uniform grid has varying coefficients
    xn = np.linspace(0, 1, 17) ** 2
    with pytest.raises(ValueError, match="not symmetric"):
        PDE(Diff(0, xn) ** 2, xn, _dirichlet(xn.shape, 0 * xn)).solve(solver="fft")
    with pytest.raises(ValueError, match="no options"):
        PDE(Laplacian(h=[h, h]), f, bc).solve(solver="fft", rtol=1e-8)
    system = BlockOperator([[Laplacian(h=[h, h]), None], [None, Laplacian(h=[h, h])]])
    with pytest.raises(ValueError, match="not available for systems"):
        PDE(system, (f, f), (bc, bc)).solve(solver="fft")
    with pytest.raises(ValueError, match="not available for systems"):
        PDE(system, (f, f), (bc, bc)).solve(solver="gmres", preconditioner="fft")
    with pytest.raises(ValueError, match="single grid function"):
        _MatrixSolver(sparse.eye(5), (4,), [])


def test_preconditioner():
    (x, y), (X, Y) = _grid(65, 65)
    h = x[1] - x[0]
    f = np.exp(X) * np.cos(3 * Y)
    bc = _dirichlet(X.shape, np.sin(X + Y))

    def iterations(L, preconditioner):
        count = [0]

        def callback(residual):
            count[0] += 1

        with warnings.catch_warnings():
            # old SciPy versions warn about the default of `atol`
            warnings.simplefilter("ignore", DeprecationWarning)
            u = PDE(L, f, bc).solve(
                solver="gmres",
                preconditioner=preconditioner,
                rtol=1e-11,
                callback=callback,
                callback_type="pr_norm",
                maxiter=2000,
            )
        return u, count[0]

    # variable coefficients: fewer iterations than ILU
    variable = Diff(0, h) ** 2 + (1 + X) * Diff(1, h) ** 2
    direct = PDE(variable, f, bc).solve()
    u, fft = iterations(variable, "fft")
    _, ilu = iterations(variable, "ilu")
    assert np.abs(u - direct).max() < 1e-9
    assert fft < ilu / 1.5
    # accuracy order 4: the stencils are narrowed to width 3
    high = Diff(0, h, acc=4) ** 2 + Diff(1, h, acc=4) ** 2
    u, count = iterations(high, "fft")
    assert np.abs(u - PDE(high, f, bc).solve()).max() < 1e-9
    assert count < 60
    # for a constant-coefficient problem, it is the exact inverse
    u, count = iterations(Laplacian(h=[h, h]), "fft")
    assert count <= 2


def test_time_dependent_and_nonlinear_problems():
    (x,), (X,) = _grid(64, periodic=(0,))
    h = x[1] - x[0]
    heat = Diff(0, h, periodic=True, acc=4) ** 2
    u0 = np.exp(np.sin(2 * np.pi * X))
    t = np.linspace(0, 0.01, 11)
    bc = BoundaryConditions(X.shape)
    direct = TimeDependentPDE(heat, u0, bc, t).solve()
    fast = TimeDependentPDE(heat, u0, bc, t).solve(solver="fft")
    np.testing.assert_allclose(fast, direct, atol=1e-12)
    for method in ("backward-euler", "bdf2", "imex-euler"):
        np.testing.assert_allclose(
            TimeDependentPDE(heat, u0, bc, t).solve(method, solver="fft"),
            TimeDependentPDE(heat, u0, bc, t).solve(method),
            atol=1e-12,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        preconditioned = TimeDependentPDE(heat, u0, bc, t).solve(
            solver="gmres", preconditioner="fft", rtol=1e-12
        )
    np.testing.assert_allclose(preconditioned, direct, atol=1e-10)
    with pytest.raises(ValueError, match="no options"):
        TimeDependentPDE(heat, u0, bc, t).solve(solver="fft", rtol=1e-8)
    with pytest.raises(ValueError, match="second order in time"):
        TimeDependentPDE(heat, u0, bc, t, v0=0 * u0).solve(solver="fft")
    system = BlockOperator([[heat, None], [None, heat]])
    with pytest.raises(ValueError, match="not available for systems"):
        TimeDependentPDE(system, (u0, u0), (bc, bc), t).solve(solver="fft")

    # Newton's method with the Jacobian preconditioned
    (x,), (X,) = _grid(51)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    bc = _dirichlet(X.shape, 0 * X)
    jacobian = dict(jacobian=lambda u: d2 + np.exp(u) * Identity())
    lhs = lambda u: d2(u) + np.exp(u)  # noqa: E731
    direct = NonlinearPDE(lhs, 0, bc, **jacobian).solve(0 * X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fast = NonlinearPDE(lhs, 0, bc, **jacobian).solve(
            0 * X, solver="gmres", preconditioner="fft", rtol=1e-12
        )
    np.testing.assert_allclose(fast, direct, atol=1e-9)


def test_fast_poisson_properties_and_checks():
    fp = FastPoisson((5, 6), (0.5, 0.25), bc=("dirichlet", "periodic"))
    assert fp.eigenvalues.shape == (3, 6)
    assert repr(fp) == (
        "FastPoisson(shape=(5, 6), h=(0.5, 0.25), bc=('dirichlet', 'periodic'), acc=2)"
    )
    assert repr(FastPoisson(7, 0.1)) == (
        "FastPoisson(shape=(7,), h=0.1, bc='dirichlet', acc=2)"
    )
    # the eigenvalues are those of the matrix
    x = np.linspace(0, 1, 9)
    matrix = (Diff(0, x[1] - x[0]) ** 2).matrix(x.shape).toarray()[1:-1, 1:-1]
    np.testing.assert_allclose(
        np.sort(FastPoisson(9, x[1] - x[0]).eigenvalues),
        np.sort(np.linalg.eigvalsh(matrix)),
    )
    for kwargs, message in [
        (dict(shape=(), h=0.1), "at least one axis"),
        (dict(shape=(5, 5), h=(0.1,)), "h has 1 values"),
        (dict(shape=5, h=-0.1), "positive"),
        (dict(shape=(5, 5), h=0.1, bc=("dirichlet",)), "bc has 1 entries"),
        (dict(shape=5, h=0.1, bc="neumann"), "Unknown boundary condition"),
        (dict(shape=5, h=0.1, acc=3), "positive even integer"),
        (dict(shape=5, h=0.1, acc=4), "need acc=2"),
        (dict(shape=2, h=0.1), "too small"),
        (dict(shape=4, h=0.1, bc="periodic", acc=4), "too small"),
    ]:
        with pytest.raises(ValueError, match=message):
            FastPoisson(**kwargs)
    with pytest.raises(ValueError, match="f has shape"):
        FastPoisson(5, 0.1).solve(np.zeros(6))
    # complex right hand sides
    f = np.arange(5.0) + 1j
    u = FastPoisson(5, 0.25).solve(f)
    np.testing.assert_allclose(u.real, FastPoisson(5, 0.25).solve(f.real), atol=1e-14)
    np.testing.assert_allclose(u.imag, FastPoisson(5, 0.25).solve(f.imag), atol=1e-14)
