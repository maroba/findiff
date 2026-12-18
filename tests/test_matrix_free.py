"""Operators without matrices: adjoints, LinearOperators, matrix-free solves."""

import warnings

import numpy as np
import pytest
from scipy.sparse.linalg import eigs, lsqr

from findiff import (
    PDE,
    TVD,
    BlockOperator,
    BoundaryConditions,
    CompactScheme,
    Convection,
    Diff,
    Dissipation,
    DivGrad,
    FastPoisson,
    Filter,
    FractionalDiff,
    Identity,
    Laplacian,
    MehrstellenLaplacian,
)
from findiff.matrix_free import _input_shape

RNG = np.random.default_rng(7)

x = np.linspace(0, 1, 13)
y = np.linspace(0, 2, 11) ** 1.5  # non-uniform
h = x[1] - x[0]
X, Y = np.meshgrid(x, y, indexing="ij")
SHAPE = X.shape

OPERATORS = {
    "sum": Diff(0, h) ** 2 + Diff(1, y) ** 2,
    "variable": (1 + X) * Diff(0, h) + np.sin(Y) * Diff(1, y, acc=4) ** 2,
    "product": Diff(0, h) * Diff(1, y) * (X * Y),
    "complex": (1 + 1j * X) * Diff(0, h, periodic=True, acc=6) + 2j * Identity(),
    "centered": Diff(0, h, acc=6, boundary="centered") ** 2,
    "upwind": Diff(0, h, upwind=1.0, acc=3),
    "upwind field": Diff(0, h, upwind=X - 0.5, acc=1),
    "Laplacian": Laplacian(h=[h, 0.2], acc=4),
    "DivGrad": DivGrad(1 + X, h=[h, 0.2]),
    "Convection": Convection([np.ones(SHAPE), X], h=[h, 0.2]),
    "staggered": Diff(0, h, to="midpoints"),
    "staggered twice": Diff(0, h, to="nodes") * Diff(0, h, to="midpoints"),
    "filter": Filter(1) + 3 * Diff(0, h) ** 2,
    "dissipation": Dissipation(0, h),
    "Mehrstellen": MehrstellenLaplacian(h=[h, h]),
    "fractional": FractionalDiff(0, 0.5, h),
    "compact": Diff(
        1,
        h,
        scheme=CompactScheme(
            deriv=1, left={-1: 1 / 4, 0: 1, 1: 1 / 4}, right=[-1, 0, 1]
        ),
    ),
    "power": (Diff(0, h) + X * Identity()) ** 2,
}


def _random(shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_adjoint_dot_product(name):
    L = OPERATORS[name]
    out = L.output_shape(SHAPE)
    u, v = _random(SHAPE), _random(out)
    adjoint = L.adjoint()
    left, right = np.vdot(L(u), v), np.vdot(u, adjoint(v))
    assert abs(left - right) <= 1e-12 * abs(left)
    # the adjoint is the conjugate transpose of the matrix
    matrix = L.matrix(SHAPE)
    np.testing.assert_allclose(
        adjoint(v).reshape(-1), matrix.conj().T @ v.reshape(-1), atol=1e-9
    )
    assert adjoint.output_shape(out) == SHAPE
    np.testing.assert_allclose(
        adjoint.matrix(out).toarray(), matrix.conj().T.toarray(), atol=1e-12
    )
    assert adjoint.adjoint() is L
    # the adjoint of the adjoint
    np.testing.assert_allclose(adjoint.adjoint()(u), L(u))
    np.testing.assert_allclose(adjoint.adjoint().adjoint()(v), adjoint(v), atol=1e-12)


def test_adjoint_in_three_dimensions_and_of_combinations():
    shape = (6, 7, 8)
    z = np.linspace(0, 1, 8)
    L = Diff(2, z[1] - z[0]) * Diff(0, 0.1) + Laplacian(h=[0.1, 0.2, z[1] - z[0]])
    combined = L.adjoint() + 2 * Identity()  # an adjoint in an expression
    u, v = _random(shape), _random(shape)
    assert np.vdot(L(u), v) == pytest.approx(np.vdot(u, L.adjoint()(v)))
    np.testing.assert_allclose(combined(v), L.adjoint()(v) + 2 * v)
    # the adjoint of an expression that contains an adjoint
    np.testing.assert_allclose(combined.adjoint()(u), L(u) + 2 * u, atol=1e-12)
    assert str(L.adjoint()).endswith(")*")
    assert L.adjoint()._output_shift(shape) == (0, 0, 0)
    stag = Diff(0, 0.1, to="midpoints")
    assert stag.adjoint()._output_shift((5, 4)) == (-0.5, 0)


def test_adjoint_of_nonlinear_operators_is_refused():
    with pytest.raises(ValueError, match="linear operator"):
        TVD(0, h).adjoint()
    with pytest.raises(ValueError, match="linear operator"):
        (TVD(0, h) + Diff(1, h)).aslinearoperator(SHAPE)


def test_input_shape():
    assert _input_shape(Diff(0, h, to="midpoints"), (12, 11)) == (13, 11)
    assert _input_shape(Diff(0, h, to="nodes"), (14, 11)) == (13, 11)
    with pytest.raises(ValueError, match="No grid"):
        _input_shape(Diff(0, h, to="midpoints"), (10, 0))


def test_linear_operator():
    L = OPERATORS["complex"]
    A = L.aslinearoperator(SHAPE)
    assert A.shape == (X.size, X.size)
    assert A.dtype == complex
    u, v = _random(SHAPE), _random(SHAPE)
    np.testing.assert_allclose(A @ u.reshape(-1), L(u).reshape(-1))
    np.testing.assert_allclose(
        A.rmatvec(v.reshape(-1)), L.matrix(SHAPE).conj().T @ v.reshape(-1)
    )
    real = OPERATORS["variable"].aslinearoperator(SHAPE)
    assert real.dtype == float
    # non-square for staggered operators
    stag = Diff(0, h, to="midpoints").aslinearoperator(SHAPE)
    assert stag.shape == ((SHAPE[0] - 1) * SHAPE[1], X.size)
    # least squares needs the adjoint: recover u from its differences and
    # its value at one end
    xs = np.linspace(0, 1, 30)
    D = (Diff(0, xs[1] - xs[0], to="midpoints")).aslinearoperator(xs.shape)
    u = np.sin(3 * xs)
    solution = lsqr(D, D @ u, atol=1e-14, btol=1e-14, iter_lim=2000)[0]
    solution += u[0] - solution[0]
    np.testing.assert_allclose(solution, u, atol=1e-8)
    # eigenvalues without a matrix
    xp = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    lap = (Diff(0, xp[1] - xp[0], periodic=True) ** 2).aslinearoperator(xp.shape)
    values = eigs(lap, k=3, which="SM", return_eigenvectors=False)
    np.testing.assert_allclose(np.sort(np.abs(values)), [0, 1, 1], atol=1e-3)


def _problem(n=33):
    xs = np.linspace(0, 1, n)
    step = xs[1] - xs[0]
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    L = Diff(0, step) ** 2 + (1 + XX) * Diff(1, step) ** 2 + Diff(0, step)
    bc = BoundaryConditions(XX.shape)
    bc[0, :] = np.sin(xs)
    bc[-1, :] = Diff(0, step), 1.0
    bc[:, 0] = 0
    bc[:, -1] = Identity() + 0.5 * Diff(1, step), 2.0
    return L, np.exp(XX) * np.cos(3 * YY), bc, step


def test_matrix_free_solve_agrees_with_the_matrix():
    L, f, bc, step = _problem()
    direct = PDE(L, f, bc).solve()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        u = PDE(L, f, bc).solve(
            solver="gmres", matrix_free=True, rtol=1e-12, maxiter=5000, restart=200
        )
        np.testing.assert_allclose(u, direct, atol=1e-8)
        # with a preconditioner that needs no matrix either
        M = FastPoisson(f.shape, step).aslinearoperator()
        u = PDE(L, f, bc).solve(
            solver="bicgstab", matrix_free=True, preconditioner=M, rtol=1e-12, x0=f
        )
        np.testing.assert_allclose(u, direct, atol=1e-9)
        # a callable solver gets the LinearOperator
        u = PDE(L, f, bc).solve(
            solver=lambda A, b: lsqr(A, b, atol=1e-15, btol=1e-15, iter_lim=50000)[0],
            matrix_free=True,
        )
        np.testing.assert_allclose(u, direct, atol=1e-6)


def test_matrix_free_with_pin_and_complex_values():
    xs = np.linspace(0, 1, 21)
    step = xs[1] - xs[0]
    bc = BoundaryConditions(xs.shape)
    bc[0] = Diff(0, step), 0
    bc[-1] = Diff(0, step), 0
    f = np.cos(np.pi * xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = PDE(Diff(0, step) ** 2, f, bc).solve(pin=(10, 1.0))
        u = PDE(Diff(0, step) ** 2, f, bc).solve(
            solver="gmres", matrix_free=True, pin=(10, 1.0), rtol=1e-13, restart=50
        )
    np.testing.assert_allclose(u, direct, atol=1e-8)
    # complex coefficients
    L = Diff(0, step) ** 2 + (3 + 1j) * Identity()
    bc = BoundaryConditions(xs.shape)
    bc[0] = 1j
    bc[-1] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        u = PDE(L, f, bc).solve(
            solver="gmres", matrix_free=True, rtol=1e-13, restart=50
        )
    np.testing.assert_allclose(u, PDE(L, f, bc).solve(), atol=1e-9)


def test_matrix_free_checks():
    L, f, bc, step = _problem(9)
    pde = PDE(L, f, bc)
    for solver in (None, "direct", "multigrid", "fft"):
        with pytest.raises(ValueError, match="iterative solver"):
            pde.solve(solver=solver, matrix_free=True)
    with pytest.raises(ValueError, match="built from the matrix"):
        pde.solve(solver="gmres", matrix_free=True, preconditioner="ilu")
    with pytest.raises(ValueError, match="initial guess"):
        pde.solve(solver="gmres", matrix_free=True, x0=np.zeros(5))
    with pytest.raises(ValueError, match="same shape"):
        PDE(Diff(0, step, to="midpoints"), f, bc).solve(
            solver="gmres", matrix_free=True
        )
    system = BlockOperator([[L, None], [None, L]])
    with pytest.raises(ValueError, match="systems"):
        PDE(system, (f, f), (bc, bc)).solve(solver="gmres", matrix_free=True)
    # cg is warned about, as with the matrix
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.warns(RuntimeWarning, match="symmetric"):
            try:
                pde.solve(solver="cg", matrix_free=True, maxiter=5)
            except RuntimeError:
                pass
