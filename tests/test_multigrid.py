import inspect

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.sparse.linalg import gmres

from findiff import (
    PDE,
    BoundaryConditions,
    Diff,
    Identity,
    Laplacian,
    Multigrid,
    NonlinearPDE,
    TimeDependentPDE,
)
from findiff.multigrid import (
    _coarse_indices,
    _interpolation_1d,
    _Level,
    _multigrid_solver,
    _row_scale,
    _sparse_inverse,
)
from findiff.nonlinear import _linear_solver
from findiff.pde import _make_preconditioner


def zero_on_edges(shape, value=0):
    bc = BoundaryConditions(shape)
    if len(shape) == 1:
        bc[0], bc[-1] = value, value
    elif len(shape) == 2:
        bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = value, value, value, value
    else:
        for axis in range(len(shape)):
            for side in (0, -1):
                index = [slice(None)] * len(shape)
                index[axis] = side
                bc[tuple(index)] = value
    return bc


def system(pde):
    """The matrix with the boundary conditions, the right hand side and the
    rows of the boundary conditions of a PDE, as PDE.solve builds them."""
    captured = {}
    original = Multigrid.__init__

    def init(self, A, shape, **kwargs):
        captured["A"] = A
        captured["rows"] = kwargs.get("rows")
        original(self, A, shape, **kwargs)

    Multigrid.__init__ = init
    try:
        pde.solve(solver="multigrid")
    finally:
        Multigrid.__init__ = original
    return captured["A"], captured["rows"]


def poisson(n, ndim=2):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    grids = np.meshgrid(*[x] * ndim, indexing="ij")
    f = np.prod([np.sin(np.pi * (k + 1) * g) for k, g in enumerate(grids)], axis=0)
    return PDE(Laplacian(h=[h] * ndim), f, zero_on_edges(f.shape))


def mixed_problem(n):
    """Variable coefficients, a first derivative and Dirichlet, Neumann and
    inhomogeneous conditions."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    operator = (1 + X * Y) * Diff(0, h) ** 2 + Diff(1, h) ** 2 + 5 * X * Diff(0, h)
    bc = BoundaryConditions(X.shape)
    bc[0, :] = (Diff(0, h), 0)
    bc[-1, :] = 1
    bc[:, 0] = 0
    bc[:, -1] = (Diff(1, h), X[:, -1])
    return PDE(operator, np.sin(3 * X) * np.cos(2 * Y), bc)


def factors(norms):
    norms = np.asarray(norms)
    return norms[1:] / norms[:-1]


# --- building blocks ---


@pytest.mark.parametrize("n, expected", [(9, [0, 2, 4, 6, 8]), (8, [0, 2, 4, 6, 7])])
def test_coarse_indices_keep_both_ends(n, expected):
    assert list(_coarse_indices(n)) == expected


@pytest.mark.parametrize("n", [9, 10])
def test_interpolation_is_exact_for_linear_functions(n):
    coarse = _coarse_indices(n)
    P = _interpolation_1d(n, coarse)
    fine = np.arange(n, dtype=float)
    np.testing.assert_allclose(P @ (3 * coarse + 1.0), 3 * fine + 1)
    np.testing.assert_allclose(np.asarray(P.sum(axis=1)).ravel(), 1)


def test_sparse_inverse_inverts_blocks():
    B = sparse.block_diag(
        [
            sparse.csr_matrix([[2.0, 1.0], [1.0, 3.0]]),
            sparse.csr_matrix([[4.0]]),
            sparse.csr_matrix([[1.0, 2.0], [0, 1]]),
        ]
    )
    np.testing.assert_allclose(
        _sparse_inverse(B).toarray(), np.linalg.inv(B.toarray()), atol=1e-14
    )


def test_sparse_inverse_gives_up_on_large_or_singular_blocks():
    chain = sparse.diags([np.ones(10), np.ones(9)], [0, 1])
    assert _sparse_inverse(chain, largest=5) is None
    assert _sparse_inverse(sparse.csr_matrix([[1.0, 1.0], [1.0, 1.0]])) is None
    assert _sparse_inverse(sparse.csr_matrix([[1e-320, 0], [0, 1.0]])) is None


def test_row_scale_takes_size_and_sign_of_the_other_rows():
    A = sparse.diags([1.0, -400.0, -400.0, -400.0, 2.0])
    np.testing.assert_allclose(_row_scale(A, 5, [0, 4]), [-400, 1, 1, 1, -200])
    np.testing.assert_allclose(_row_scale(A, 5, None), [-400, 1, 1, 1, -200])
    np.testing.assert_allclose(_row_scale(sparse.diags([1.0, 1.0]), 2, [0, 1]), 1)


# --- the solver ---


@pytest.mark.parametrize("ndim, n", [(1, 257), (2, 65), (3, 17)])
def test_solves_poisson_like_the_direct_solver(ndim, n):
    pde = poisson(n, ndim)
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-10 * np.max(np.abs(expected))


@pytest.mark.parametrize("smoother", ["jacobi", "gauss-seidel"])
@pytest.mark.parametrize("cycle", ["V", "W"])
def test_convergence_factor_does_not_depend_on_the_grid(smoother, cycle):
    worst = []
    for n in (33, 65, 129):
        A, rows = system(poisson(n))
        multigrid = Multigrid(A, (n, n), smoother=smoother, cycle=cycle, rows=rows)
        b = A @ np.random.default_rng(1).standard_normal(n * n)
        multigrid.solve(b, rtol=1e-10)
        worst.append(np.max(factors(multigrid.residual_norms)))
    assert max(worst) < 0.2
    assert max(worst) - min(worst) < 0.05


def test_neumann_rows_are_eliminated():
    pde = mixed_problem(65)
    A, rows = system(pde)
    multigrid = Multigrid(A, (65, 65), rows=rows)
    assert multigrid.grids[0] == (63, 63)
    b = A @ np.random.default_rng(2).standard_normal(65 * 65)
    x = multigrid.solve(b, rtol=1e-12)
    assert np.max(factors(multigrid.residual_norms)) < 0.3
    np.testing.assert_allclose(A @ x, b, atol=1e-8 * np.max(np.abs(b)))
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-9


def test_boundary_rows_inside_the_grid_are_scaled_instead():
    pde = poisson(65)
    pde.bcs[32, 32] = 1
    A, rows = system(pde)
    multigrid = Multigrid(A, (65, 65), rows=rows)
    assert multigrid.grids[0] == (65, 65)
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-9


def test_without_rows_the_boundary_rows_are_found_by_their_size():
    A, _ = system(poisson(65))
    b = A @ np.ones(65 * 65)
    x = Multigrid(A, (65, 65)).solve(b, rtol=1e-12)
    np.testing.assert_allclose(x, 1, atol=1e-9)


def test_non_uniform_grid_and_anisotropic_shape():
    x = np.linspace(0, 1, 57) ** 1.5
    y = np.linspace(0, 2, 120)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pde = PDE(
        Diff(0, x) ** 2 + Diff(1, y) ** 2, np.ones_like(X), zero_on_edges(X.shape)
    )
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-9 * np.max(np.abs(expected))


@pytest.mark.parametrize("smoother", ["jacobi", "gauss-seidel"])
def test_complex_systems(smoother):
    x = np.linspace(0, 1, 65)
    h = x[1] - x[0]
    bc = zero_on_edges((65, 65))
    bc[:, -1] = 1j
    pde = PDE(Laplacian(h=[h, h]) - (1 + 1j) * Identity(), np.ones((65, 65)), bc)
    expected = pde.solve()
    u = pde.solve(solver="multigrid", smoother=smoother, rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-10


def test_real_matrix_with_complex_right_hand_side():
    A, rows = system(poisson(33))
    multigrid = Multigrid(A, (33, 33), rows=rows, smoother="gauss-seidel")
    b = A @ (np.ones(33 * 33) * (1 + 2j))
    np.testing.assert_allclose(multigrid.solve(b, rtol=1e-12), 1 + 2j, atol=1e-9)


def test_periodic_axes_without_boundary_conditions():
    x = np.linspace(0, 1, 64, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    operator = (
        Diff(0, h, periodic=True) ** 2 + Diff(1, h, periodic=True) ** 2 - Identity()
    )
    pde = PDE(operator, np.cos(2 * np.pi * X), BoundaryConditions(X.shape))
    expected = pde.solve()
    assert np.max(np.abs(pde.solve(solver="multigrid") - expected)) < 1e-9


def test_start_value_and_shape_of_the_result():
    pde = poisson(33)
    expected = pde.solve()
    A, rows = system(pde)
    multigrid = Multigrid(A, (33, 33), rows=rows)
    b = (A @ expected.reshape(-1)).reshape(33, 33)
    u = multigrid.solve(b, x0=expected)
    assert u.shape == (33, 33)
    assert len(multigrid.residual_norms) == 1
    u = pde.solve(solver="multigrid", x0=expected, tol=1e-6)
    np.testing.assert_allclose(u, expected, atol=1e-12)


def test_one_cycle_and_preconditioner():
    A, rows = system(poisson(65))
    multigrid = Multigrid(A, (65, 65), rows=rows)
    b = A @ np.ones(65 * 65)
    once = multigrid.cycle(b)
    twice = multigrid.cycle(b, once)
    assert np.linalg.norm(A @ twice - b) < 0.2 * np.linalg.norm(A @ once - b)
    count = []
    # SciPy before 1.12 calls the tolerance `tol`
    tolerance = "rtol" if "rtol" in inspect.signature(gmres).parameters else "tol"
    x, info = gmres(
        A,
        b,
        M=multigrid.aslinearoperator(),
        **{tolerance: 1e-10},
        callback=lambda r: count.append(r),
        callback_type="pr_norm",
    )
    assert info == 0 and len(count) < 15
    np.testing.assert_allclose(x, 1, atol=1e-8)


def test_grids_and_repr():
    A, rows = system(poisson(65))
    multigrid = Multigrid(A, (65, 65), rows=rows, coarsest=10)
    assert multigrid.grids == [(63, 63), (32, 32), (17, 17), (9, 9), (5, 5), (3, 3)]
    assert repr(multigrid) == (
        "Multigrid(6 grids from (63, 63) to (3, 3), jacobi, V-cycle)"
    )


@pytest.mark.parametrize("solver", ["gmres", "bicgstab"])
def test_preconditioner_of_krylov_solvers(solver):
    pde = mixed_problem(65)
    expected = pde.solve()
    u = pde.solve(solver=solver, preconditioner="multigrid", rtol=1e-10, maxiter=50)
    assert np.max(np.abs(u - expected)) < 1e-7


def test_indefinite_problems_need_a_krylov_solver():
    x = np.linspace(0, 1, 65)
    h = x[1] - x[0]
    pde = PDE(
        Laplacian(h=[h, h]) + 400 * Identity(),
        np.ones((65, 65)),
        zero_on_edges((65, 65)),
    )
    with pytest.raises(RuntimeError, match="preconditioner='multigrid'"):
        with np.errstate(over="ignore", invalid="ignore"):
            pde.solve(solver="multigrid")
    u = pde.solve(solver="gmres", preconditioner="multigrid", rtol=1e-12, maxiter=200)
    assert np.max(np.abs(u - pde.solve())) < 1e-9


def convection(n, speed):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    return PDE(
        Laplacian(h=[h, h]) + speed * Diff(0, h),
        np.ones((n, n)),
        zero_on_edges((n, n)),
    )


def test_coarsening_stops_where_the_smoother_would_amplify_the_error():
    # The mesh Peclet number 200 h is 1.6 on the finest grid and doubles on
    # each coarser one.
    pde = convection(129, 200)
    A, rows = system(pde)
    multigrid = Multigrid(A, (129, 129), rows=rows)
    assert multigrid.grids == [(127, 127), (64, 64)]
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-10 * np.max(np.abs(expected))


def test_unresolved_convection_is_refused():
    with pytest.raises(ValueError, match="Peclet"):
        convection(65, 1000).solve(solver="multigrid")


def test_slow_convergence_is_reported():
    with pytest.raises(RuntimeError, match="did not converge in 2 cycles"):
        poisson(65).solve(solver="multigrid", rtol=1e-14, maxiter=2)


# --- errors ---


def test_rejects_high_order_stencils_at_the_boundary():
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    pde = PDE(
        Diff(0, h, acc=4) ** 2 + Diff(1, h, acc=4) ** 2,
        np.ones((33, 33)),
        zero_on_edges((33, 33)),
    )
    with pytest.raises(ValueError, match=r"grid point \(1, 1\).*accuracy order 2"):
        pde.solve(solver="multigrid")


def test_rejects_zero_diagonal():
    A = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="zeros on its diagonal"):
        Multigrid(A, (2,))
    # also on a coarse grid
    with pytest.raises(ValueError, match="zeros on its diagonal"):
        _Level(A, (2,), 0.5)


def test_rejects_singular_problems():
    with pytest.raises(ValueError, match="singular"):
        Multigrid(sparse.csr_matrix(np.ones((2, 2))), (2,))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"smoother": "sor"}, "Unknown smoother"),
        ({"cycle": "F"}, "Unknown cycle"),
        ({"presmooth": 0, "postsmooth": 0}, "at least one smoothing"),
        ({"presmooth": -1}, "at least one smoothing"),
    ],
)
def test_rejects_bad_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Multigrid(sparse.identity(16), (4, 4), **kwargs)


def test_rejects_matrix_of_the_wrong_size():
    with pytest.raises(ValueError, match=r"grid of shape \(4, 4\)"):
        Multigrid(sparse.identity(15), (4, 4))


def test_rtol_and_tol_together():
    with pytest.raises(ValueError, match="only one of"):
        poisson(17).solve(solver="multigrid", rtol=1e-8, tol=1e-8)
    with pytest.raises(ValueError, match="only one of"):
        _multigrid_solver((4,), None, {"rtol": 1e-8, "tol": 1e-8})


def test_preconditioner_needs_a_grid():
    with pytest.raises(ValueError, match="'ilu', 'multigrid'"):
        _make_preconditioner(sparse.identity(4), "multigrid")
    with pytest.raises(ValueError, match="not available"):
        _linear_solver("multigrid", {})
    with pytest.raises(ValueError, match="not available"):
        _linear_solver("gmres", {"preconditioner": "multigrid"})


# --- time steps and Newton steps ---


def heat(n=33):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    return TimeDependentPDE(
        Laplacian(h=[h, h]), u0, zero_on_edges(X.shape), np.linspace(0, 0.05, 26)
    )


@pytest.mark.parametrize("method", ["crank-nicolson", "backward-euler"])
def test_implicit_time_steps(method):
    pde = heat()
    expected = pde.solve(method=method)
    u = pde.solve(method=method, solver="multigrid", tol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-12)
    u = pde.solve(method=method, solver="gmres", preconditioner="multigrid", rtol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-10)


def test_not_for_time_steps_of_second_order_in_time():
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    u0 = np.sin(np.pi * x)
    pde = TimeDependentPDE(
        Diff(0, h) ** 2, u0, zero_on_edges(x.shape), np.linspace(0, 0.1, 11), v0=0 * x
    )
    with pytest.raises(ValueError, match="second order in time"):
        pde.solve(method="crank-nicolson", solver="multigrid")
    with pytest.raises(ValueError, match="second order in time"):
        pde.solve(method="crank-nicolson", solver="gmres", preconditioner="multigrid")


def test_newton_steps():
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    laplacian = Laplacian(h=[h, h])
    pde = NonlinearPDE(
        lambda u: laplacian(u) + 3 * np.exp(u),
        np.zeros((33, 33)),
        zero_on_edges((33, 33)),
    )
    expected = pde.solve(0)
    u = pde.solve(0, solver="multigrid", rtol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-12)
    u = pde.solve(0, solver="gmres", preconditioner="multigrid", rtol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-12)


def test_nonlinear_time_steps():
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    laplacian = Laplacian(h=[h, h])
    pde = TimeDependentPDE(
        lambda u: laplacian(u) + u - u**3,
        0.5 * np.sin(np.pi * X) * np.sin(np.pi * Y),
        zero_on_edges(X.shape),
        np.linspace(0, 0.05, 11),
    )
    expected = pde.solve(method="backward-euler")
    u = pde.solve(method="backward-euler", solver="multigrid", rtol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-11)


def test_multigrid_solver_keeps_the_grids_of_a_matrix():
    A, rows = system(poisson(33))
    solve = _multigrid_solver((33, 33), rows, {"tol": 1e-12, "x0": None})
    b = A @ np.ones(33 * 33)
    np.testing.assert_allclose(solve(A, b), 1, atol=1e-9)
    np.testing.assert_allclose(solve(A, 2 * b), 2, atol=1e-9)


def test_rows_that_cannot_be_eliminated_are_scaled():
    # the condition of the first point is u_1 = 0, so B_bb is singular, and
    # the rows stay; then the zero on the diagonal is found
    A = sparse.lil_matrix((Diff(0, 1.0) ** 2).matrix((9,)))
    A[0, :] = 0
    A[0, 1] = 1
    A[8, :] = 0
    A[8, 8] = 1
    with pytest.raises(ValueError, match="zeros on its diagonal"):
        Multigrid(A.tocsr(), (9,), rows=[0, 8])


def test_only_boundary_rows():
    multigrid = Multigrid(sparse.identity(16), (4, 4), rows=np.arange(16))
    np.testing.assert_allclose(multigrid.solve(np.arange(16.0)), np.arange(16.0))


def test_exact_smoother():
    # Jacobi with weight 1 solves a diagonal system in one sweep
    multigrid = Multigrid(2 * sparse.identity(400), (20, 20), omega=1)
    np.testing.assert_allclose(multigrid.solve(np.ones(400)), 0.5)


def test_axes_too_short_to_coarsen():
    x = np.linspace(0, 1, 129)
    y = np.linspace(0, 1, 4)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pde = PDE(
        Diff(0, x[1]) ** 2 + Diff(1, y[1]) ** 2,
        np.ones_like(X),
        zero_on_edges(X.shape),
    )
    A, rows = system(pde)
    assert Multigrid(A, X.shape, rows=rows).grids[:2] == [(127, 2), (64, 2)]
    expected = pde.solve()
    assert np.max(np.abs(pde.solve(solver="multigrid") - expected)) < 1e-9


def test_row_scale_for_imaginary_diagonals():
    A = sparse.diags([2.0, 1j, 1j, 1j])
    np.testing.assert_allclose(_row_scale(A, 4, [0]), [0.5, 1, 1, 1])
