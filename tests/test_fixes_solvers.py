"""Regression tests for the solvers: multigrid with Neumann and Robin
conditions, sparsity patterns of Newton's method, boundary values, symmetric
Krylov solvers with preconditioners, embedded domains and the matrices that
PDE and the adjoint keep."""

import gc
import warnings
import weakref

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve

from findiff import (
    PDE,
    BoundaryConditions,
    Coef,
    Diff,
    EmbeddedDomain,
    Identity,
    Laplacian,
    Multigrid,
    NonlinearPDE,
)
from findiff.multigrid import _Elimination
from findiff.nonlinear import _Jacobian
from findiff.pde import _operator_state, _solve_iteratively, _with_boundary_rows

# --- multigrid with conditions on derivatives ---


def neumann_problem(shape, kind, g=0.0):
    """The Poisson equation with Dirichlet conditions, and conditions on the
    derivative on some faces."""
    axes = [np.linspace(0, 1, n) for n in shape]
    hs = [a[1] - a[0] for a in axes]
    bc = BoundaryConditions(shape)
    bc.set_boundary(0)
    if len(shape) == 1:
        if kind == "neumann":
            bc[-1] = Diff(0, hs[0]), g
        elif kind == "robin":
            bc[-1] = 1.0, Diff(0, hs[0]), 1.0, g
    elif kind == "neumann":
        bc[-1, 1:-1] = Diff(0, hs[0]), g
    elif kind == "robin":
        bc[-1, 1:-1] = 1.0, Diff(0, hs[0]), 1.0, g
    elif kind == "neumann on 3 faces":
        bc[-1, 1:-1] = Diff(0, hs[0]), g
        bc[1:-1, 0] = Diff(1, hs[1]), g
        bc[1:-1, -1] = Diff(1, hs[1]), g
    elif kind == "neumann on whole faces":
        # with the edges, where the rows of the conditions couple
        bc[-1, :] = Diff(0, hs[0]), g
        bc[:, 0] = Diff(1, hs[1]), g
    grids = np.meshgrid(*axes, indexing="ij")
    f = 1 + sum(np.sin(3 * x) for x in grids)
    return PDE(Laplacian(h=hs), f, bc)


def linear_system(pde):
    shape = tuple(pde.bcs.shape)
    rows = pde.bcs.row_inds()
    A = _with_boundary_rows(pde.lhs.matrix(shape), pde.bcs.lhs, rows)
    b = np.array(pde.rhs, dtype=float).reshape(-1)
    b[rows] = np.asarray(pde.bcs.rhs.tocsr()[rows].toarray()).reshape(-1)
    return sparse.csr_matrix(A), b, rows


def cycles(shape, kind):
    A, b, rows = linear_system(neumann_problem(shape, kind))
    multigrid = Multigrid(A, shape, rows=rows)
    multigrid.solve(b, rtol=1e-8)
    return len(multigrid.residual_norms) - 1


@pytest.mark.parametrize(
    "shape, kind",
    [
        ((2049,), "neumann"),  # 52 cycles without the row factors
        ((8193,), "neumann"),  # diverged
        ((8193,), "robin"),  # 32 cycles
        ((129, 129), "neumann on 3 faces"),  # 21 cycles
    ],
)
def test_multigrid_cycles_do_not_grow_with_neumann_and_robin_conditions(shape, kind):
    # 8 to 11 cycles, as with Dirichlet conditions, which take 9 or 10
    assert cycles(shape, kind) <= 15


def test_multigrid_cycles_with_dirichlet_conditions_stay_the_same():
    # 10 and 9 cycles, before and after
    assert cycles((2049,), "dirichlet") <= 12
    assert cycles((65, 65), "dirichlet") <= 11


def test_multigrid_convergence_factor_with_neumann_conditions_on_three_faces():
    worst = []
    for n in (33, 65, 97):
        A, _, rows = linear_system(neumann_problem((n, n), "neumann on 3 faces"))
        multigrid = Multigrid(A, (n, n), rows=rows)
        b = A @ np.random.default_rng(1).standard_normal(n * n)
        multigrid.solve(b, rtol=1e-10)
        norms = np.array(multigrid.residual_norms)
        worst.append(np.max(norms[1:] / norms[:-1]))
    # 0.12 on all three grids; it was 0.12, 0.14 and 0.44
    assert max(worst) < 0.2
    assert max(worst) - min(worst) < 0.05


@pytest.mark.parametrize(
    "shape, kind",
    [
        ((8193,), "neumann"),
        ((33, 33), "neumann"),
        ((33, 33), "robin"),
        ((65, 65), "neumann on 3 faces"),
        ((33, 33), "neumann on whole faces"),
    ],
)
def test_multigrid_with_neumann_conditions_matches_the_direct_solver(shape, kind):
    # with values of the conditions that are not zero, which the reduced
    # right-hand side has to carry through the row factors
    pde = neumann_problem(shape, kind, g=0.7)
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-9)
    assert np.max(np.abs(u - expected)) < 1e-6 * np.max(np.abs(expected))


def test_rows_next_to_neumann_conditions_get_the_factors_of_a_symmetric_matrix():
    n = 17
    A, _, rows = linear_system(neumann_problem((n, n), "neumann on 3 faces"))
    elimination = _Elimination.build(A, (n, n), rows)
    S = elimination.S
    assert abs(S - S.T).max() < 1e-12 * abs(S).max()
    scale = elimination.scale.reshape(n - 2, n - 2)
    np.testing.assert_allclose(scale[:-1, 1:-1], 1.0, rtol=1e-12)
    np.testing.assert_allclose(scale[-1, 1:-1], 1.5, rtol=1e-12)
    np.testing.assert_allclose(scale[:-1, [0, -1]], 1.5, rtol=1e-12)
    np.testing.assert_allclose(scale[-1, [0, -1]], 2.25, rtol=1e-12)
    # the first row next to the Neumann face is the one of the symmetric
    # matrix, (u_{n-2} - u_{n-1}) / h^2 along that axis
    h2 = (n - 1) ** 2
    row = S[(n - 3) * (n - 2) + 5].toarray().reshape(n - 2, n - 2) / h2
    np.testing.assert_allclose(row[-2, 5], 1.0, rtol=1e-12)
    np.testing.assert_allclose(row[-1, [4, 6]], 1.5, rtol=1e-12)
    np.testing.assert_allclose(row[-1, 5], -4.0, rtol=1e-12)


def test_neumann_conditions_on_whole_faces_give_a_symmetric_matrix():
    # the rows of the conditions couple at the edges, and the row factors
    # of the two faces multiply at the inner corner
    n = 17
    A, _, rows = linear_system(neumann_problem((n, n), "neumann on whole faces"))
    elimination = _Elimination.build(A, (n, n), rows)
    S = elimination.S
    assert abs(S - S.T).max() < 1e-12 * abs(S).max()
    scale = elimination.scale.reshape(n - 2, n - 2)
    np.testing.assert_allclose(scale[-1, 0], 2.25, rtol=1e-12)
    np.testing.assert_allclose(scale[:-1, 1:], 1.0, rtol=1e-12)


def test_dirichlet_conditions_leave_the_rows_as_they_are():
    n = 17
    A, _, rows = linear_system(neumann_problem((n, n), "dirichlet"))
    elimination = _Elimination.build(A, (n, n), rows)
    assert elimination.scale is None
    inner = elimination.inner
    assert abs(elimination.S - A[inner][:, inner]).max() == 0


def test_robin_conditions_with_varying_coefficients_are_balanced():
    n = 65
    y = np.linspace(0, 1, n)
    h = y[1] - y[0]
    bc = BoundaryConditions((n, n))
    bc.set_boundary(0)
    bc[-1, 1:-1] = 1 + 5 * y[1:-1], Diff(0, h), 1.0, np.sin(3 * y[1:-1])
    pde = PDE(Laplacian(h=[h, h]), np.ones((n, n)), bc)
    A, b, rows = linear_system(pde)
    multigrid = Multigrid(A, (n, n), rows=rows)
    x = multigrid.solve(b, rtol=1e-10)
    assert len(multigrid.residual_norms) - 1 <= 16  # 11 cycles
    expected = spsolve(A.tocsc(), b)
    assert np.max(np.abs(x - expected)) < 1e-7 * np.max(np.abs(expected))
    factors = multigrid._elimination.scale.reshape(n - 2, n - 2)[-1]
    assert np.all((factors > 1) & (factors < 1.5))


def test_row_factors_keep_the_asymmetry_of_convection():
    # the rows next to the Neumann face get about 3/2, not the factors that
    # would make the matrix of the convection symmetric
    n = 65
    h = 1 / (n - 1)
    bc = BoundaryConditions((n, n))
    bc.set_boundary(0)
    bc[-1, 1:-1] = Diff(0, h), 0
    pde = PDE(Laplacian(h=[h, h]) - 20 * Diff(0, h), np.ones((n, n)), bc)
    A, b, rows = linear_system(pde)
    multigrid = Multigrid(A, (n, n), rows=rows)
    x = multigrid.solve(b, rtol=1e-10)
    assert len(multigrid.residual_norms) - 1 <= 16  # 11 cycles
    expected = spsolve(A.tocsc(), b)
    assert np.max(np.abs(x - expected)) < 1e-7 * np.max(np.abs(expected))
    scale = multigrid._elimination.scale.reshape(n - 2, n - 2)
    np.testing.assert_allclose(scale[:-1], 1.0, rtol=1e-12)
    np.testing.assert_allclose(scale[-1], 1.5, rtol=0.2)


def test_multigrid_with_complex_operator_and_neumann_condition():
    n = 65
    h = 1 / (n - 1)
    bc = BoundaryConditions((n, n))
    bc.set_boundary(0)
    bc[-1, 1:-1] = Diff(0, h), 0.3
    pde = PDE(Laplacian(h=[h, h]) + 30j * Identity(), np.ones((n, n)), bc)
    expected = pde.solve()
    u = pde.solve(solver="multigrid", rtol=1e-11)
    assert np.iscomplexobj(u)
    assert np.max(np.abs(u - expected)) < 1e-7 * np.max(np.abs(expected))


def test_multigrid_starts_from_the_solution_without_a_cycle():
    # the start and the right-hand side of the inner system fit together
    pde = neumann_problem((33, 33), "neumann on 3 faces", g=0.4)
    A, b, rows = linear_system(pde)
    exact = spsolve(A.tocsc(), b)
    multigrid = Multigrid(A, (33, 33), rows=rows)
    x = multigrid.solve(b, x0=exact, rtol=1e-8)
    assert len(multigrid.residual_norms) == 1
    np.testing.assert_allclose(x, exact, atol=1e-9 * np.max(np.abs(exact)))
    # one cycle from zero is a good approximation already
    once = multigrid.cycle(b)
    assert np.max(np.abs(once - exact)) < 0.3 * np.max(np.abs(exact))


def test_multigrid_preconditioner_with_neumann_conditions():
    pde = neumann_problem((65, 65), "neumann on 3 faces", g=0.2)
    expected = pde.solve()
    u = pde.solve(solver="gmres", preconditioner="multigrid", rtol=1e-11)
    assert np.max(np.abs(u - expected)) < 1e-7 * np.max(np.abs(expected))


def test_balancing_factors_without_anything_to_balance():
    from findiff.multigrid import _balancing_factors

    A = sparse.csr_matrix((Diff(0, 1.0) ** 2).matrix((9,)))
    assert _balancing_factors(A, A, np.zeros(0, dtype=int)) is None
    # rows that changed, but kept the ratio of their couplings
    assert _balancing_factors(A, A, np.array([3, 4])) is None
    # couplings that changed their sign have no factor
    S = sparse.lil_matrix(A)
    S[4, 3] = -S[4, 3]
    assert _balancing_factors(A, S.tocsr(), np.array([4])) is None
    # nor has one that the elimination cancelled up to rounding errors
    S[4, 3] = 1e-9 * A[4, 3]
    assert _balancing_factors(A, S.tocsr(), np.array([4])) is None


def test_balancing_factors_of_rows_that_only_couple_to_each_other():
    # no row is left unchanged, so the first one keeps the factor 1
    from findiff.multigrid import _balancing_factors

    A = sparse.csr_matrix([[-2.0, 1.0], [1.0, -2.0]])
    S = sparse.csr_matrix([[-2.0, 1.0], [0.5, -1.0]])
    np.testing.assert_allclose(
        _balancing_factors(A, S, np.array([0, 1])), [1.0, 2.0], rtol=1e-12
    )


# --- the sparsity pattern of the Jacobian ---


def test_sparsity_pattern_without_diagonal_gets_one():
    # u' + u^2 = 0, u(0) = 1 with a centered derivative, whose stencil has
    # no entry on the diagonal, where the Jacobian of u^2 lives
    x = np.linspace(0, 1, 101)
    d1 = Diff(0, x[1] - x[0])
    bc = BoundaryConditions(x.shape)
    bc[0] = 1
    pde = NonlinearPDE(lambda u: d1(u) + u**2, 0, bc, sparsity=d1)
    u = pde.solve(np.ones_like(x))
    assert len(pde.residual_norms) - 1 <= 8  # it did not converge in 50 steps
    assert np.max(np.abs(u - 1 / (1 + x))) < 1e-4
    reference = NonlinearPDE(
        lambda u: d1(u) + u**2, 0, bc, jacobian=lambda u: d1 + 2 * u * Identity()
    ).solve(np.ones_like(x))
    np.testing.assert_allclose(u, reference, atol=1e-9)


def test_jacobian_from_a_pattern_without_diagonal_is_complete():
    n = 12
    d1 = Diff(0, 0.1)
    jacobian = _Jacobian(lambda u, t: d1(u) + u**3, (n,), sparsity=d1)
    u = np.linspace(1, 2, n)
    expected = d1.matrix((n,)).toarray() + np.diag(3 * u**2)
    np.testing.assert_allclose(jacobian(u).toarray(), expected, atol=1e-5)
    # the entries of the diagonal that the pattern already had are not doubled
    d2 = d1**2
    jacobian = _Jacobian(lambda u, t: d2(u) + u**3, (n,), sparsity=d2)
    expected = d2.matrix((n,)).toarray() + np.diag(3 * u**2)
    np.testing.assert_allclose(jacobian(u).toarray(), expected, atol=1e-4)
    assert len(jacobian._rows) == d2.matrix((n,)).nnz


# --- defect correction ---


def _order(errors, sizes):
    return np.log(errors[0] / errors[1]) / np.log((sizes[1] - 1) / (sizes[0] - 1))


def test_defect_correction_gains_two_orders_next_to_boundaries():
    # from order 4 with correct=8: order 6 on a grid with boundaries, as the
    # documentation says, and 8 on a periodic grid
    errors = []
    sizes = (25, 49)
    for n in sizes:
        x = np.linspace(0, 1, n)
        exact = np.sin(9 * x) + np.exp(2 * x)
        bc = BoundaryConditions(x.shape)
        bc[0], bc[-1] = exact[0], exact[-1]
        f = -81 * np.sin(9 * x) + 4 * np.exp(2 * x)
        pde = PDE(Diff(0, x[1] - x[0], acc=4) ** 2, f, bc)
        errors.append(np.max(np.abs(pde.solve(correct=8) - exact)))
    assert 5.5 < _order(errors, sizes) < 7.5

    errors = []
    sizes = (16, 32)
    for n in sizes:
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        exact = np.exp(np.sin(x))
        f = (np.cos(x) ** 2 - np.sin(x) - 1) * exact
        d2 = Diff(0, x[1] - x[0], acc=4, periodic=True) ** 2
        pde = PDE(d2 - Identity(), f, BoundaryConditions(x.shape))
        errors.append(np.max(np.abs(pde.solve(correct=8) - exact)))
    assert np.log2(errors[0] / errors[1]) > 7


# --- boundary values ---


def test_boundary_values_with_the_shape_of_the_transposed_grid_are_refused():
    shape = (5, 7)
    values = np.arange(35.0).reshape(shape)
    bc = BoundaryConditions(shape)
    with pytest.raises(ValueError, match="fit neither"):
        bc[0, :] = values.T
    with pytest.raises(ValueError, match="fit neither"):
        bc[:, -1] = values.reshape(7, 5)
    with pytest.raises(ValueError, match="fit neither"):
        bc[0, :] = values.reshape(1, 5, 7)
    with pytest.raises(ValueError, match="fit neither"):
        bc[0, :] = 1.0, Diff(0, 0.1), values.T, 0.0


def test_boundary_values_in_all_documented_forms():
    shape = (5, 7)
    values = np.arange(35.0).reshape(shape)

    def rhs(value):
        bc = BoundaryConditions(shape)
        bc[:, -1] = value
        return bc.rhs.toarray().reshape(shape)[:, -1]

    np.testing.assert_array_equal(rhs(values), values[:, -1])  # on the grid
    np.testing.assert_array_equal(rhs(values.reshape(-1)), values[:, -1])  # flat
    np.testing.assert_array_equal(rhs(values[:, -1]), values[:, -1])  # selection
    np.testing.assert_array_equal(rhs(list(values[:, -1])), values[:, -1])
    np.testing.assert_array_equal(rhs(2.5), 2.5)
    np.testing.assert_array_equal(rhs(np.array([2.5])), 2.5)
    # all points at once: an array on the grid, also where the grid is square
    bc = BoundaryConditions((4, 4))
    square = np.arange(16.0).reshape(4, 4)
    bc[:, :] = square
    np.testing.assert_array_equal(bc.rhs.toarray().reshape(4, 4), square)
    mask = np.zeros(shape, dtype=bool)
    mask[1:3, 2:4] = True
    bc = BoundaryConditions(shape)
    bc[mask] = values
    np.testing.assert_array_equal(bc.rhs.toarray().reshape(shape)[mask], values[mask])


# --- cg and minres with a preconditioner ---


def periodic_problem(sign=1, shift=-1.0):
    x = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    operator = Laplacian(h=[h, h], periodic=True) + shift * Identity()
    return PDE(
        sign * operator, sign * np.sin(X) * np.cos(Y), BoundaryConditions(X.shape)
    )


@pytest.mark.parametrize("preconditioner", ["multigrid", "fft"])
@pytest.mark.parametrize("sign", [1, -1])
def test_minres_with_preconditioner_for_a_definite_matrix(preconditioner, sign):
    # SciPy takes positive definite preconditioners only; that of the
    # negative definite Laplacian raised "indefinite preconditioner"
    pde = periodic_problem(sign)
    expected = pde.solve()
    u = pde.solve("minres", preconditioner=preconditioner, rtol=1e-10)
    assert np.max(np.abs(u - expected)) < 1e-7 * np.max(np.abs(expected))
    x0 = 0.5 * expected
    u = pde.solve("minres", preconditioner=preconditioner, rtol=1e-10, x0=x0)
    assert np.max(np.abs(u - expected)) < 1e-7 * np.max(np.abs(expected))


def test_minres_explains_an_indefinite_preconditioner():
    # the matrix of the Helmholtz equation is indefinite, and so is the
    # exact inverse that the FFT preconditioner is here
    pde = periodic_problem(shift=3.3)
    with pytest.raises(ValueError, match="cannot use this preconditioner.*'gmres'"):
        pde.solve("minres", preconditioner="fft", rtol=1e-10)
    # without a preconditioner it works
    expected = pde.solve()
    u = pde.solve("minres", rtol=1e-12)
    assert np.max(np.abs(u - expected)) < 1e-7 * np.max(np.abs(expected))


def _unsymmetric_preconditioner(size):
    from scipy.sparse.linalg import LinearOperator

    shift = sparse.diags([np.ones(size), 0.5 * np.ones(size - 1)], [0, 1]).tocsr()
    return LinearOperator((size, size), matvec=lambda v: shift @ v, dtype=float)


@pytest.mark.parametrize("name", ["cg", "minres"])
def test_symmetric_solvers_name_a_preconditioner_that_is_not_symmetric(name):
    size = 30
    A = sparse.diags([2 * np.ones(size), -np.ones(size - 1)], [0, -1])
    A = sparse.csr_matrix(A + sparse.triu(A, 1).T + sparse.tril(A, -1).T)
    b = np.ones(size)
    M = _unsymmetric_preconditioner(size)

    def gives_up(A, b, **options):
        return np.zeros(size), 1

    with pytest.raises(RuntimeError, match="did not converge.*not symmetric.*'ilu'"):
        _solve_iteratively(name, gives_up, A, b, {"M": M})

    def claims_success(A, b, **options):
        return np.zeros(size), 0

    # the residual of the result is checked, which is that of the start here
    with pytest.raises(RuntimeError, match="reported convergence.*not symmetric"):
        _solve_iteratively(name, claims_success, A, b, {"M": M})

    exact = spsolve(A.tocsc(), b)

    def solves(A, b, **options):
        return spsolve(A.tocsc(), b), 0

    np.testing.assert_allclose(
        _solve_iteratively(name, solves, A, b, {"M": M}), exact, rtol=1e-10
    )
    # a symmetric preconditioner is not checked further, and without one
    # the message is the old one
    symmetric = sparse.identity(size, format="csr")
    np.testing.assert_array_equal(
        _solve_iteratively(name, claims_success, A, b, {"M": symmetric}), 0
    )
    with pytest.raises(RuntimeError, match="maximum number of iterations$"):
        _solve_iteratively(name, gives_up, A, b, {})
    with pytest.raises(RuntimeError, match="maximum number of iterations$"):
        _solve_iteratively(name, gives_up, A, b, {"M": symmetric})


def test_cg_with_ilu_that_fails_says_why():
    pde = periodic_problem()
    with pytest.raises(RuntimeError, match="not symmetric"):
        pde.solve("cg", preconditioner="ilu", rtol=1e-10, maxiter=30)


# --- embedded domains ---


def test_boundary_terms_refuse_the_operator_of_another_domain():
    x = y = np.linspace(-1.2, 1.2, 25)
    disk = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1, boundary=1)
    small = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 0.5, boundary=1)
    assert np.max(np.abs(disk.boundary_terms(disk.laplacian()))) > 0
    # it returned zeros, without the boundary values of either domain
    with pytest.raises(ValueError, match="another EmbeddedDomain"):
        disk.boundary_terms(small.laplacian())
    with pytest.raises(ValueError, match="another EmbeddedDomain"):
        disk.boundary_terms(disk.laplacian() + 2 * small.diff(0) - Identity())
    with pytest.raises(ValueError, match="another EmbeddedDomain"):
        disk.solve(small.laplacian(), 4)
    # operators of the domain itself, also in combinations, are fine
    operator = (
        disk.laplacian() - 3 * Identity() + Coef(np.ones(disk.shape)) * disk.diff(1)
    )
    assert disk.boundary_terms(operator).shape == disk.shape
    u = disk.solve(disk.laplacian(), 4)
    X, Y = np.meshgrid(x, y, indexing="ij")
    assert np.nanmax(np.abs(u - X**2 - Y**2)) < 1e-10


# --- matrices that are kept ---


def test_adjoint_follows_a_grid_that_changes_twice():
    # the matrix was looked up by the id of the grid axis, which the axis
    # after the next one can get once the first is gone
    n = 21
    v = np.random.default_rng(0).standard_normal(n)
    d = Diff(0, 0.1)
    adjoint = d.adjoint()
    for k in range(12):
        d.set_grid({0: 0.1 + 0.01 * (2 * k + 1)})
        d.set_grid({0: 0.1 + 0.01 * (2 * k + 2)})
        expected = d.matrix((n,)).T @ v
        np.testing.assert_allclose(
            adjoint(v), expected, atol=1e-12 * np.max(np.abs(expected))
        )


def test_adjoint_keeps_the_grid_it_was_built_for():
    # so that no other grid can get its id while the matrix is in use
    d = Diff(0, 0.1)
    adjoint = d.adjoint()
    v = np.ones(9)
    adjoint(v)
    axis = weakref.ref(d._axis)
    d.set_grid({0: 0.2})
    gc.collect()
    assert axis() is not None
    np.testing.assert_allclose(adjoint(v), d.matrix((9,)).T @ v, atol=1e-12)
    gc.collect()
    assert axis() is None  # replaced, not collected for ever


def test_adjoint_of_upwind_derivative_follows_accuracy_and_grid():
    # derivatives with a velocity array take the transpose of their matrix,
    # which was kept after set_accuracy and set_grid
    n = 15
    v = np.random.default_rng(0).standard_normal(n)
    velocity = np.where(np.arange(n) < 7, 1.0, -1.0)
    d = Diff(0, 0.1, upwind=velocity, acc=1)
    adjoint = d.adjoint()
    linear_operator = d.aslinearoperator((n,))
    adjoint(v)
    linear_operator.rmatvec(v)
    d.set_accuracy(3)
    expected = d.matrix((n,)).T @ v
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(adjoint(v), expected, atol=1e-12 * scale)
    np.testing.assert_allclose(linear_operator.rmatvec(v), expected, atol=1e-12 * scale)
    d.set_grid({0: 0.2})
    expected = d.matrix((n,)).T @ v
    np.testing.assert_allclose(adjoint(v), expected, atol=1e-12 * scale)


def test_pde_follows_a_coefficient_that_changes_in_place():
    n = 41
    x = np.linspace(0, 1, n)
    bc = BoundaryConditions(n)
    bc[0], bc[-1] = 0, 0
    a = np.ones(n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    pde = PDE(Coef(a) * d2, np.ones(n), bc)
    pde.solve()
    kept = pde._L
    pde.solve()
    assert pde._L is kept  # still built once for an operator that stays
    a[:] = 1 + 5 * x
    u = pde.solve()
    assert pde._L is not kept
    expected = PDE(Coef(a.copy()) * d2, np.ones(n), bc).solve()
    np.testing.assert_allclose(u, expected, atol=1e-12 * np.max(np.abs(expected)))
    # a number as coefficient
    operator = 2.0 * d2
    pde = PDE(operator, np.ones(n), bc)
    first = pde.solve()
    kept = pde._L
    np.testing.assert_array_equal(pde.solve(), first)
    assert pde._L is kept


def test_operator_state_keeps_grids_and_copies_coefficients():
    from findiff.pde import _same_state

    a = np.ones(9)
    d = Diff(0, 0.1)
    operator = Coef(a) * d + 3 * Identity()
    state = _operator_state(operator)
    assert _same_state(state, _operator_state(operator))
    assert not _same_state(None, state)
    assert not _same_state(state, _operator_state(d))
    # the state holds the axis itself, so that its id cannot be taken over
    axis = weakref.ref(d._axis)
    d.set_grid({0: 0.2})
    gc.collect()
    assert axis() is not None
    assert not _same_state(state, _operator_state(operator))
    state = _operator_state(operator)
    d.set_accuracy(4)
    assert not _same_state(state, _operator_state(operator))
    state = _operator_state(operator)
    a[3] = 2.0
    assert not _same_state(state, _operator_state(operator))
    # another array with the same values is the same coefficient
    state = _operator_state(operator)
    assert _same_state(state, _operator_state(operator))
    assert not _same_state(_operator_state(Coef(a)), _operator_state(Coef(a[:5])))
    assert not _same_state(_operator_state(Coef(a)), _operator_state(Coef(2.0)))
    assert not _same_state(_operator_state(Coef(2.0)), _operator_state(Coef(3.0)))


def test_no_warnings_from_the_new_checks():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pde = neumann_problem((33, 33), "neumann on 3 faces")
        pde.solve(solver="multigrid")


# --- branches that the tests above do not reach ---


def test_boundary_terms_of_an_operator_that_uses_a_derivative_twice():
    x = y = np.linspace(-1.2, 1.2, 25)
    disk = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1, boundary=1)
    laplacian = disk.laplacian()
    twice = disk.boundary_terms(laplacian + laplacian)
    scale = np.max(np.abs(twice))
    assert scale > 0
    assert np.allclose(
        twice, 2 * disk.boundary_terms(laplacian), rtol=1e-12, atol=1e-12 * scale
    )


def test_balancing_factors_give_way_if_their_system_cannot_be_solved(monkeypatch):
    import scipy.sparse.linalg

    from findiff.multigrid import _balancing_factors

    n = 9
    A = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)).tocsr()
    S = A.tolil()
    S[n - 1] = S[n - 1] * (2 / 3)
    S = S.tocsr()
    changed = np.array([n - 1])
    assert _balancing_factors(A, S, changed) == pytest.approx([1.5])

    class NotFinite:
        def solve(self, rhs):
            return np.full(len(rhs), np.nan)

    monkeypatch.setattr(scipy.sparse.linalg, "splu", lambda matrix: NotFinite())
    assert _balancing_factors(A, S, changed) is None

    def singular(matrix):
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(scipy.sparse.linalg, "splu", singular)
    assert _balancing_factors(A, S, changed) is None


def test_states_of_an_operator_with_numbers_as_coefficients():
    from findiff.pde import _same_state

    class Unlike:
        def __eq__(self, other):
            raise TypeError("cannot be compared")

    node = object()
    assert _same_state([(2, 2.0, node, None, None)], [(2, 2.0, node, None, None)])
    assert _same_state([(2, 2.0, node, None, None)], [(2, 1 + 1.0, node, None, None)])
    assert not _same_state([(2, 2.0, node, None, None)], [(2, 2.5, node, None, None)])
    assert not _same_state(
        [(2, Unlike(), node, None, None)], [(2, Unlike(), node, None, None)]
    )
    assert not _same_state(None, [])


def test_errors_of_other_solvers_are_passed_on():
    A = sparse.identity(4, format="csr")

    def solver(A, b, **options):
        raise ValueError("as it is")

    with pytest.raises(ValueError, match="^as it is$"):
        _solve_iteratively("gmres", solver, A, np.ones(4), {})
    # also for minres without a preconditioner
    with pytest.raises(ValueError, match="^as it is$"):
        _solve_iteratively("minres", solver, A, np.ones(4), {})


def test_bicgstab_with_a_right_hand_side_of_zeros():
    n = 21
    x = np.linspace(0, 1, n)
    bc = BoundaryConditions((n,))
    bc[0] = 0
    bc[-1] = 0
    pde = PDE(Diff(0, x[1] - x[0]) ** 2, np.zeros(n), bc)
    assert np.all(pde.solve(solver="bicgstab") == 0)
