"""Tests for iterative solver support in PDE.solve().

Covers:
- Backward compatibility (default solver unchanged)
- String solver names (cg, gmres, bicgstab, lgmres, minres)
- Custom callable solver
- Preconditioner support (ILU shorthand and custom LinearOperator)
- solver_options passthrough (rtol, maxiter, x0)
- Convergence failure handling
- Error handling for invalid inputs
- 1D and 2D problems with different BC types
- Solver reuse with cached matrix
"""

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from scipy.sparse.linalg import LinearOperator, spsolve

from findiff import PDE, BoundaryConditions, Diff, Identity


def _make_1d_laplacian_problem(n=101):
    """Build a 1D Laplacian BVP: u'' = 0, u(0) = 1, u(1) = 2."""
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]
    L = Diff(0, dx) ** 2
    bc = BoundaryConditions((n,))
    bc[0] = 1
    bc[-1] = 2
    pde = PDE(L, np.zeros_like(x), bc)
    expected = x + 1
    return pde, expected


def _make_2d_laplacian_problem(shape=(21, 21)):
    """Build a 2D Laplacian BVP: nabla^2 u = 0, u = X + 1 on boundary."""
    x = np.linspace(0, 1, shape[0])
    y = np.linspace(0, 1, shape[1])
    dx, dy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    L = Diff(0, dx) ** 2 + Diff(1, dy) ** 2
    expected = X + 1
    bc = BoundaryConditions(shape)
    # BoundaryConditions expects full grid arrays (not slices) for array values
    bc[0, :] = 1
    bc[-1, :] = 2
    bc[:, 0] = expected
    bc[:, -1] = expected
    pde = PDE(L, np.zeros_like(X), bc)
    return pde, expected


class TestBackwardCompatibility:
    def test_default_solver_matches_original(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve()
        assert_array_almost_equal(u, expected)

    def test_explicit_direct_solver(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver="direct")
        assert_array_almost_equal(u, expected)

    def test_direct_solver_rejects_options(self):
        pde, _ = _make_1d_laplacian_problem()
        with pytest.raises(ValueError, match="solver_options are not supported"):
            pde.solve(solver="direct", rtol=1e-8)

    def test_none_solver_rejects_options(self):
        pde, _ = _make_1d_laplacian_problem()
        with pytest.raises(ValueError, match="solver_options are not supported"):
            pde.solve(rtol=1e-8)


class TestIterativeSolvers1D:
    """Test solver names on a 1D Dirichlet problem with ILU preconditioning.

    The finite-difference Laplacian produces a poorly-scaled matrix after
    BC injection (interior rows ~ 1/dx^2, boundary rows ~ 1), so
    preconditioning is needed for reliable iterative convergence.
    """

    @pytest.mark.filterwarnings(
        "ignore:Solver .* requires a symmetric matrix:RuntimeWarning"
    )
    @pytest.mark.parametrize("solver", ["cg", "gmres", "bicgstab", "lgmres"])
    def test_solvers_with_ilu_1d_dirichlet(self, solver):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver=solver, preconditioner="ilu")
        assert_array_almost_equal(u, expected, decimal=4)

    @pytest.mark.filterwarnings(
        "ignore:Solver .* requires a symmetric matrix:RuntimeWarning"
    )
    def test_minres_available(self):
        """minres is available as a solver name (requires symmetric system)."""
        pde, expected = _make_1d_laplacian_problem()
        # minres requires a symmetric matrix; after BC injection, the
        # system is typically not symmetric. Just verify the dispatch
        # resolves without error by providing the exact solution as x0.
        u = pde.solve(solver="minres", x0=expected, maxiter=1)
        # With exact x0 and 1 iteration, result should be very close
        assert_array_almost_equal(u, expected, decimal=2)

    def test_1d_inhomogeneous(self):
        """u'' = 6x, u(0) = 1, u(1) = 2 => u = x^3 + 1."""
        n = 101
        x = np.linspace(0, 1, n)
        dx = x[1] - x[0]
        L = Diff(0, dx) ** 2
        bc = BoundaryConditions((n,))
        bc[0] = 1
        bc[-1] = 2
        pde = PDE(L, 6 * x, bc)
        u = pde.solve(solver="gmres", preconditioner="ilu")
        expected = x**3 + 1
        assert_array_almost_equal(u, expected, decimal=4)


class TestIterativeSolvers2D:
    def test_gmres_2d_dirichlet(self):
        pde, expected = _make_2d_laplacian_problem()
        u = pde.solve(solver="gmres", preconditioner="ilu", maxiter=500)
        assert_array_almost_equal(u, expected, decimal=4)

    def test_bicgstab_2d_dirichlet(self):
        pde, expected = _make_2d_laplacian_problem()
        u = pde.solve(solver="bicgstab", preconditioner="ilu", maxiter=500)
        assert_array_almost_equal(u, expected, decimal=4)

    def test_bicgstab_2d_inhomogeneous(self):
        """nabla^2 u = 6X + 6Y, u = X^3 + Y^3 + 1 on boundary."""
        shape = (21, 21)
        x = np.linspace(0, 1, shape[0])
        y = np.linspace(0, 1, shape[1])
        dx, dy = x[1] - x[0], y[1] - y[0]
        X, Y = np.meshgrid(x, y, indexing="ij")
        L = Diff(0, dx) ** 2 + Diff(1, dy) ** 2
        expected = X**3 + Y**3 + 1
        f = 6 * X + 6 * Y
        bc = BoundaryConditions(shape)
        bc[0, :] = expected
        bc[-1, :] = expected
        bc[:, 0] = expected
        bc[:, -1] = expected
        pde = PDE(L, f, bc)
        u = pde.solve(solver="bicgstab", preconditioner="ilu", maxiter=500)
        assert_array_almost_equal(u, expected, decimal=4)


class TestIterativeSolversWithNeumann:
    def test_gmres_1d_neumann(self):
        """u'' = 0, u(0) = 1, u'(1) = 2 => u = 2x + 1."""
        n = 101
        x = np.linspace(0, 1, n)
        dx = x[1] - x[0]
        L = Diff(0, dx) ** 2
        bc = BoundaryConditions((n,))
        bc[0] = 1
        bc[-1] = Diff(0, dx), 2
        pde = PDE(L, np.zeros_like(x), bc)
        u = pde.solve(solver="gmres", preconditioner="ilu")
        expected = 2 * x + 1
        assert_array_almost_equal(u, expected, decimal=4)

    def test_bicgstab_2d_neumann(self):
        """nabla^2 u = 4, Dirichlet on x edges, Neumann on y edges."""
        shape = (21, 21)
        x = np.linspace(0, 1, shape[0])
        y = np.linspace(0, 1, shape[1])
        dx, dy = x[1] - x[0], y[1] - y[0]
        X, Y = np.meshgrid(x, y, indexing="ij")
        L = Diff(0, dx) ** 2 + Diff(1, dy) ** 2
        expected = X**2 + Y**2 + 1
        f = 4 * np.ones_like(X)
        bc = BoundaryConditions(shape)
        bc[0, :] = expected
        bc[-1, :] = expected
        # Neumann BCs: pass full grid array for the value
        bc[:, 0] = Diff(1, dy), 2 * Y
        bc[:, -1] = Diff(1, dy), 2 * Y
        pde = PDE(L, f, bc)
        u = pde.solve(solver="bicgstab", preconditioner="ilu", maxiter=2000)
        assert_array_almost_equal(u, expected, decimal=3)


class TestPreconditioner:
    def test_ilu_preconditioner_1d(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver="gmres", preconditioner="ilu")
        assert_array_almost_equal(u, expected, decimal=4)

    def test_ilu_preconditioner_2d(self):
        pde, expected = _make_2d_laplacian_problem(shape=(21, 21))
        u = pde.solve(solver="gmres", preconditioner="ilu", maxiter=500)
        assert_array_almost_equal(u, expected, decimal=4)

    def test_custom_linear_operator_preconditioner(self):
        """Diagonal (Jacobi) preconditioner as a LinearOperator."""
        pde, expected = _make_1d_laplacian_problem()

        # Build the system matrix to extract diagonal
        import scipy.sparse as sparse

        shape = pde.bcs.shape
        L_mat = pde.lhs.matrix(shape)
        L_lil = sparse.lil_matrix(L_mat)
        nz = list(pde.bcs.row_inds())
        L_lil[nz, :] = pde.bcs.lhs[nz, :]
        L_csr = sparse.csr_matrix(L_lil)
        diag = L_csr.diagonal()
        diag[diag == 0] = 1.0  # avoid division by zero
        M = LinearOperator(L_csr.shape, matvec=lambda x: x / diag)

        u = pde.solve(solver="gmres", preconditioner=M)
        assert_array_almost_equal(u, expected, decimal=4)

    def test_ilu_matches_manual_construction(self):
        """ILU shorthand should give same result as manual ILU."""
        import scipy.sparse as sparse
        from scipy.sparse.linalg import spilu

        pde, _ = _make_1d_laplacian_problem()

        u_shorthand = pde.solve(solver="gmres", preconditioner="ilu")

        # Manually construct ILU
        shape = pde.bcs.shape
        L_mat = pde.lhs.matrix(shape)
        L_lil = sparse.lil_matrix(L_mat)
        nz = list(pde.bcs.row_inds())
        L_lil[nz, :] = pde.bcs.lhs[nz, :]
        L_csr = sparse.csr_matrix(L_lil)
        ilu = spilu(sparse.csc_matrix(L_csr))
        M = LinearOperator(L_csr.shape, matvec=ilu.solve)

        u_manual = pde.solve(solver="gmres", M=M)
        assert_array_almost_equal(u_shorthand, u_manual)


class TestSolverOptions:
    def test_rtol_passthrough(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-8)
        assert_array_almost_equal(u, expected, decimal=6)

    def test_maxiter_triggers_failure(self):
        pde, _ = _make_2d_laplacian_problem(shape=(21, 21))
        with pytest.raises(RuntimeError, match="did not converge"):
            pde.solve(solver="lgmres", maxiter=1)

    def test_x0_initial_guess(self):
        pde, expected = _make_1d_laplacian_problem()
        # Provide exact solution as initial guess — should converge immediately
        u = pde.solve(solver="gmres", x0=expected, preconditioner="ilu")
        assert_array_almost_equal(u, expected, decimal=6)

    @pytest.mark.parametrize("solver", ["gmres", "bicgstab"])
    def test_x0_with_the_shape_of_the_grid(self, solver):
        pde, expected = _make_2d_laplacian_problem(shape=(21, 21))
        assert expected.shape == (21, 21)
        u = pde.solve(solver=solver, preconditioner="ilu", x0=expected)
        assert u.shape == (21, 21)
        assert_array_almost_equal(u, expected, decimal=6)
        # flattened works as well, also for custom solvers
        u = pde.solve(solver="gmres", preconditioner="ilu", x0=expected.ravel())
        assert_array_almost_equal(u, expected, decimal=6)
        seen = {}

        def custom(A, b, x0=None):
            seen["x0"] = x0
            return spsolve(A, b)

        pde.solve(solver=custom, x0=expected)
        assert seen["x0"].shape == (21 * 21,)

    def test_x0_of_the_wrong_shape(self):
        pde, _ = _make_2d_laplacian_problem(shape=(21, 21))
        with pytest.raises(ValueError, match=r"x0 has shape \(20, 21\)"):
            pde.solve(solver="gmres", x0=np.zeros((20, 21)))


class TestCustomCallable:
    def test_callable_returning_array(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver=lambda A, b: spsolve(A, b))
        assert_array_almost_equal(u, expected)

    def test_callable_returning_tuple_success(self):
        pde, expected = _make_1d_laplacian_problem()
        u = pde.solve(solver=lambda A, b: (spsolve(A, b), 0))
        assert_array_almost_equal(u, expected)

    def test_callable_returning_tuple_failure(self):
        pde, expected = _make_1d_laplacian_problem()
        with pytest.raises(RuntimeError, match="Custom solver did not converge"):
            pde.solve(solver=lambda A, b: (np.zeros(b.shape), 1))

    def test_callable_receives_solver_options(self):
        pde, expected = _make_1d_laplacian_problem()
        received = {}

        def my_solver(A, b, **kwargs):
            received.update(kwargs)
            return spsolve(A, b)

        pde.solve(solver=my_solver, rtol=1e-8, maxiter=100)
        assert received["rtol"] == 1e-8
        assert received["maxiter"] == 100


class TestErrorHandling:
    def test_unknown_solver_raises_value_error(self):
        pde, _ = _make_1d_laplacian_problem()
        with pytest.raises(ValueError, match="Unknown solver 'nonexistent'"):
            pde.solve(solver="nonexistent")

    def test_invalid_solver_type_raises_value_error(self):
        pde, _ = _make_1d_laplacian_problem()
        with pytest.raises(ValueError, match="solver must be"):
            pde.solve(solver=42)

    def test_nonconvergence_raises_runtime_error(self):
        pde, _ = _make_2d_laplacian_problem(shape=(21, 21))
        with pytest.raises(RuntimeError):
            pde.solve(solver="lgmres", maxiter=1)


class TestSolverReuse:
    def test_same_pde_different_solvers(self):
        pde, expected = _make_1d_laplacian_problem()
        u_direct = pde.solve(solver="direct")
        u_gmres = pde.solve(solver="gmres", preconditioner="ilu")
        assert_array_almost_equal(u_direct, u_gmres, decimal=4)

    def test_matrix_cached_across_solves(self):
        pde, _ = _make_1d_laplacian_problem()
        pde.solve()  # first call caches _L
        assert pde._L is not None
        cached = pde._L
        pde.solve(solver="gmres", preconditioner="ilu")  # reuses cache
        assert pde._L is cached


def _make_2d_mixed_problem(n):
    """Laplace equation with u = x^2 - y^2 and a Neumann condition on one side."""
    x = y = np.linspace(0, 1, n)
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    exact = X**2 - Y**2
    bc = BoundaryConditions((n, n))
    bc[0, :] = exact
    bc[-1, :] = exact
    bc[:, 0] = exact
    bc[1:-1, -1] = Diff(1, dx), -2.0
    pde = PDE(Diff(0, dx) ** 2 + Diff(1, dx) ** 2, np.zeros_like(X), bc)
    return pde, exact


class TestILUOnLargerGrids:
    """The rows of the boundary conditions are scaled very differently from
    the rows of the operator, which used to break the incomplete factorization."""

    @pytest.mark.parametrize("n", [21, 41, 50, 61])
    @pytest.mark.parametrize("solver", ["gmres", "bicgstab", "lgmres"])
    @pytest.mark.parametrize("problem", ["dirichlet", "mixed", "source"])
    def test_ilu_2d(self, problem, solver, n):
        if problem == "dirichlet":
            pde, exact = _make_2d_laplacian_problem((n, n))
        elif problem == "mixed":
            pde, exact = _make_2d_mixed_problem(n)
        else:
            pde, _ = _make_2d_laplacian_problem((n, n))
            pde.rhs = np.ones((n, n))
            exact = pde.solve()

        u = pde.solve(solver=solver, preconditioner="ilu", rtol=1e-9, maxiter=2000)

        np.testing.assert_allclose(u, exact, atol=1e-6)

    def test_ilu_2d_larger_grid(self):
        pde, exact = _make_2d_mixed_problem(101)

        u = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-10, maxiter=2000)

        np.testing.assert_allclose(u, exact, atol=1e-6)

    def test_initial_guess_is_respected(self):
        pde, exact = _make_2d_laplacian_problem()
        calls = []

        def solver(A, b, **kw):
            calls.append(kw)
            return exact.reshape(-1)

        x0 = np.full(exact.size, 7.0)
        pde.solve(solver="gmres", preconditioner="ilu", x0=x0, rtol=1e-9)
        pde.solve(solver=solver, preconditioner="ilu")

        # a custom solver gets the preconditioner but no initial guess it did not ask for
        assert set(calls[0]) == {"M"}

    def test_ilu_1d_fine_grid(self):
        pde, expected = _make_1d_laplacian_problem(n=501)

        u = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-8)

        np.testing.assert_allclose(u, expected, atol=1e-6)

    def test_ilu_complex_system(self):
        n = 201
        x = np.linspace(0, 1, n)
        dx = x[1] - x[0]
        bc = BoundaryConditions((n,))
        bc[0] = 0
        bc[-1] = 0
        pde = PDE(Diff(0, dx) ** 2 + 5j * Identity(), np.ones(n) * (1 + 1j), bc)

        expected = pde.solve()
        actual = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-9)

        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_real_system_with_complex_rhs(self):
        pde, _ = _make_1d_laplacian_problem(n=201)
        pde.rhs = np.full(201, 1 + 2j)

        expected = pde.solve()
        actual = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-9)

        assert np.abs(expected.imag).max() > 0.1
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_unknown_preconditioner_name_raises(self):
        pde, _ = _make_1d_laplacian_problem()
        with pytest.raises(ValueError, match="Unknown preconditioner"):
            pde.solve(solver="gmres", preconditioner="jacobi")


class TestToleranceKeyword:
    @pytest.mark.parametrize("solver", ["gmres", "bicgstab", "lgmres"])
    @pytest.mark.parametrize("keyword", ["rtol", "tol"])
    def test_both_spellings_are_accepted(self, solver, keyword):
        pde, expected = _make_1d_laplacian_problem(n=51)

        u = pde.solve(solver=solver, preconditioner="ilu", **{keyword: 1e-9})

        np.testing.assert_allclose(u, expected, atol=1e-7)

    def test_keyword_is_translated_to_what_the_solver_understands(self):
        from findiff.pde import _translate_tolerance

        def new_style(A, b, x0=None, *, rtol=1e-5, atol=0.0):
            pass

        def old_style(A, b, x0=None, tol=1e-5, atol=None):
            pass

        def both(A, b, x0=None, tol=None, *, rtol=1e-5):
            pass

        assert _translate_tolerance(new_style, {"tol": 1e-3}) == {"rtol": 1e-3}
        assert _translate_tolerance(new_style, {"rtol": 1e-3}) == {"rtol": 1e-3}
        assert _translate_tolerance(old_style, {"rtol": 1e-3}) == {"tol": 1e-3}
        assert _translate_tolerance(old_style, {"tol": 1e-3}) == {"tol": 1e-3}
        # SciPy 1.12 and 1.13 accept both, but warn about the old name
        assert _translate_tolerance(both, {"tol": 1e-3}) == {"rtol": 1e-3}
        assert _translate_tolerance(both, {"rtol": 1e-3}) == {"rtol": 1e-3}
        assert _translate_tolerance(new_style, {"maxiter": 5}) == {"maxiter": 5}
        for solver in (new_style, old_style, both):
            with pytest.raises(ValueError, match="only one of"):
                _translate_tolerance(solver, {"tol": 1e-3, "rtol": 1e-3})

    def test_both_spellings_at_once_raise(self):
        pde, _ = _make_1d_laplacian_problem(n=51)
        with pytest.raises(ValueError, match="only one of"):
            pde.solve(solver="gmres", rtol=1e-10, tol=1e-10)

    def test_time_dependent_pde_accepts_tol(self):
        from findiff import TimeDependentPDE

        pde, _ = _make_1d_laplacian_problem(n=51)
        t = np.linspace(0, 0.01, 11)
        tdp = TimeDependentPDE(pde.lhs, np.zeros(51), pde.bcs, t)

        expected = tdp.solve()
        actual = tdp.solve(solver="gmres", tol=1e-10)

        np.testing.assert_allclose(actual, expected, atol=1e-7)


class TestRestartAfterBreakdown:
    A = np.diag([1.0, 2.0, 4.0])
    b = np.array([1.0, 2.0, 4.0])

    def test_restart_continues_from_improved_iterate(self):
        from findiff.pde import _solve_iteratively

        calls = []
        iterates = [np.array([0.5, 0.5, 0.5]), np.array([0.9, 0.9, 0.9]), np.ones(3)]

        def solver(A, b, x0=None):
            calls.append(x0)
            x = iterates[len(calls) - 1]
            return x, (0 if len(calls) == 3 else -10)

        x = _solve_iteratively("fake", solver, self.A, self.b, {})

        assert calls[0] is None
        np.testing.assert_array_equal(calls[1], iterates[0])
        np.testing.assert_array_equal(calls[2], iterates[1])
        np.testing.assert_array_equal(x, 1.0)

    @pytest.mark.parametrize("bad", [1e30, np.inf, np.nan])
    def test_no_restart_from_diverged_iterate(self, bad):
        from findiff.pde import _solve_iteratively

        calls = []

        def solver(A, b, x0=None):
            calls.append(x0)
            return np.full(3, bad), -11

        with pytest.raises(RuntimeError, match="breakdown"):
            _solve_iteratively("fake", solver, self.A, self.b, {})
        assert len(calls) == 1

    def test_persistent_breakdown_raises(self):
        from findiff.pde import _MAX_RESTARTS, _solve_iteratively

        calls = []

        def solver(A, b, x0=None):
            calls.append(x0)
            return np.ones(3) * (1 - 0.5 ** len(calls)), -10

        with pytest.raises(RuntimeError, match="breakdown"):
            _solve_iteratively("fake", solver, self.A, self.b, {})
        assert len(calls) == _MAX_RESTARTS + 1


class TestSymmetricSolversOnNonSymmetricSystems:
    """The rows of the boundary conditions make the system non-symmetric,
    for which CG and MINRES are not defined."""

    @pytest.mark.parametrize("solver", ["cg", "minres"])
    def test_warning_for_non_symmetric_system(self, solver):
        pde, expected = _make_1d_laplacian_problem(n=21)

        with pytest.warns(RuntimeWarning, match="requires a symmetric matrix"):
            pde.solve(solver=solver, x0=expected, maxiter=5)

    @pytest.mark.parametrize("solver", ["cg", "minres"])
    def test_no_warning_for_symmetric_system(self, solver):
        import warnings

        n = 32
        dx = 2 * np.pi / n
        x = np.arange(n) * dx
        # periodic and without boundary conditions: -u'' + u = f is symmetric
        L = Identity() - Diff(0, dx, periodic=True) ** 2
        pde = PDE(L, 2 * np.sin(x), BoundaryConditions((n,)))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            u = pde.solve(solver=solver, rtol=1e-12)

        np.testing.assert_allclose(u, np.sin(x), atol=1e-2)
        np.testing.assert_allclose(u, pde.solve(), atol=1e-8)

    @pytest.mark.parametrize("solver", ["gmres", "bicgstab", "lgmres"])
    def test_no_warning_for_general_solvers(self, solver):
        import warnings

        pde, expected = _make_1d_laplacian_problem(n=21)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            u = pde.solve(solver=solver, preconditioner="ilu", rtol=1e-10)

        np.testing.assert_allclose(u, expected, atol=1e-7)
