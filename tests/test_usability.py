"""Convenience features and warnings about problems that cannot be solved reliably."""

import contextlib
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import findiff
from findiff import (
    PDE,
    BoundaryConditions,
    Diff,
    Divergence,
    FinDiff,
    Gradient,
    Identity,
    Laplacian,
    Stencil,
    TimeDependentPDE,
)


@contextlib.contextmanager
def no_warning():
    """Context in which any RuntimeWarning is an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.fixture
def strict():
    with no_warning():
        yield


def grid_2d(n=21):
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    return x, dx, X, Y


class TestSingularSystems:
    """A PDE without a unique solution must not be solved silently."""

    def poisson(self, conditions):
        x, dx, X, Y = grid_2d()
        bc = BoundaryConditions(X.shape)
        conditions(bc, dx)
        L = Diff(0, dx) ** 2 + Diff(1, dx) ** 2
        return PDE(L, np.ones(X.shape), bc)

    def test_no_boundary_conditions(self):
        pde = self.poisson(lambda bc, dx: None)
        with pytest.warns(
            RuntimeWarning, match="80 of the 80 grid points on the boundary"
        ):
            pde.solve()

    def test_boundary_conditions_on_one_edge_only(self):
        def one_edge(bc, dx):
            bc[0, :] = 0

        with pytest.warns(
            RuntimeWarning, match="59 of the 80 grid points on the boundary"
        ):
            self.poisson(one_edge).solve()

    def test_pure_neumann_problem(self):
        def neumann(bc, dx):
            bc[0, :] = (Diff(0, dx), 0)
            bc[-1, :] = (Diff(0, dx), 0)
            bc[:, 0] = (Diff(1, dx), 0)
            bc[:, -1] = (Diff(1, dx), 0)

        with pytest.warns(RuntimeWarning, match="only determined up to a constant"):
            self.poisson(neumann).solve()

    def test_exactly_singular_matrix(self):
        pde = PDE(Diff(0, 0.1), np.ones(11), BoundaryConditions(11))
        with pytest.warns(RuntimeWarning, match="is singular"):
            pde.solve()

    def test_periodic_problem_without_unique_solution(self):
        x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        pde = PDE(
            Diff(0, x[1] - x[0], periodic=True) ** 2, -np.sin(x), BoundaryConditions(32)
        )
        with pytest.warns(RuntimeWarning, match="only determined up to a constant"):
            pde.solve()

    def test_one_missing_condition(self):
        x = np.linspace(0, 1, 21)
        bc = BoundaryConditions(21)
        bc[0] = 0
        with pytest.warns(
            RuntimeWarning, match="1 of the 2 grid points on the boundary has no"
        ):
            PDE(Diff(0, x[1] - x[0]) ** 2, np.ones(21), bc).solve()

    def test_message_names_the_condition_number(self):
        with pytest.warns(RuntimeWarning, match=r"estimated condition number \d"):
            self.poisson(lambda bc, dx: None).solve()

    @pytest.mark.parametrize("acc", [2, 4, 6])
    def test_well_posed_dirichlet_problem_does_not_warn(self, strict, acc):
        x, dx, X, Y = grid_2d(31)
        bc = BoundaryConditions(X.shape)
        bc.set_boundary(X * Y)
        L = Diff(0, dx, acc=acc) ** 2 + Diff(1, dx, acc=acc) ** 2
        u = PDE(L, np.zeros(X.shape), bc).solve()
        np.testing.assert_allclose(u, X * Y, atol=1e-10)

    def test_mixed_conditions_do_not_warn(self, strict):
        x, dx, X, Y = grid_2d()
        bc = BoundaryConditions(X.shape)
        bc[0, :] = 0
        bc[-1, :] = (Diff(0, dx), 0)
        bc[:, 0] = 0
        bc[:, -1] = (1.0, Diff(1, dx), 2.0, 0)
        PDE(Diff(0, dx) ** 2 + Diff(1, dx) ** 2, np.ones(X.shape), bc).solve()

    @pytest.mark.parametrize("n", [101, 2001])
    def test_fourth_order_problem_on_fine_grid_does_not_warn(self, strict, n):
        x = np.linspace(0, 1, n)
        bc = BoundaryConditions(n)
        for i in (0, 1, -2, -1):
            bc[i] = 0
        PDE(Diff(0, x[1] - x[0]) ** 4, np.ones(n), bc).solve()

    def test_first_order_problem_needs_one_condition_only(self, strict):
        x = np.linspace(0, 1, 101)
        bc = BoundaryConditions(101)
        bc[0] = 1
        u = PDE(Diff(0, x[1] - x[0], acc=4), np.cos(x), bc).solve()
        np.testing.assert_allclose(u, 1 + np.sin(x), atol=1e-6)

    def test_periodic_problem_without_boundary_conditions_does_not_warn(self, strict):
        x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        L = Diff(0, x[1] - x[0], periodic=True) ** 2 - Identity()
        u = PDE(L, -2 * np.sin(x), BoundaryConditions(32)).solve()
        np.testing.assert_allclose(u, np.sin(x), atol=5e-3)

    def test_non_uniform_grid_does_not_warn(self, strict):
        x = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 41))
        bc = BoundaryConditions(41)
        bc[0] = 0
        bc[-1] = 1
        u = PDE(Diff(0, x) ** 2, np.zeros(41), bc).solve()
        np.testing.assert_allclose(u, x, atol=1e-10)


class TestBoundaryConditionsHelpers:
    def test_set_boundary_equals_setting_all_faces(self):
        shape = (5, 6, 4)
        values = np.random.default_rng(0).random(shape)
        all_at_once = BoundaryConditions(shape)
        all_at_once.set_boundary(values)
        by_face = BoundaryConditions(shape)
        by_face[0, :, :] = values[0, :, :]
        by_face[-1, :, :] = values[-1, :, :]
        by_face[:, 0, :] = values[:, 0, :]
        by_face[:, -1, :] = values[:, -1, :]
        by_face[:, :, 0] = values[:, :, 0]
        by_face[:, :, -1] = values[:, :, -1]
        np.testing.assert_array_equal(all_at_once.row_inds(), by_face.row_inds())
        np.testing.assert_array_equal(all_at_once.lhs.toarray(), by_face.lhs.toarray())
        np.testing.assert_array_equal(all_at_once.rhs.toarray(), by_face.rhs.toarray())

    def test_set_boundary_with_scalar_in_1d(self):
        bc = BoundaryConditions(7)
        bc.set_boundary(2.5)
        np.testing.assert_array_equal(bc.row_inds(), [0, 6])
        np.testing.assert_array_equal(bc.values_at([0, 6], 0.0), [2.5, 2.5])

    def test_set_boundary_with_function_of_time(self):
        bc = BoundaryConditions((4, 4))
        bc.set_boundary(lambda t: 3 * t)
        assert bc.is_time_dependent
        np.testing.assert_allclose(bc.values_at(bc.row_inds(), 2.0), 6.0)

    def test_set_boundary_rejects_derivative_conditions(self):
        with pytest.raises(TypeError, match="set_boundary sets Dirichlet conditions"):
            BoundaryConditions((4, 4)).set_boundary((Diff(0, 0.1), 0))

    def test_repr_counts_the_conditions(self):
        bc = BoundaryConditions((4, 5))
        assert (
            repr(bc)
            == "BoundaryConditions(shape=(4, 5)): conditions on 0 of 20 grid points"
        )
        bc.set_boundary(0)
        assert "conditions on 14 of 20" in repr(bc)

    def test_rows_of_derivative_conditions_are_the_rows_of_the_operator(self):
        n, dx = 9, 0.1
        op = 2 * Identity() + 3 * Diff(0, dx, acc=4)
        bc = BoundaryConditions(n)
        bc[0] = (op, 1.0)
        bc[-1] = (1j * Diff(0, dx), 2.0)
        lhs = bc.lhs.toarray()
        np.testing.assert_allclose(lhs[0], op.matrix((n,)).toarray()[0])
        np.testing.assert_allclose(lhs[-1], 1j * Diff(0, dx).matrix((n,)).toarray()[-1])
        assert not lhs[1:-1].any()

    def test_rows_written_into_the_matrix_directly_count(self):
        bc = BoundaryConditions(5)
        bc[0] = 1.0
        bc.lhs[4, 4] = 1.0
        bc.rhs[4] = 2.0
        np.testing.assert_array_equal(bc.row_inds(), [0, 4])
        u = PDE(Diff(0, 0.25) ** 2, np.zeros(5), bc).solve()
        np.testing.assert_allclose(u, np.linspace(1, 2, 5))

    def test_a_point_with_a_vanishing_condition_row_still_counts(self):
        bc = BoundaryConditions(5)
        bc[0] = (0 * Identity(), 0.0)
        np.testing.assert_array_equal(bc.row_inds(), [0])


class TestTimeStepStability:
    n = 41

    def heat(self, method, dt, t_end=0.02):
        x = np.linspace(0, 1, self.n)
        dx = x[1] - x[0]
        bc = BoundaryConditions(self.n)
        bc.set_boundary(0)
        t = np.linspace(0, t_end, int(round(t_end / dt)) + 1)
        return TimeDependentPDE(Diff(0, dx) ** 2, np.sin(np.pi * x), bc, t), dx

    @pytest.mark.parametrize(
        "method, limit", [("forward-euler", 0.5), ("ssprk3", 0.6282), ("rk4", 0.6963)]
    )
    def test_diffusion_limit_of_explicit_methods(self, method, limit):
        """Stable up to dt = limit * dx**2, for forward Euler the textbook 1/2."""
        dx = 1 / (self.n - 1)
        pde, _ = self.heat(method, 0.9 * limit * dx**2)
        with no_warning():
            u = pde.solve(method=method)
        assert np.abs(u).max() < 1

        pde, _ = self.heat(method, 1.2 * limit * dx**2)
        with pytest.warns(
            RuntimeWarning, match="too large for the explicit method"
        ) as record:
            with np.errstate(all="ignore"):
                pde.solve(method=method)
        message = str(record[0].message)
        proposed = float(message.split("at most ")[1].split(" ")[0])
        assert proposed == pytest.approx(limit * dx**2, rel=0.02)

    def test_forward_euler_cannot_integrate_central_advection(self):
        x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        L = -1 * Diff(0, x[1] - x[0], periodic=True)
        pde = TimeDependentPDE(
            L, np.sin(x), BoundaryConditions(64), np.linspace(0, 1, 101)
        )
        with pytest.warns(
            RuntimeWarning, match="No smaller time step makes 'forward-euler' stable"
        ):
            pde.solve(method="forward-euler")

    def test_rk4_integrates_central_advection(self, strict):
        x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        L = -1 * Diff(0, x[1] - x[0], periodic=True)
        pde = TimeDependentPDE(
            L, np.sin(x), BoundaryConditions(64), np.linspace(0, 1, 21)
        )
        u = pde.solve(method="rk4")
        np.testing.assert_allclose(u, np.sin(x - 1), atol=5e-3)

    def wave(self, nt):
        x = np.linspace(0, 1, self.n)
        bc = BoundaryConditions(self.n)
        bc.set_boundary(0)
        return TimeDependentPDE(
            Diff(0, x[1] - x[0]) ** 2,
            np.sin(np.pi * x),
            bc,
            np.linspace(0, 1, nt),
            v0=np.zeros(self.n),
        )

    def test_verlet_respects_the_cfl_condition(self):
        with no_warning():
            self.wave(51).solve(method="verlet")  # dt = 0.02 < dx = 0.025
        with pytest.warns(RuntimeWarning, match="at most 0.025 "):
            self.wave(26).solve(method="verlet")  # dt = 0.04

    def test_rk4_for_the_wave_equation(self):
        with no_warning():
            self.wave(51).solve(method="rk4")
        with pytest.warns(
            RuntimeWarning, match="too large for the explicit method 'rk4'"
        ):
            self.wave(21).solve(method="rk4")

    def test_implicit_methods_take_any_time_step(self, strict):
        pde, _ = self.heat("crank-nicolson", 0.01)
        pde.solve(method="crank-nicolson")
        pde.solve(method="backward-euler")

    def test_growth_of_the_exact_solution_is_no_instability(self, strict):
        pde = TimeDependentPDE(
            3 * Identity(), np.ones(20), BoundaryConditions(20), np.linspace(0, 1, 21)
        )
        u = pde.solve(method="rk4")
        np.testing.assert_allclose(u, np.exp(3.0), rtol=1e-4)

    def test_small_grid(self):
        x = np.linspace(0, 1, 6)
        bc = BoundaryConditions(6)
        bc.set_boundary(0)
        pde = TimeDependentPDE(
            Diff(0, x[1] - x[0]) ** 2, np.sin(np.pi * x), bc, [0, 0.5, 1.0]
        )
        with pytest.warns(RuntimeWarning, match="too large for the explicit method"):
            with np.errstate(all="ignore"):
                pde.solve(method="forward-euler")

    def test_non_finite_result_is_reported(self):
        pde, _ = self.heat("rk4", 0.01, t_end=3.0)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            with np.errstate(all="ignore"):
                u = pde.solve(method="rk4")
        assert not np.all(np.isfinite(u))
        assert any("not finite" in str(w.message) for w in record)


class TestLaplacianIsAnOperator:
    def test_as_left_hand_side_of_a_pde(self):
        x, dx, X, Y = grid_2d()
        bc = BoundaryConditions(X.shape)
        bc.set_boundary(X**2 - Y**2)
        u = PDE(Laplacian(h=[dx, dx]), np.zeros(X.shape), bc).solve()
        np.testing.assert_allclose(u, X**2 - Y**2, atol=1e-10)

    def test_matrix_is_the_sum_of_the_second_derivatives(self):
        dx, dy = 0.1, 0.2
        expected = (Diff(0, dx, acc=4) ** 2 + Diff(1, dy, acc=4) ** 2).matrix((8, 9))
        actual = Laplacian(h=[dx, dy], acc=4).matrix((8, 9))
        np.testing.assert_allclose(actual.toarray(), expected.toarray())

    def test_arithmetic_with_other_operators(self):
        x, dx, X, Y = grid_2d()
        f = np.sin(X) * np.cos(Y)
        lap = Laplacian(h=[dx, dx])
        op = 2 * lap - 3 * Diff(0, dx) + X * Identity()
        np.testing.assert_allclose(op(f), 2 * lap(f) - 3 * Diff(0, dx)(f) + X * f)
        np.testing.assert_allclose((-lap / 2)(f), -lap(f) / 2)
        np.testing.assert_allclose(
            op.matrix(f.shape) @ f.reshape(-1), op(f).reshape(-1), atol=1e-9
        )

    def test_periodic_laplacian(self):
        x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        h = x[1] - x[0]
        A, B = np.meshgrid(x, x, indexing="ij")
        f = np.sin(A) * np.cos(2 * B)
        lap = Laplacian(h=[h, h], periodic=True, acc=4)
        np.testing.assert_allclose(lap(f), -5 * f, atol=2e-3)

    def test_non_uniform_grid(self):
        x = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 31))
        X, Y = np.meshgrid(x, x, indexing="ij")
        lap = Laplacian(coords=[x, x], acc=4)
        np.testing.assert_allclose(lap(X**2 + Y**3), 2 + 6 * Y, atol=1e-8)

    def test_repr_and_accuracy(self):
        lap = Laplacian(h=[0.1, 0.1, 0.1], acc=4)
        assert repr(lap) == "d2/dx2 + d2/dy2 + d2/dz2"
        assert lap.acc == 4

    def test_in_a_time_dependent_pde_and_error_estimate(self):
        x, dx, X, Y = grid_2d()
        bc = BoundaryConditions(X.shape)
        bc.set_boundary(0)
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        u = TimeDependentPDE(
            0.1 * Laplacian(h=[dx, dx]), u0, bc, np.linspace(0, 0.1, 21)
        ).solve()
        np.testing.assert_allclose(u, u0 * np.exp(-0.02 * np.pi**2), atol=1e-3)
        estimate = Laplacian(h=[dx, dx]).estimate_error(u0)
        assert estimate.error.max() < 0.1

    def test_eigenvalues(self):
        n = 51
        x = np.linspace(0, np.pi, n)
        bc = BoundaryConditions(n)
        bc.set_boundary(0)
        values, _ = (-1 * Laplacian(h=[x[1] - x[0]])).eigs((n,), k=3, which="SM", bc=bc)
        np.testing.assert_allclose(np.sort(values.real), [1, 4, 9], rtol=1e-2)


class TestAccuracyGivenInTheCall:
    def test_applies_to_that_call_only(self):
        x = np.linspace(0, 1, 21)
        d = Diff(0, x[1] - x[0])
        before = d(np.sin(x))
        high = d(np.sin(x), acc=6)
        assert d.acc == 2
        np.testing.assert_array_equal(d(np.sin(x)), before)
        assert abs(high - np.cos(x)).max() < 1e-3 * abs(before - np.cos(x)).max()

    def test_in_an_expression(self):
        x = np.linspace(0, 1, 21)
        d = Diff(0, x[1] - x[0])
        op = d**2 + 2 * d
        exact = -np.sin(x) + 2 * np.cos(x)
        low = abs(op(np.sin(x)) - exact).max()
        high = abs(op(np.sin(x), acc=6) - exact).max()
        assert high < 1e-3 * low
        assert abs(op(np.sin(x)) - exact).max() == low
        assert d.acc == 2

    def test_same_result_as_an_operator_of_that_accuracy(self):
        x = np.linspace(0, 1, 21)
        dx = x[1] - x[0]
        np.testing.assert_array_equal(
            Diff(0, dx)(np.sin(x), acc=4), Diff(0, dx, acc=4)(np.sin(x))
        )

    def test_vector_operators_keep_their_accuracy(self):
        x, dx, X, Y = grid_2d()
        f = np.sin(X) * np.cos(Y)
        np.testing.assert_allclose(
            Gradient(h=[dx, dx], acc=4)(f)[0], Diff(0, dx, acc=4)(f)
        )
        np.testing.assert_allclose(
            Divergence(h=[dx, dx], acc=4)([f, f]),
            Diff(0, dx, acc=4)(f) + Diff(1, dx, acc=4)(f),
        )


class TestInputs:
    def test_lists_are_accepted(self):
        d = Diff(0, 0.5)
        np.testing.assert_allclose(
            d([0.0, 1.0, 4.0, 9.0]), d(np.array([0.0, 1.0, 4.0, 9.0]))
        )
        np.testing.assert_allclose(
            Diff(1, 0.5)([[0.0, 1.0, 2.0]] * 2), [[2.0, 2.0, 2.0]] * 2
        )

    def test_coordinates_given_as_list(self):
        coords = [0.0, 0.1, 0.3, 0.6, 1.0]
        values = np.array(coords) ** 2
        np.testing.assert_allclose(
            Diff(0, coords)(values), Diff(0, np.array(coords))(values)
        )

    @pytest.mark.parametrize("grid", ["0.1", True, {"h": 0.1}])
    def test_invalid_grid(self, grid):
        with pytest.raises(TypeError, match="must be a number .* or a 1D array"):
            Diff(0, grid)

    @pytest.mark.parametrize("dtype", [np.float32, np.complex64])
    @pytest.mark.parametrize(
        "make",
        [
            lambda x: Diff(0, x[1] - x[0]),
            lambda x: Diff(0, x[1] - x[0], acc=4) ** 2 + Diff(0, x[1] - x[0]),
            lambda x: Diff(0, x[1] - x[0], periodic=True),
            lambda x: Diff(0, x[1] - x[0], compact=3, acc=4),
            lambda x: Diff(0, x),
        ],
    )
    def test_single_precision_is_kept(self, dtype, make):
        x = np.linspace(0, 1, 21)
        f = np.sin(x).astype(dtype)
        result = make(x)(f)
        assert result.dtype == dtype
        np.testing.assert_allclose(
            result,
            make(x)(f.astype(np.result_type(dtype, np.float64))),
            rtol=2e-2,
            atol=2e-2,
        )

    def test_half_precision_is_kept(self):
        assert Diff(0, 0.5)(np.arange(8, dtype=np.float16)).dtype == np.float16

    def test_double_precision_and_integers_give_double_precision(self):
        d = Diff(0, 1.0)
        assert d(np.arange(5.0)).dtype == np.float64
        assert d(np.arange(5)).dtype == np.float64
        assert d(np.arange(5) + 0j).dtype == np.complex128


class TestNegativeAxes:
    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"acc": 4},
            {"periodic": True},
            {"compact": 3, "acc": 4},
            {"boundary": "centered", "acc": 4},
        ],
    )
    def test_last_axis(self, options):
        x, dx, X, Y = grid_2d()
        f = np.sin(X) * np.cos(2 * Y)
        np.testing.assert_allclose(
            Diff(-1, dx, **options)(f), Diff(1, dx, **options)(f)
        )
        np.testing.assert_allclose(
            (Diff(-2, dx, **options) ** 2)(f), (Diff(0, dx, **options) ** 2)(f)
        )

    def test_counts_from_the_last_axis_of_each_array(self):
        x, dx, X, Y = grid_2d()
        d = Diff(-1, dx)
        np.testing.assert_allclose(d(np.sin(x)), Diff(0, dx)(np.sin(x)))
        np.testing.assert_allclose(d(np.sin(Y)), Diff(1, dx)(np.sin(Y)))

    def test_non_uniform_grid(self):
        x = np.linspace(0, 1, 21) ** 2
        X, Y = np.meshgrid(x, x, indexing="ij")
        np.testing.assert_allclose(Diff(-1, x)(np.sin(Y)), Diff(1, x)(np.sin(Y)))

    def test_matrix_and_mixed_derivative(self):
        x, dx, X, Y = grid_2d(9)
        np.testing.assert_array_equal(
            Diff(-1, dx).matrix((9, 9)).toarray(), Diff(1, dx).matrix((9, 9)).toarray()
        )
        f = np.sin(X) * np.cos(Y)
        np.testing.assert_allclose(
            (Diff(-2, dx) * Diff(-1, dx))(f), (Diff(0, dx) * Diff(1, dx))(f)
        )

    def test_in_a_pde(self):
        x, dx, X, Y = grid_2d()
        exact = X**2 - Y**2
        bc = BoundaryConditions(X.shape)
        bc.set_boundary(exact)
        u = PDE(Diff(-2, dx) ** 2 + Diff(-1, dx) ** 2, np.zeros(X.shape), bc).solve()
        np.testing.assert_allclose(u, exact, atol=1e-10)

    def test_axis_beyond_the_array(self):
        with pytest.raises(
            ValueError, match="along axis -3 of an array with 2 dimensions"
        ):
            Diff(-3, 0.1)(np.zeros((5, 5)))

    def test_repr(self):
        assert repr(Diff(-1, 0.1)) == "d/dx[-1]"
        assert repr(Diff(-1, 0.1) ** 2) == "d2/dx[-1]2"


class TestArgumentsOfDiff:
    def test_scheme_must_be_a_compact_scheme(self):
        with pytest.raises(
            TypeError, match="scheme must be a CompactScheme or None, got 'forward'"
        ):
            Diff(0, 0.1, scheme="forward")
        with pytest.raises(TypeError, match="scheme must be a CompactScheme"):
            Diff(0, 0.1).set_scheme("forward")

    def test_unknown_boundary_closure_is_reported_at_once(self):
        with pytest.raises(ValueError, match="Unknown boundary closure 'upwind'"):
            Diff(0, 0.1, boundary="upwind")

    @pytest.mark.parametrize("compact", [1, 4, "a", 2.5, 0, True])
    def test_invalid_compact(self, compact):
        with pytest.raises(ValueError, match="`compact` must be odd integer >= 3"):
            Diff(0, 0.1, compact=compact)

    def test_periodic_must_be_a_boolean(self):
        with pytest.raises(TypeError, match="`periodic` must be True or False"):
            Diff(0, 0.1, periodic="yes")
        assert Diff(0, 0.1, periodic=np.bool_(True)).axis.periodic

    def test_valid_arguments_still_work(self):
        x = np.linspace(0, 1, 21)
        for options in (
            {"compact": 3, "acc": 4},
            {"compact": None},
            {"compact": False},
            {"boundary": "centered"},
        ):
            Diff(0, x[1] - x[0], **options)(np.sin(x))


class TestReadableOutput:
    def test_stencils_hold_plain_numbers(self):
        stencils = (Diff(0, 0.5) ** 2).stencil((9,))
        assert repr(stencils.data[("C",)]) == "{(-1,): 4.0, (0,): -8.0, (1,): 4.0}"
        assert "np." not in repr(stencils)
        for stencil in stencils.data.values():
            for offset, coefficient in stencil.items():
                assert all(type(o) is int for o in offset)
                assert type(coefficient) is float

    def test_custom_stencil_holds_plain_numbers(self):
        stencil = Stencil(
            [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], {(2, 0): 1, (0, 2): 1}
        )
        assert repr(stencil) == (
            "{(0, 0): -4.0, (1, 0): 1.0, (-1, 0): 1.0, (0, 1): 1.0, (0, -1): 1.0}"
        )

    def test_complex_stencil(self):
        stencils = (1j * Diff(0, 0.5)).stencil((9,))
        assert stencils.data[("C",)] == {(-1,): -1j, (1,): 1j}

    def test_vector_operators_and_pde(self):
        assert repr(Gradient(h=[0.1, 0.2])) == "Gradient(d/dx, d/dy)"
        assert repr(Divergence(h=[0.1, 0.2, 0.3])) == "Divergence(d/dx, d/dy, d/dz)"
        pde = PDE(Diff(0, 0.1) ** 2, np.zeros(9), BoundaryConditions(9))
        assert repr(pde) == "PDE(d2/dx2, grid shape (9,))"


class TestPackaging:
    def test_sympy_is_not_imported_until_needed(self):
        code = (
            "import sys, numpy as np, findiff\n"
            "x = np.linspace(0, 1, 11)\n"
            "findiff.Diff(0, x[1] - x[0], acc=4)(np.sin(x))\n"
            "findiff.Diff(0, x[1] - x[0], compact=3, acc=4)(np.sin(x))\n"
            "findiff.coefficients(2, acc=4)\n"
            "assert 'sympy' not in sys.modules, 'sympy was imported'\n"
            "from findiff import SymbolicDiff, SymbolicMesh\n"
            "assert 'sympy' in sys.modules\n"
            "assert findiff.coefficients(1, acc=2, symbolic=True)['center']['coefficients'][0] * 2 == -1\n"
        )
        root = str(Path(findiff.__file__).parent.parent)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=root
        )
        assert result.returncode == 0, result.stderr

    def test_symbolic_names_are_listed(self):
        assert {"SymbolicDiff", "SymbolicMesh", "Diff"} <= set(dir(findiff))
        with pytest.raises(AttributeError, match="has no attribute 'does_not_exist'"):
            _ = findiff.does_not_exist

    def test_package_is_marked_as_typed(self):
        assert (Path(findiff.__file__).parent / "py.typed").exists()
        annotations = Diff.__init__.__annotations__
        assert {"axis", "grid", "periodic", "acc", "return"} <= set(annotations)
        # an array for an operator, a tuple of arrays for a block operator
        assert PDE.solve.__annotations__["return"] == "_Solution"

    def test_deprecation_warning_points_to_the_current_documentation(self):
        with pytest.warns(
            DeprecationWarning, match="https://maroba.github.io/findiff/migration.html"
        ):
            FinDiff(0, 0.1)
