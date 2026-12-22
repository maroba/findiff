"""Regression tests for time stepping, the stability analysis and the
upwind, ENO and WENO schemes."""

import re
import warnings

import numpy as np
import pytest

from findiff import ENO, WENO, BoundaryConditions, Diff, Filter, TimeDependentPDE
from findiff.analysis import stability_function, stable_time_step

# the stability region of RK4 reaches to -2.7853 on the real axis
RK4_REAL = 2.785293563405282


# ---------------------------------------------------------------------------
# stable_time_step on grids with more than 400 points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [401, 1000])
@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("acc, courant", [(1, RK4_REAL / 2), (3, 1.7453)])
def test_stable_time_step_of_upwind_differences_on_a_large_grid(
    n, periodic, acc, courant
):
    h = 1.0 / n
    operator = -1.0 * Diff(0, h, acc=acc, upwind=1.0, periodic=periodic)
    dt = stable_time_step(operator, (n,), "rk4")
    assert dt / h == pytest.approx(courant, rel=2e-3)
    # the same Courant number as on a grid whose eigenvalues are all computed
    small = stable_time_step(
        -1.0 * Diff(0, 1.0 / 400, acc=acc, upwind=1.0, periodic=True), (400,), "rk4"
    )
    assert dt / h == pytest.approx(small * 400, rel=2e-3)


@pytest.mark.parametrize("n", [401, 1000])
def test_stable_time_step_of_advection_with_diffusion_on_a_large_grid(n):
    h = 1.0 / n
    diffusivity = 0.001
    operator = diffusivity * Diff(0, h, periodic=True) ** 2 - Diff(0, h, periodic=True)
    # the eigenvalues on the periodic grid, and the forward Euler condition
    # |1 + dt lambda| <= 1 for each of them
    theta = 2 * np.pi * np.arange(1, n) / n
    eigenvalues = (
        -4 * diffusivity / h**2 * np.sin(theta / 2) ** 2 - 1j * np.sin(theta) / h
    )
    expected = np.min(-2 * eigenvalues.real / np.abs(eigenvalues) ** 2)
    dt = stable_time_step(operator, (n,), "forward-euler")
    assert dt == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("periodic", [True, False])
def test_stable_time_step_with_a_velocity_field_on_a_large_grid(periodic):
    n = 1000
    h = 1.0 / n
    velocity = 1 + 0.5 * np.sin(2 * np.pi * np.arange(n) * h)
    operator = -1 * velocity * Diff(0, h, periodic=periodic, upwind=velocity, acc=1)
    dt = stable_time_step(operator, (n,), "forward-euler")
    # the Courant condition at the largest velocity
    assert dt * velocity.max() / h == pytest.approx(1.0, rel=5e-3)


def test_solver_warns_about_an_unstable_time_step_on_a_large_grid():
    n = 401
    h = 1.0 / n
    x = np.arange(n) * h
    operator = -1.0 * Diff(0, h, periodic=True, upwind=1.0, acc=1)
    t = np.arange(6) * 3 * h  # Courant number 3
    pde = TimeDependentPDE(operator, np.sin(2 * np.pi * x), None, t)
    with pytest.warns(RuntimeWarning, match="too large") as caught:
        pde.solve("forward-euler")
    advised = re.search(r"at most ([0-9.e+-]+\d)", str(caught[0].message))
    assert float(advised.group(1)) == pytest.approx(h, rel=1e-2)


# ---------------------------------------------------------------------------
# stable_time_step: operators whose matrix is not normal
# ---------------------------------------------------------------------------


def _inflow(n):
    bc = BoundaryConditions((n,))
    bc[0] = 0
    return bc


@pytest.mark.parametrize("n", [100, 300])
def test_stable_time_step_of_upwind_differences_with_an_inflow_boundary(n):
    # all eigenvalues are -1/h, which would allow the Courant number 2
    h = 1.0 / (n - 1)
    operator = -1.0 * Diff(0, h, upwind=1.0, acc=1)
    euler = stable_time_step(operator, (n,), "forward-euler", _inflow(n))
    assert euler / h == pytest.approx(1.0, rel=1e-3)
    rk4 = stable_time_step(operator, (n,), "rk4", _inflow(n))
    assert rk4 / h == pytest.approx(RK4_REAL / 2, rel=1e-3)


def test_solver_warns_if_errors_grow_while_they_cross_the_grid():
    n = 100
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    operator = -1.0 * Diff(0, h, upwind=1.0, acc=1)
    u0 = np.exp(-(((x - 0.3) / 0.05) ** 2))
    u0[0] = 0

    def solve(courant):
        t = np.arange(int(1.2 / (courant * h))) * courant * h
        return TimeDependentPDE(operator, u0, _inflow(n), t).solve("forward-euler")

    with pytest.warns(RuntimeWarning, match="too large"):
        u = solve(1.5)
    # the pulse has left the grid by then, and what is left has grown
    assert np.abs(u).max() > 1e6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = solve(0.9)
    assert np.abs(u).max() < 1e-6


# ---------------------------------------------------------------------------
# stable_time_step: results that came from the tolerance of the search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["forward-euler", "ssprk2", "ab2", "bdf3"])
def test_no_time_step_is_stable_for_imaginary_eigenvalues(method):
    n = 30
    centered = -1.0 * Diff(0, 1.0 / n, periodic=True)
    # |R(iy)| > 1 for every y > 0, if only by a little for small y
    growth = abs(stability_function(method)(1e-2j)) - 1
    assert growth > 1e-10
    assert stable_time_step(centered, (n,), method) == 0


def test_methods_that_hold_the_imaginary_axis_keep_their_time_step():
    n = 32
    h = 1.0 / n
    centered = -1.0 * Diff(0, h, periodic=True)
    # the largest eigenvalue of the centered difference is i / h
    assert stable_time_step(centered, (n,), "rk4") / h == pytest.approx(
        2 * np.sqrt(2), rel=1e-3
    )
    assert stable_time_step(centered, (n,), "leapfrog") / h == pytest.approx(
        1.0, rel=1e-2
    )


@pytest.mark.parametrize("method", ["backward-euler", "crank-nicolson", "bdf2"])
def test_stable_time_step_of_implicit_methods_with_a_growing_mode(method):
    n = 30
    h = 1.0 / n
    growing = Diff(0, h, periodic=True) ** 2 + 5  # one eigenvalue is +5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dt = stable_time_step(growing, (n,), method)
    assert 0.1 < dt < 0.5
    # the mode may grow at most twice as fast as in the exact solution,
    # and the result is where it starts to grow faster
    R = stability_function(method)
    for z in np.linspace(0.01, 0.999, 50) * 5 * dt:
        assert abs(R(z)) <= np.exp(2 * z) * (1 + 1e-9)
    assert abs(R(1.001 * 5 * dt)) > np.exp(2 * 1.001 * 5 * dt)


def test_stable_time_step_of_explicit_methods_with_a_growing_mode():
    n = 30
    h = 1.0 / n
    growing = Diff(0, h, periodic=True) ** 2 + 5
    # the limit comes from the eigenvalue 5 - 4 / h**2
    most_negative = 4 / h**2 - 5
    assert stable_time_step(growing, (n,), "forward-euler") == pytest.approx(
        2 / most_negative, rel=1e-3
    )
    assert stable_time_step(growing, (n,), "rk4") == pytest.approx(
        RK4_REAL / most_negative, rel=1e-3
    )


@pytest.mark.parametrize(
    "acc, n, method, expected",
    [
        # 2 or 2.7853 divided by the largest value of the symbol:
        # 4, 16/3 and 272/45 for the orders 2, 4 and 6
        (2, 50, "forward-euler", 2 / 4),
        (2, 300, "forward-euler", 2 / 4),
        (4, 50, "forward-euler", 2 / (16 / 3)),
        (4, 100, "rk4", RK4_REAL / (16 / 3)),
        (6, 100, "rk4", RK4_REAL / (272 / 45)),
    ],
)
def test_stable_time_step_of_a_second_derivative_without_boundary_conditions(
    acc, n, method, expected
):
    # the eigenvalue zero (constant and linear functions) is computed as a
    # cluster of small numbers in all directions of the complex plane
    h = 1.0 / n
    dt = stable_time_step(Diff(0, h, acc=acc) ** 2, (n,), method)
    assert dt / h**2 == pytest.approx(expected, rel=1e-3)


# ---------------------------------------------------------------------------
# WENO: data with a large mean
# ---------------------------------------------------------------------------


def _profiles():
    x = np.linspace(0, 1, 100, endpoint=False)
    step = np.where(np.abs(x - 0.5) < 0.15, 1.0, 0.0)
    smooth = np.exp(np.sin(2 * np.pi * x))
    return x[1] - x[0], {
        "step": step,
        "smooth": smooth,
        "complex": step + 1j * smooth,
    }


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("name", ["step", "smooth", "complex"])
@pytest.mark.parametrize("offset", [1e2, 1e4, 1e6])
def test_weno_does_not_depend_on_a_constant_added_to_the_data(periodic, name, offset):
    h, profiles = _profiles()
    f = profiles[name]
    shift = offset * (1 + 2j) if name == "complex" else offset
    d_dx = WENO(0, h, periodic=periodic)
    expected = d_dx(f)
    # rounding: the data lose digits to the constant
    atol = 1e-7 * np.abs(expected).max() + 1e-12 * offset / h
    np.testing.assert_allclose(d_dx(f + shift), expected, rtol=0, atol=atol)


def test_weno_advects_a_square_wave_with_a_large_mean_without_overshoots():
    h, profiles = _profiles()
    square = profiles["step"]
    t = np.linspace(0, 0.2, 51)
    d_dx = WENO(0, h, periodic=True)
    overshoot = {}
    for offset in (0.0, 1e4):
        u = TimeDependentPDE(-d_dx, square + offset, None, t).solve("ssprk3") - offset
        overshoot[offset] = max(u.max() - 1, -u.min())
    assert overshoot[0.0] < 1e-3
    assert overshoot[1e4] < 1e-3


def test_weno_of_constant_data_with_any_mean():
    h = 0.1
    for periodic in (True, False):
        d_dx = WENO(0, h, periodic=periodic)
        for value in (3.0, -1e6, 1e-200, 2.5 + 1e8j):
            result = d_dx(np.full(8, value))
            assert np.all(np.isfinite(result))
            np.testing.assert_allclose(result, 0, atol=1e-12 * abs(value) / h)


def test_weno_is_of_fifth_order_for_smooth_data_with_a_large_mean():
    errors = []
    for n in (40, 80, 160):
        x = np.linspace(0, 1, n, endpoint=False)
        f = np.exp(np.sin(2 * np.pi * x))
        exact = 2 * np.pi * np.cos(2 * np.pi * x) * f
        d_dx = WENO(0, x[1] - x[0], periodic=True)
        errors.append(np.abs(d_dx(f + 100.0) - exact).max())
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 4.5)


# ---------------------------------------------------------------------------
# The order of ENO, as documented
# ---------------------------------------------------------------------------


def _eno_errors(order):
    maximum, mean = [], []
    for n in (100, 200, 400, 800):
        x = np.linspace(0, 1, n, endpoint=False)
        f = np.sin(2 * np.pi * x + 0.4) + 2.0
        exact = 2 * np.pi * np.cos(2 * np.pi * x + 0.4)
        error = np.abs(ENO(0, x[1] - x[0], periodic=True, order=order)(f) - exact)
        maximum.append(error.max())
        mean.append(error.mean())
    rate = lambda errors: np.log2(errors[0] / errors[-1]) / 3  # noqa: E731
    return rate(maximum), rate(mean)


def test_eno_of_order_2_is_of_first_order_at_smooth_extrema():
    maximum, mean = _eno_errors(2)
    assert 0.8 < maximum < 1.2
    assert 1.8 < mean < 2.2


def test_eno_of_order_3_keeps_its_order_at_smooth_extrema():
    maximum, mean = _eno_errors(3)
    assert maximum > 2.6
    assert 2.8 < mean < 3.2


@pytest.mark.parametrize("acc", [1, 2, 3, 4, 5, 6])
def test_points_of_the_upwind_stencils(acc):
    # i - acc//2 - 1, ..., i + (acc - 1)//2: one point more upstream than
    # downstream for odd orders, two more for even orders
    row = Diff(0, 0.1, acc=acc, upwind=1).matrix((41,)).toarray()[20]
    offsets = np.nonzero(np.abs(row) > 1e-12)[0] - 20
    assert offsets.min() == -(acc // 2) - 1
    assert offsets.max() == (acc - 1) // 2
    assert len(offsets) == acc + 1
    assert -offsets.min() - offsets.max() == (1 if acc % 2 else 2)


# ---------------------------------------------------------------------------
# The velocity at Dirichlet points
# ---------------------------------------------------------------------------


def _wave(boundary_value, v0, source=None, n=41):
    x = np.linspace(0, 1, n)
    bc = BoundaryConditions((n,))
    bc[0] = boundary_value
    bc[-1] = 0.0
    t = np.linspace(0, 1.0, 201)
    u0 = np.zeros(n) if callable(boundary_value) else np.exp(-(((x - 0.3) / 0.08) ** 2))
    u0[0] = u0[-1] = 0
    return TimeDependentPDE(
        Diff(0, x[1] - x[0]) ** 2, u0, bc, t, v0=v0(x), source=source
    )


@pytest.mark.parametrize("method", ["verlet", "rk4", "crank-nicolson"])
def test_velocity_at_a_driven_boundary_is_the_rate_of_the_boundary_value(method):
    pde = _wave(lambda t: np.sin(5 * t), lambda x: 5 * (1 - x) ** 3)
    solution = pde.solve(method, store_every=50)
    assert len(solution.t) == 5
    for time, v in zip(solution.t, solution.v):
        assert v[0] == pytest.approx(5 * np.cos(5 * time), abs=1e-6)
        assert v[-1] == 0


@pytest.mark.parametrize("method", ["verlet", "rk4", "crank-nicolson"])
@pytest.mark.parametrize("source", [None, 1.0])
def test_velocity_at_a_fixed_boundary_is_zero(method, source):
    # also for an initial velocity that does not vanish there
    pde = _wave(0.0, lambda x: 1 + x, source)
    solution = pde.solve(method, store_every=100)
    assert np.all(solution.v[:, 0] == 0)
    assert np.all(solution.v[:, -1] == 0)
    assert np.abs(solution.v[-1][1:-1]).max() > 1e-2


def test_velocity_at_a_boundary_with_a_filter():
    n = 41
    smooth = Filter(0, acc=4)
    pde = _wave(lambda t: np.sin(5 * t), lambda x: 5 * (1 - x) ** 3, n=n)
    solution = pde.solve("rk4", store_every=100, filter=smooth)
    for time, v in zip(solution.t, solution.v):
        assert v[0] == pytest.approx(5 * np.cos(5 * time), abs=1e-6)
        assert v[-1] == 0


def test_velocity_at_dirichlet_points_does_not_change_the_solution():
    # the same displacement as from the adaptive integrator, which works
    # with the values at the inner points only
    pde = _wave(lambda t: np.sin(5 * t), lambda x: 5 * (1 - x) ** 3)
    fixed = pde.solve("rk4", store_every=200)
    adaptive = pde.solve("RK45", store_every=200, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(fixed.u[-1], adaptive.u[-1], atol=1e-5)
    np.testing.assert_allclose(fixed.v[-1], adaptive.v[-1], atol=1e-4)


# ---------------------------------------------------------------------------
# The estimates of the eigenvalues on large grids, one by one
# ---------------------------------------------------------------------------


def _diffusion_with_a_coefficient(n):
    from findiff import DivGrad

    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    operator = DivGrad(2 + np.sin(2 * np.pi * x), h, periodic=True)
    return operator, h


def test_stable_time_step_of_a_symmetric_operator_with_a_coefficient_array():
    # no symbol, but a symmetric matrix: the eigenvalues are estimated
    n = 500
    operator, _ = _diffusion_with_a_coefficient(n)
    largest = np.max(np.abs(np.linalg.eigvalsh(operator.matrix((n,)).toarray())))
    step = stable_time_step(operator, (n,), "forward-euler")
    assert step == pytest.approx(2 / largest, rel=1e-2)


def test_stable_time_step_if_no_eigenvalue_is_found(monkeypatch):
    # the symbol with frozen coefficients takes the place of the estimate
    from findiff import ivp

    n = 500
    operator, h = _diffusion_with_a_coefficient(n)
    monkeypatch.setattr(ivp, "_arpack", lambda *args: None)
    step = stable_time_step(operator, (n,), "forward-euler")
    # the largest coefficient decides: 2 / (4 a / h^2)
    assert step == pytest.approx(h**2 / (2 * 3), rel=2e-2)

    monkeypatch.setattr(ivp, "_von_neumann", lambda *args: None)
    with pytest.raises(ValueError, match="could not be estimated"):
        stable_time_step(operator, (n,), "forward-euler")


def test_symbol_that_is_not_finite_is_not_used(monkeypatch):
    from findiff import analysis, ivp

    n = 500
    operator = Diff(0, 1 / n, periodic=True) ** 2
    free = np.ones(n, dtype=bool)
    assert ivp._symbol_values(operator, (n,), free) is not None
    monkeypatch.setattr(
        analysis, "symbol", lambda operator, theta: np.full(np.shape(theta[0]), np.nan)
    )
    assert ivp._symbol_values(operator, (n,), free) is None


def test_frozen_symbols_of_an_operator_that_cannot_be_applied():
    from findiff import ivp

    def operator(u):
        raise ValueError("no")

    assert ivp._frozen_symbols(operator, (500,), np.ones(500, dtype=bool)) is None


def test_frozen_symbols_of_a_complex_operator():
    # the whole lattice of wavenumbers is needed: the values at a wavenumber
    # and its negative are no complex conjugates
    from findiff import ivp

    n = 64
    x = np.linspace(0, 1, n, endpoint=False)
    velocity = 1 + 0.5 * np.sin(2 * np.pi * x)
    d = Diff(0, x[1] - x[0], periodic=True)
    free = np.ones(n, dtype=bool)
    real = ivp._frozen_symbols(lambda u: velocity * d(u), (n,), free)
    turned = ivp._frozen_symbols(lambda u: 1j * velocity * d(u), (n,), free)
    assert np.max(np.abs(real.real)) < 1e-9 * np.max(np.abs(real))
    assert np.max(np.abs(turned.imag)) < 1e-9 * np.max(np.abs(turned))
    # i times an imaginary number: real values of both signs
    assert turned.real.min() < 0 < turned.real.max()
    assert np.max(np.abs(turned)) == pytest.approx(np.max(np.abs(real)), rel=1e-9)


def test_largest_step_without_eigenvalues():
    from findiff.analysis import _largest_step, _rays

    assert len(_rays([])) == 0
    assert _largest_step(stability_function("rk4"), []) == np.inf
    # eigenvalues that are zero limit no time step
    assert _largest_step(stability_function("rk4"), [0.0, 0.0]) == np.inf


def test_variation_of_an_empty_array():
    from findiff.weno import _variation

    assert _variation(np.zeros(0), np) == 0
    assert _variation(np.array([3.0, 5.0, 4.0]), np) == 2.0
