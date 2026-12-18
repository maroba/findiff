"""Multistep time integration: Adams-Bashforth, BDF and leapfrog."""

import warnings

import numpy as np
import pytest

from findiff import (
    BlockOperator,
    BoundaryConditions,
    Diff,
    Identity,
    TimeDependentPDE,
)
from findiff.analysis import modified_equation, stability_function, stable_time_step
from findiff.ivp import _bdf_coefficients


def _forced_decay(method, steps, T=2.0):
    """u' = -u + cos t, u(0) = 1, on three points without boundaries."""
    t = np.linspace(0, T, steps + 1)
    u = TimeDependentPDE(
        -1 * Identity(), np.ones(3), None, t, source=lambda time: np.cos(time)
    ).solve(method)
    exact = 0.5 * (np.cos(T) + np.sin(T)) + 0.5 * np.exp(-T)
    return abs(u[0] - exact)


@pytest.mark.parametrize(
    "method, order",
    [
        ("ab2", 2),
        ("ab3", 3),
        ("ab4", 4),
        ("bdf2", 2),
        ("bdf3", 3),
        ("bdf4", 4),
        ("bdf5", 5),
        ("bdf6", 6),
    ],
)
def test_measured_order(method, order):
    coarse, fine = _forced_decay(method, 40), _forced_decay(method, 80)
    assert np.log2(coarse / fine) > order - (0.5 if order == 6 else 0.3)


def test_bdf_coefficients():
    np.testing.assert_allclose(_bdf_coefficients(2), [1.5, -2, 0.5])
    np.testing.assert_allclose(_bdf_coefficients(3) * 6, [11, -18, 9, -2], atol=1e-13)
    for k in range(1, 7):  # consistency: sum a_j = 0, sum j a_j = -1
        a = _bdf_coefficients(k)
        assert a.sum() == pytest.approx(0, abs=1e-13)
        assert (np.arange(k + 1) * a).sum() == pytest.approx(-1)


def test_bdf_is_stable_for_stiff_problems():
    x = np.linspace(0, 1, 201)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    mode = np.sin(np.pi * x)
    lam = -((2 / h * np.sin(np.pi * h / 2)) ** 2)
    t = np.linspace(0, 0.5, 11)  # dt |lambda_max| = 8000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for method in ("bdf2", "bdf4"):
            u = TimeDependentPDE(Diff(0, h) ** 2, mode, bc, t).solve(method)
            # stable despite the large time step, and roughly right
            assert np.abs(u - np.exp(lam * 0.5) * mode).max() < 3e-3
    # the same with an iterative solver (outside the block above: old SciPy
    # versions warn about the default of `atol`)
    u = TimeDependentPDE(Diff(0, h) ** 2, mode, bc, t).solve(
        "bdf3", solver="gmres", preconditioner="ilu", rtol=1e-12
    )
    assert np.abs(u).max() < 0.01


def test_bdf_for_algebraic_and_nonlinear_equations():
    x = np.linspace(0, 1, 51)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    mode = np.sin(np.pi * x)
    lam = -((2 / h * np.sin(np.pi * h / 2)) ** 2)
    errors = []
    for steps in (20, 40):
        t = np.linspace(0, 0.1, steps + 1)
        u, w = TimeDependentPDE(
            BlockOperator([[d2, -1], [2, -1]]),
            (mode, np.zeros_like(x)),
            (bc, None),
            t,
            mass=(1, 0),
        ).solve("bdf2")
        np.testing.assert_allclose(w, 2 * u, atol=1e-14)
        errors.append(np.abs(u - np.exp((lam - 2) * 0.1) * mode).max())
    assert np.log2(errors[0] / errors[1]) > 1.8

    # the logistic equation u' = u (1 - u), solved with Newton's method
    errors = []
    for steps in (20, 40):
        t = np.linspace(0, 2, steps + 1)
        u = TimeDependentPDE(lambda u: u * (1 - u), np.full(3, 0.1), None, t).solve(
            "bdf3"
        )
        exact = 1 / (1 + 9 * np.exp(-2))
        errors.append(abs(u[0] - exact))
    assert np.log2(errors[0] / errors[1]) > 2.7


def test_leapfrog_conserves_the_energy_of_advection():
    n = 64
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    advection = -1 * Diff(0, h, periodic=True)
    t = np.linspace(0, 1, 401)
    energies, previous = [], []

    def callback(step, time, u):
        if previous:
            energies.append(np.dot(u, previous[-1]))
        previous.append(u.copy())

    TimeDependentPDE(advection, np.exp(-50 * (x - 0.5) ** 2), None, t).solve(
        "leapfrog", callback=callback
    )
    energies = np.array(energies)
    assert np.ptp(energies) < 1e-13 * energies[0]

    # order 2 against the solution of the semi-discrete problem
    errors = []
    for steps in (200, 400):
        t = np.linspace(0, 1, steps + 1)
        u = TimeDependentPDE(advection, np.sin(2 * np.pi * x), None, t).solve(
            "leapfrog"
        )
        speed = np.sin(2 * np.pi * h) / h
        errors.append(np.abs(u - np.sin(2 * np.pi * x - speed)).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.05)

    # the Asselin filter damps the waves a little
    damped = TimeDependentPDE(advection, np.sin(2 * np.pi * x), None, t).solve(
        "leapfrog", asselin=0.05
    )
    assert 0.99 < np.abs(damped).max() < 1 - 1e-4


def test_adams_bashforth_with_boundary_values():
    x = np.linspace(0, 1, 21)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = lambda t: np.sin(t)
    bc[-1] = 0
    t = np.linspace(0, 0.5, 501)
    u = TimeDependentPDE(0.1 * Diff(0, h) ** 2, 0 * x, bc, t).solve("ab3")
    assert u[0] == pytest.approx(np.sin(0.5))
    reference = TimeDependentPDE(0.1 * Diff(0, h) ** 2, 0 * x, bc, t).solve("rk4")
    np.testing.assert_allclose(u, reference, atol=1e-8)


def test_time_step_warnings():
    x = np.linspace(0, 1, 41)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    heat = Diff(0, h) ** 2
    with pytest.warns(RuntimeWarning, match="at most"):
        TimeDependentPDE(heat, x * (1 - x), bc, [0, 0.001, 0.002]).solve("ab2")
    with pytest.warns(RuntimeWarning, match="No smaller time step"):
        TimeDependentPDE(heat, x * (1 - x), bc, [0, 1e-4, 2e-4]).solve("leapfrog")


def test_stability_functions_and_stable_time_steps():
    x = np.linspace(0, 1, 50, endpoint=False)
    h = x[1] - x[0]
    heat = Diff(0, h, periodic=True) ** 2
    advection = -1 * Diff(0, h, periodic=True)
    # the real stability intervals of AB2, AB3, AB4: 1, 6/11, 3/10
    for method, interval in (("ab2", 1.0), ("ab3", 6 / 11), ("ab4", 0.3)):
        assert stable_time_step(heat, x.shape, method) == pytest.approx(
            interval * h**2 / 4, rel=1e-6
        )
    # leapfrog is stable on the imaginary axis up to |z| = 1, not on the real one
    largest = np.max(np.sin(2 * np.pi * np.arange(50) / 50)) / h
    assert stable_time_step(advection, x.shape, "leapfrog") == pytest.approx(
        1 / largest, rel=1e-6
    )
    assert stable_time_step(heat, x.shape, "leapfrog") == 0
    assert stable_time_step(heat, x.shape, "bdf2") == np.inf
    assert stable_time_step(heat, x.shape, "bdf5") == np.inf

    R = stability_function("leapfrog")
    assert R(0) == pytest.approx(1)
    np.testing.assert_allclose(R(np.array([0.5j, -0.5j])), 1)
    assert R(1.2j) > 1
    assert R(-0.1) > 1
    assert stability_function("bdf2")(1.5) == np.inf  # z = a_0
    assert stability_function("ab2")(np.zeros((2, 2))).shape == (2, 2)
    with pytest.raises(ValueError, match="one-step methods"):
        modified_equation(advection, "ab2", dt=0.01)


def test_input_validation():
    x = np.linspace(0, 1, 21)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    heat = 0.01 * Diff(0, h) ** 2
    with pytest.raises(ValueError, match="equally spaced"):
        TimeDependentPDE(heat, 0 * x, bc, [0, 0.1, 0.3]).solve("bdf2")
    with pytest.raises(ValueError, match="first order in time"):
        TimeDependentPDE(heat, 0 * x, bc, [0, 0.1], v0=0 * x).solve("ab2")
    with pytest.raises(ValueError, match="parameter of the method 'leapfrog'"):
        TimeDependentPDE(heat, 0 * x, bc, [0, 0.1]).solve("rk4", asselin=0.1)
    with pytest.raises(ValueError, match="0 <= asselin < 0.5"):
        TimeDependentPDE(heat, 0 * x, bc, [0, 0.1]).solve("leapfrog", asselin=0.7)
    with pytest.raises(ValueError, match="solver_options are not used"):
        TimeDependentPDE(heat, 0 * x, bc, [0, 0.1]).solve("ab2", rtol=1e-3)
    with pytest.raises(ValueError, match="'bdf2' to 'bdf6'"):
        TimeDependentPDE(
            BlockOperator([[heat, None], [None, -1]]),
            (0 * x, 0 * x),
            (bc, None),
            [0, 0.1],
            mass=(1, 0),
        ).solve("ab2")
