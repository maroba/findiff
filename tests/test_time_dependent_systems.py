"""Time-dependent systems of PDEs: TimeDependentPDE with several fields."""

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
from findiff.ivp import MOLSolution


def _grid(n=41):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    return x, h, bc


@pytest.mark.parametrize("method", ["crank-nicolson", "backward-euler", "rk4"])
def test_wave_equation_as_system_is_the_second_order_solver(method):
    x, h, bc = _grid()
    d2 = Diff(0, h) ** 2
    t = np.linspace(0, 0.5, 81)
    u0 = np.sin(np.pi * x)
    v0 = np.sin(2 * np.pi * x)
    wave = BlockOperator([[None, 1], [d2, None]])
    u, v = TimeDependentPDE(wave, (u0, v0), (bc, bc), t).solve(method)
    second = TimeDependentPDE(d2, u0, bc, t, v0=v0).solve(method, store_every=1)
    np.testing.assert_allclose(u, second.final, atol=1e-12)
    # the velocity of the second-order solver is not fixed on the boundary
    np.testing.assert_allclose(v[1:-1], second.v[-1][1:-1], atol=1e-12)


def test_linear_reaction_diffusion_system_is_exact():
    x, h, bc = _grid(51)
    d2 = Diff(0, h) ** 2
    a, b = 1.0, 2.0
    system = BlockOperator([[d2 - a, b], [a, d2 - b]])
    # sin(pi x) is an eigenvector of the discrete d2
    lam = -((2 / h * np.sin(np.pi * h / 2)) ** 2)
    w, V = np.linalg.eig(np.array([[lam - a, b], [a, lam - b]]))
    start = np.array([1.0, 0.5])
    T = 0.3
    amplitude = (V @ (np.exp(w * T) * np.linalg.solve(V, start))).real
    mode = np.sin(np.pi * x)
    t = np.linspace(0, T, 3001)
    u, v = TimeDependentPDE(
        system, (start[0] * mode, start[1] * mode), (bc, bc), t
    ).solve("rk4")
    np.testing.assert_allclose(u, amplitude[0] * mode, atol=1e-12)
    np.testing.assert_allclose(v, amplitude[1] * mode, atol=1e-12)

    # the same with a function of the fields, implicitly with Newton's method
    def rate(fields):
        u, v = fields
        return d2(u) - a * u + b * v, d2(v) + a * u - b * v

    u2, v2 = TimeDependentPDE(
        rate, (start[0] * mode, start[1] * mode), (bc, bc), t[::10]
    ).solve("crank-nicolson")
    np.testing.assert_allclose(u2, amplitude[0] * mode, atol=1e-5)
    np.testing.assert_allclose(v2, amplitude[1] * mode, atol=1e-5)


@pytest.mark.parametrize("method", ["rk4", "crank-nicolson"])
def test_maxwell_on_a_staggered_grid(method):
    errors = []
    for n in (40, 80):
        h = 1 / n
        nodes = np.linspace(0, 1, n + 1)
        midpoints = (np.arange(n) + 0.5) * h
        maxwell = BlockOperator(
            [[None, Diff(0, h, to="nodes")], [Diff(0, h, to="midpoints"), None]]
        )
        bc = BoundaryConditions(nodes.shape)
        bc[0] = 0
        bc[-1] = 0
        k, T = 2 * np.pi, 1.0
        t = np.linspace(0, T, 2 * n + 1)
        E, H = TimeDependentPDE(
            maxwell, (np.sin(k * nodes), np.zeros(n)), (bc, None), t
        ).solve(method)
        errors.append(
            max(
                np.abs(E - np.sin(k * nodes) * np.cos(k * T)).max(),
                np.abs(H - np.cos(k * midpoints) * np.sin(k * T)).max(),
            )
        )
    assert np.log2(errors[0] / errors[1]) > 1.9


def test_algebraic_equations_with_mass():
    x, h, bc = _grid(51)
    d2 = Diff(0, h) ** 2
    # u_t = u_xx + v, 0 = u - v: the heat equation with growth
    system = BlockOperator([[d2, 1], [1, -1]])
    lam = -((2 / h * np.sin(np.pi * h / 2)) ** 2)
    mode = np.sin(np.pi * x)
    errors = []
    for steps in (100, 200):
        t = np.linspace(0, 0.1, steps + 1)
        u, v = TimeDependentPDE(
            system, (mode, np.zeros_like(x)), (bc, None), t, mass=(1, 0)
        ).solve("backward-euler")
        np.testing.assert_allclose(v, u, atol=1e-14)
        errors.append(np.abs(u - np.exp((lam + 1) * 0.1) * mode).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(1, abs=0.05)

    # the same with a function of the fields
    def rate(fields):
        u, v = fields
        return d2(u) + v, u - v

    u2, v2 = TimeDependentPDE(
        rate, (mode, np.zeros_like(x)), (bc, None), t, mass=[1, 0]
    ).solve("backward-euler")
    np.testing.assert_allclose(u2, u, atol=1e-8)

    # a mass of ones changes nothing
    u3, _ = TimeDependentPDE(
        BlockOperator([[d2, None], [None, d2]]), (mode, mode), (bc, bc), t, mass=(1, 1)
    ).solve("crank-nicolson")
    u4 = TimeDependentPDE(d2, mode, bc, t).solve("crank-nicolson")
    np.testing.assert_allclose(u3, u4, atol=1e-14)


def test_stored_solution_has_one_array_per_field():
    x, h, bc = _grid(21)
    wave = BlockOperator([[None, 1], [Diff(0, h) ** 2, None]])
    t = np.linspace(0, 0.2, 21)
    sol = TimeDependentPDE(wave, (np.sin(np.pi * x), 0 * x), (bc, bc), t).solve(
        store_every=5
    )
    assert isinstance(sol, MOLSolution)
    assert [u.shape for u in sol.u] == [(5, 21), (5, 21)]
    assert sol.v is None
    u, v = sol.final
    np.testing.assert_allclose(sol.t, t[::5])
    np.testing.assert_allclose(sol[0][0], np.sin(np.pi * x), atol=1e-15)
    final = TimeDependentPDE(wave, (np.sin(np.pi * x), 0 * x), (bc, bc), t).solve()
    np.testing.assert_allclose(u, final[0])

    # of second order in time, with velocities and damping
    coupled = BlockOperator([[Diff(0, h) ** 2, None], [None, Diff(0, h) ** 2]])
    sol = TimeDependentPDE(
        coupled,
        (np.sin(np.pi * x), np.sin(np.pi * x)),
        (bc, bc),
        t,
        v0=(0 * x, 0 * x),
        damping=(0.0, 1.0),
    ).solve("verlet", store_every=10)
    assert [v.shape for v in sol.v] == [(3, 21), (3, 21)]
    d2 = Diff(0, h) ** 2
    for field, gamma in ((0, 0.0), (1, 1.0)):
        single = TimeDependentPDE(
            d2, np.sin(np.pi * x), bc, t, v0=0 * x, damping=gamma
        ).solve("verlet")
        np.testing.assert_allclose(sol.final[field], single, atol=1e-14)
    damped = TimeDependentPDE(
        coupled, (x, x), (bc, bc), t, v0=(0 * x, 0 * x), damping=0.5
    ).solve("rk4")
    np.testing.assert_allclose(damped[0], damped[1])


def test_source_boundary_values_filter_and_callback():
    x, h, bc = _grid(41)
    d2 = Diff(0, h) ** 2
    heat = BlockOperator([[d2, None], [None, d2]])
    bc_v = BoundaryConditions(x.shape)
    bc_v[0] = lambda t: np.sin(t)
    bc_v[-1] = lambda t: np.full(x.shape, np.sin(t))  # values of the whole grid
    t = np.linspace(0, 1.0, 101)
    seen = []

    def callback(step, time, fields):
        seen.append((step, fields[0].shape))

    u, v = TimeDependentPDE(
        heat, (0 * x, 0 * x), (bc, bc_v), t, source=(1.0, lambda_zero(x))
    ).solve("backward-euler", callback=callback)
    assert v[0] == pytest.approx(np.sin(1.0))
    assert v[-1] == pytest.approx(np.sin(1.0))
    assert u.max() > 0
    assert seen[0] == (1, (41,))

    u2, v2 = TimeDependentPDE(
        heat, (0 * x, 0 * x), (bc, bc_v), t, source=lambda time: (1.0, 0 * x)
    ).solve("backward-euler", filter=lambda fields: (fields[0], fields[1]))
    np.testing.assert_allclose(u2, u, atol=1e-14)

    stop = TimeDependentPDE(heat, (0 * x, 0 * x), (bc, bc_v), t).solve(
        "crank-nicolson", callback=lambda step, time, fields: step < 3, store_every=1
    )
    assert len(stop.t) == 4


def lambda_zero(x):
    return np.zeros_like(x)


def test_imex_and_scipy_methods():
    x, h, bc = _grid(41)
    d2 = Diff(0, h) ** 2
    diffusion = BlockOperator([[0.1 * d2, None], [None, 0.05 * d2]])

    def reaction(fields):
        u, v = fields
        return -u * v, u * v

    def everything(fields, t):
        du, dv = diffusion(fields)
        ru, rv = reaction(fields)
        return du + ru, dv + rv

    t = np.linspace(0, 0.5, 51)
    start = (np.sin(np.pi * x), np.sin(np.pi * x) ** 2)
    imex = TimeDependentPDE(diffusion, start, (bc, bc), t, explicit=reaction).solve(
        "imex-rk3"
    )
    reference = TimeDependentPDE(everything, start, (bc, bc), t).solve(
        "RK45", rtol=1e-10, atol=1e-12
    )
    for a, b in zip(imex, reference):
        np.testing.assert_allclose(a, b, atol=1e-5)
    implicit = TimeDependentPDE(
        everything,
        start,
        (bc, bc),
        t,
        jacobian=lambda fields: BlockOperator(
            [
                [0.1 * d2 - fields[1] * Identity(), -fields[0] * Identity()],
                [fields[1] * Identity(), 0.05 * d2 + fields[0] * Identity()],
            ]
        ),
    ).solve("crank-nicolson")
    for a, b in zip(implicit, reference):
        np.testing.assert_allclose(a, b, atol=1e-4)
    sparse_pattern = TimeDependentPDE(
        everything,
        start,
        (bc, bc),
        t,
        sparsity=BlockOperator([[d2, 1], [1, d2]]),
    ).solve("backward-euler")
    with_time = TimeDependentPDE(
        everything,
        start,
        (bc, bc),
        t,
        jacobian=lambda fields, time: BlockOperator(
            [
                [0.1 * d2 - fields[1] * Identity(), -fields[0] * Identity()],
                [fields[1] * Identity(), 0.05 * d2 + fields[0] * Identity()],
            ]
        ).matrix([x.shape, x.shape]),
    ).solve("backward-euler")
    for a, b in zip(sparse_pattern, with_time):
        np.testing.assert_allclose(a, b, atol=1e-8)
    gmres = TimeDependentPDE(diffusion, start, (bc, bc), t).solve(
        "crank-nicolson", solver="gmres", preconditioner="ilu", rtol=1e-12
    )
    direct = TimeDependentPDE(diffusion, start, (bc, bc), t).solve("crank-nicolson")
    for a, b in zip(gmres, direct):
        np.testing.assert_allclose(a, b, atol=1e-9)


def test_explicit_time_step_check_and_stability_of_blocks():
    x, h, bc = _grid(41)
    heat = BlockOperator([[Diff(0, h) ** 2, None], [None, Diff(0, h) ** 2]])
    with pytest.warns(RuntimeWarning, match="too large"):
        TimeDependentPDE(heat, (x, x), (bc, bc), [0, 0.01]).solve("forward-euler")
    with pytest.warns(RuntimeWarning, match="unstable"):
        TimeDependentPDE(
            BlockOperator([[Diff(0, h, acc=6) ** 2, None], [None, 1]]),
            (x, x),
            (bc, None),
            [0, 0.01],
        )


def test_block_operator_applies_to_fields_of_different_shapes():
    h = 0.1
    staggered = BlockOperator(
        [[None, Diff(0, h, to="nodes")], [Diff(0, h, to="midpoints"), None]]
    )
    E, H = staggered((np.arange(11.0), np.arange(10.0)))
    assert E.shape == (11,) and H.shape == (10,)
    np.testing.assert_allclose(H, 10.0)


def test_input_validation():
    x, h, bc = _grid(21)
    d2 = Diff(0, h) ** 2
    heat = BlockOperator([[d2, None], [None, d2]])
    t = [0.0, 0.1]
    with pytest.raises(ValueError, match="u0` as a tuple"):
        TimeDependentPDE(heat, x, (bc, bc), t)
    with pytest.raises(TypeError, match="numeric"):
        TimeDependentPDE(heat, (x, np.array(["a"] * 21)), (bc, bc), t)
    with pytest.raises(ValueError, match="acts on 2 fields, but u0 has 3"):
        TimeDependentPDE(heat, (x, x, x), (bc, bc), t)
    with pytest.raises(ValueError, match="one entry per field"):
        TimeDependentPDE(heat, (x, x), (bc,), t)
    with pytest.raises(ValueError, match="have the shape"):
        TimeDependentPDE(heat, (x, x[:-1]), (bc, bc), t)
    with pytest.raises(ValueError, match="needs equation 1 on the points"):
        TimeDependentPDE(
            BlockOperator([[d2, None], [None, Diff(0, h, to="midpoints")]]),
            (x, x),
            (bc, None),
            t,
        )
    with pytest.raises(TypeError, match="BlockOperator or a function"):
        TimeDependentPDE(d2, (x, x), (bc, bc), t)
    with pytest.raises(ValueError, match="v0 of field 1"):
        TimeDependentPDE(heat, (x, x), (bc, bc), t, v0=(x, x[:-1]))
    with pytest.raises(ValueError, match="1 for an equation"):
        TimeDependentPDE(heat, (x, x), (bc, bc), t, mass=(1, 0.5))
    with pytest.raises(ValueError, match="first order in time"):
        TimeDependentPDE(heat, (x, x), (bc, bc), t, v0=(x, x), mass=(1, 0))
    with pytest.raises(ValueError, match="systems of equations"):
        TimeDependentPDE(d2, x, bc, t, mass=(1,))

    pde = TimeDependentPDE(heat, (x, x), (bc, None), t, mass=(1, 0))
    with pytest.raises(ValueError, match="backward-euler"):
        pde.solve("crank-nicolson")
    pde = TimeDependentPDE(heat, (x, x), None, t)
    with pytest.raises(ValueError, match="ADI"):
        pde.solve("adi")
    with pytest.raises(ValueError, match="Multigrid"):
        pde.solve(solver="multigrid")
    with pytest.raises(ValueError, match="Multigrid"):
        pde.solve(solver="gmres", preconditioner="multigrid")
    with pytest.raises(TypeError, match="callable"):
        pde.solve(filter=3)

    for wrong, match in (
        (lambda f: f[0], "tuple with one array per field"),
        (lambda f: (f[0], f[0][:-1]), "shape"),
        (lambda f: (f[0], np.array(["a"] * 21)), "non-numeric"),
    ):
        with pytest.raises((ValueError, TypeError), match=match):
            TimeDependentPDE(wrong, (x, x), (bc, bc), t).solve("rk4")
    with pytest.raises(ValueError, match="The filter"):
        TimeDependentPDE(heat, (x, x), (bc, bc), t).solve(
            "crank-nicolson", filter=lambda f: f[0]
        )


def test_complex_fields_and_repr():
    x, h, bc = _grid(21)
    d2 = Diff(0, h) ** 2
    schroedinger = BlockOperator([[1j * d2, None], [None, 1j * d2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi, phi = TimeDependentPDE(
            schroedinger,
            (np.sin(np.pi * x) + 0j, np.sin(2 * np.pi * x)),
            (bc, bc),
            np.linspace(0, 0.01, 11),
        ).solve()
    assert np.iscomplexobj(psi) and np.iscomplexobj(phi)
    from findiff.systems import _Stacked

    assert "stacked" in repr(_Stacked(schroedinger, [x.shape, x.shape]))
