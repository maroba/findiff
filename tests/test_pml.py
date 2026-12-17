import numpy as np
import pytest
from scipy.special import hankel1

from findiff import (
    PDE,
    PML,
    BoundaryConditions,
    Diff,
    Laplacian,
    TimeDependentPDE,
)


def zero_on_edges(shape):
    bc = BoundaryConditions(shape)
    if len(shape) == 1:
        bc[0], bc[-1] = 0, 0
    else:
        bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0
    return bc


def reflection_1d(n, width=0.5, reflection=1e-6, k=20.0, coords=None):
    """An incoming wave e^{ikx} from x = 0; the amplitude of the wave that
    comes back from the layer at the right end of [0, 2]."""
    x = np.linspace(0, 2, n) if coords is None else coords
    h = x[1] - x[0]
    pml = PML(x, width=(0, width), reflection=reflection)
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u = PDE(pml.laplacian(k) + k**2, np.zeros(len(x), dtype=complex), bc).solve()
    inside = pml.interior
    kd = np.arccos(1 - k**2 * h**2 / 2) / h  # the wavenumber on the grid
    waves = np.stack([np.exp(1j * kd * x[inside]), np.exp(-1j * kd * x[inside])], 1)
    (forward, backward), *_ = np.linalg.lstsq(waves, u[inside], rcond=None)
    return abs(backward / forward), np.max(
        np.abs(waves @ [forward, backward] - u[inside])
    )


def point_source(n, size=4.0, width=1.0, k=6.0, with_pml=True):
    x = np.linspace(-size, size, n)
    h = x[1] - x[0]
    f = np.zeros((n, n), dtype=complex)
    f[n // 2, n // 2] = 1 / h**2
    pml = PML([x, x], width=width)
    operator = pml.laplacian(k) if with_pml else Laplacian(h=[h, h])
    u = PDE(operator + k**2, f, zero_on_edges((n, n))).solve()
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X, Y)
    exact = -0.25j * hankel1(0, k * np.maximum(r, 1e-12))
    mask = pml.interior & (r > 1)
    return np.max(np.abs(u - exact)[mask])


def test_reflection_of_a_plane_wave_is_small_and_falls_with_h():
    coarse, residual = reflection_1d(401)
    fine, _ = reflection_1d(801)
    assert residual < 1e-10  # the solution outside is two plane waves
    assert coarse < 3e-5
    assert fine < coarse / 2.5


def test_a_wider_layer_reflects_less():
    narrow, _ = reflection_1d(801, width=0.25)
    wide, _ = reflection_1d(801, width=0.5)
    assert wide < narrow / 3


def test_without_a_layer_everything_is_reflected():
    x = np.linspace(0, 2, 401)
    h = x[1] - x[0]
    k = 20.0
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u = PDE(Diff(0, h) ** 2 + k**2, np.zeros(401, dtype=complex), bc).solve()
    assert np.max(np.abs(u - np.exp(1j * k * x))) > 0.5


def test_point_source_in_2d_converges_to_the_open_space_solution():
    coarse = point_source(161)
    fine = point_source(321)
    assert coarse < 5e-3
    assert 3.5 < coarse / fine < 4.5
    assert point_source(161, with_pml=False) > 30 * coarse


def test_non_equidistant_coordinates():
    x = np.linspace(0, 2, 801)
    x = x + 0.002 * np.sin(np.pi * x)  # slightly non-uniform, same endpoints
    k = 20.0
    pml = PML(x, width=(0, 0.5))
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u = PDE(pml.laplacian(k) + k**2, np.zeros(801, dtype=complex), bc).solve()
    inside = pml.interior
    assert np.max(np.abs(u[inside] - np.exp(1j * k * x[inside]))) < 0.05


def test_laplacian_is_the_stretched_composition():
    # (1/s) d/dx (1/s) d/dx, composed from first derivatives, and the compact
    # form agree up to O(h^2)
    k = 4.0
    differences = []
    for n in (101, 201):
        x = np.linspace(0, 1, 2 * n - 1)
        y = np.linspace(0, 2, n)
        pml = PML([x, y], width=[0.25, (0.5, 0)], order=3)
        X, Y = np.meshgrid(x, y, indexing="ij")
        f = np.sin(3 * X) * np.cos(2 * Y)
        composed = sum(pml.diff(axis, k)(pml.diff(axis, k)(f)) for axis in (0, 1))
        compact = pml.laplacian(k)(f)
        differences.append(np.max(np.abs(composed - compact)[3:-3, 3:-3]))
        plain = Laplacian(h=[x[1] - x[0], y[1] - y[0]])(f)
        assert np.allclose(compact[pml.interior], plain[pml.interior])
    assert differences[1] < 0.01 * np.max(np.abs(compact))
    assert 3.5 < differences[0] / differences[1] < 4.5


def test_profile_stretch_and_damping():
    x = np.linspace(0, 3, 301)
    pml = PML(x, width=1.0, reflection=1e-4, order=2)
    (sigma,) = pml.sigma
    peak = 3 * np.log(1e4) / 2
    assert sigma[0] == pytest.approx(peak) and sigma[-1] == pytest.approx(peak)
    assert np.all(sigma[(x > 1) & (x < 2)] == 0)
    # the nominal reflection: exp(-2 int sigma)
    layer = x >= 2
    integral = np.sum(np.diff(x[layer]) * (sigma[layer][1:] + sigma[layer][:-1]) / 2)
    assert np.exp(-2 * integral) == pytest.approx(1e-4, rel=1e-3)
    (s,) = pml.stretch(5.0)
    assert np.allclose(s, 1 + 1j * sigma / 5)
    assert np.allclose(pml.damping(speed=2.0), 4 * sigma)
    assert pml.interior.sum() == np.count_nonzero(sigma == 0)


def test_damping_and_interior_in_2d_add_the_axes():
    x = np.linspace(0, 1, 21)
    y = np.linspace(0, 2, 31)
    pml = PML([x, y], width=[0.2, (0, 0.5)])
    sx, sy = pml.sigma
    assert np.allclose(pml.damping(), 2 * (sx[:, None] + sy[None, :]))
    assert np.array_equal(pml.interior, (sx[:, None] == 0) & (sy[None, :] == 0))
    assert np.all(sy[y < 1.5] == 0)
    assert "PML(grid shape (21, 31)" in repr(pml)


def test_three_dimensions():
    x = np.linspace(-1, 1, 9)
    pml = PML([x, x, x], width=0.25)
    assert pml.shape == (9, 9, 9)
    assert pml.laplacian(3.0).matrix((9, 9, 9)).shape == (729, 729)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"coords": "abc", "width": 1}, TypeError, "coords"),
        ({"coords": np.array([0.0, 1.0]), "width": 0.1}, ValueError, "at least 3"),
        ({"coords": np.array([0.0, 2.0, 1.0]), "width": 0.1}, ValueError, "increasing"),
        ({"coords": np.linspace(0, 1, 11), "width": 0.6}, ValueError, "no interior"),
        ({"coords": np.linspace(0, 1, 11), "width": -0.1}, ValueError, "negative"),
        (
            {"coords": np.linspace(0, 1, 11), "width": 0.1, "reflection": 1.5},
            ValueError,
            "reflection",
        ),
        (
            {"coords": np.linspace(0, 1, 11), "width": 0.1, "order": -1},
            ValueError,
            "order",
        ),
        (
            {"coords": [np.linspace(0, 1, 11)] * 2, "width": [0.1]},
            ValueError,
            "each of",
        ),
        (
            {"coords": [np.linspace(0, 1, 11)] * 2, "width": [0.1, (1, 2, 3)]},
            ValueError,
            "pair",
        ),
    ],
)
def test_invalid_arguments(kwargs, error, match):
    with pytest.raises(error, match=match):
        PML(**kwargs)


def test_invalid_wavenumber_and_axis():
    pml = PML(np.linspace(0, 1, 11), width=0.2)
    with pytest.raises(ValueError, match="wavenumber must be positive"):
        pml.laplacian(0)
    with pytest.raises(ValueError, match="axis 1 does not exist"):
        pml.diff(1, 2.0)


# ---------------------------------------------------------------------------
# Damping in time
# ---------------------------------------------------------------------------


def damped_mode(n=41, gamma=0.8):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    lam = 4 / h**2 * np.sin(np.pi * h / 2) ** 2
    omega = np.sqrt(lam - gamma**2 / 4)
    u0 = np.sin(np.pi * x)

    def exact(t):
        return (
            u0
            * np.exp(-gamma * t / 2)
            * (np.cos(omega * t) + gamma / (2 * omega) * np.sin(omega * t))
        )

    return x, Diff(0, h) ** 2, zero_on_edges(x.shape), u0, exact


@pytest.mark.parametrize(
    "method, order",
    [("verlet", 2), ("rk4", 4), ("crank-nicolson", 2), ("backward-euler", 1)],
)
def test_damped_wave_converges_with_the_order_of_the_method(method, order):
    x, d2, bc, u0, exact = damped_mode()
    errors = []
    for nt in (100, 200, 400):
        u = TimeDependentPDE(
            d2, u0, bc, np.linspace(0, 2, nt + 1), v0=0 * u0, damping=0.8
        ).solve(method=method)
        errors.append(np.max(np.abs(u - exact(2))))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > order - 0.15)


@pytest.mark.parametrize("method", ["DOP853", "Radau", "LSODA"])
def test_damped_wave_with_scipy(method):
    x, d2, bc, u0, exact = damped_mode()
    u = TimeDependentPDE(
        d2, u0, bc, np.linspace(0, 2, 3), v0=0 * u0, damping=0.8
    ).solve(method=method, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(u - exact(2))) < 1e-8


def test_variable_damping_agrees_between_methods():
    x, d2, bc, u0, exact = damped_mode()
    gamma = 3 * x**2
    t = np.linspace(0, 2, 1601)
    results = [
        TimeDependentPDE(d2, u0, bc, t, v0=0 * u0, damping=gamma).solve(method=m)
        for m in ("verlet", "rk4", "crank-nicolson")
    ]
    results.append(
        TimeDependentPDE(d2, u0, bc, t[[0, -1]], v0=0 * u0, damping=gamma).solve(
            method="Radau", rtol=1e-10, atol=1e-12
        )
    )
    for u in results[1:]:
        assert np.max(np.abs(u - results[0])) < 1e-5


def test_verlet_is_stable_for_strong_damping():
    x, d2, bc, u0, exact = damped_mode()
    h = x[1] - x[0]
    t = np.arange(0, 1, 0.5 * h)
    u = TimeDependentPDE(d2, u0, bc, t, v0=0 * u0, damping=1e4).solve(method="verlet")
    assert np.all(np.isfinite(u)) and np.max(np.abs(u)) <= 1


def test_absorbing_layer_lets_a_pulse_leave():
    x = np.linspace(-3, 3, 601)
    dx = x[1] - x[0]
    pml = PML(x, width=1.0, reflection=1e-3)
    u0 = (1 - 2 * (x / 0.1) ** 2) * np.exp(-((x / 0.1) ** 2))
    t = np.arange(0, 6, 0.5 * dx)
    bc = zero_on_edges(x.shape)
    absorbed = TimeDependentPDE(
        Diff(0, dx) ** 2, u0, bc, t, v0=0 * x, damping=pml.damping()
    ).solve(method="verlet")
    reflected = TimeDependentPDE(Diff(0, dx) ** 2, u0, bc, t, v0=0 * x).solve(
        method="verlet"
    )
    assert np.max(np.abs(absorbed[pml.interior])) < 3e-3
    assert np.max(np.abs(reflected[pml.interior])) > 0.5


def test_damping_errors():
    x, d2, bc, u0, exact = damped_mode()
    t = [0.0, 1.0]
    with pytest.raises(ValueError, match="second order in time"):
        TimeDependentPDE(d2, u0, bc, t, damping=1.0)
    with pytest.raises(ValueError, match="real and finite"):
        TimeDependentPDE(d2, u0, bc, t, v0=0 * u0, damping=1j)
    with pytest.raises(ValueError, match="real and finite"):
        TimeDependentPDE(d2, u0, bc, t, v0=0 * u0, damping=np.nan)
    with pytest.raises(ValueError, match="does not fit the grid"):
        TimeDependentPDE(d2, u0, bc, t, v0=0 * u0, damping=np.ones(3))
