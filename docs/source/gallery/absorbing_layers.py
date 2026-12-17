"""Waves that leave the grid: perfectly matched and absorbing layers.

A grid ends somewhere, but waves in open space should leave it without
coming back. With the condition u = 0 at the edges they are reflected. A
perfectly matched layer (PML) around the grid absorbs them instead: for the
Helmholtz equation it stretches the coordinates into the complex plane, and
for the wave equation in time a damping layer does the same job.
"""

import numpy as np
from scipy.special import hankel1

from findiff import PDE, PML, BoundaryConditions, Diff, Laplacian, TimeDependentPDE


def zero_on_edges(shape):
    bc = BoundaryConditions(shape)
    bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0
    return bc


def helmholtz(n=241, size=4.0, width=1.0, k=8.0):
    """A point source, (lap + k^2) u = delta, with and without a PML."""
    x = np.linspace(-size, size, n)
    h = x[1] - x[0]
    shape = (n, n)
    source = np.zeros(shape, dtype=complex)
    source[n // 2, n // 2] = 1 / h**2

    pml = PML([x, x], width=width, reflection=1e-6)
    with_pml = PDE(pml.laplacian(k) + k**2, source, zero_on_edges(shape)).solve()
    without = PDE(Laplacian(h=[h, h]) + k**2, source, zero_on_edges(shape)).solve()

    # the exact solution in open space
    line = x[n // 2 :]
    exact = -0.25j * hankel1(0, k * np.maximum(line, h / 10))
    return x, size - width, with_pml, without, exact


def pulse(n=241, size=3.0, width=1.0, end=8.0, reflection=1e-3):
    """A ring-shaped pulse of the wave equation u_tt = lap u, with an
    absorbing layer and with u = 0 at the edges: energy inside the layer."""
    x = np.linspace(-size, size, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X, Y)
    w = 0.15
    u0 = (1 - 2 * (r / w) ** 2) * np.exp(-((r / w) ** 2))  # a Ricker wavelet

    pml = PML([x, x], width=width, reflection=reflection)
    dx, dy = Diff(0, h), Diff(1, h)
    t = np.arange(0, end + 1e-9, 0.5 * h)

    energies = {}
    for name, damping in (
        ("absorbing layer", pml.damping()),
        ("u = 0 at the edges", None),
    ):
        solution = TimeDependentPDE(
            Laplacian(h=[h, h]),
            u0,
            zero_on_edges(X.shape),
            t,
            v0=np.zeros_like(u0),
            damping=damping,
        ).solve(method="verlet", store_every=4)
        energies[name] = np.array(
            [
                0.5 * np.sum((v**2 + dx(u) ** 2 + dy(u) ** 2)[pml.interior]) * h**2
                for u, v in zip(solution.u, solution.v)
            ]
        )
    return np.array(solution.t), energies


def compute(helmholtz_options=None, pulse_options=None):
    return helmholtz(**(helmholtz_options or {})), pulse(**(pulse_options or {}))


def plot(result, path):
    import matplotlib.pyplot as plt

    (x, inner, with_pml, without, exact), (t, energies) = result
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), dpi=110)
    scale = 0.5 * np.abs(exact[len(exact) // 4])

    for ax, field, title in (
        (axes[0], with_pml, "PML"),
        (axes[1], without, "u = 0 at the edges"),
    ):
        ax.imshow(
            field.real.T,
            origin="lower",
            extent=(x[0], x[-1], x[0], x[-1]),
            cmap="RdBu_r",
            vmin=-scale,
            vmax=scale,
        )
        ax.plot(
            [-inner, inner, inner, -inner, -inner],
            [-inner, -inner, inner, inner, -inner],
            color="#191919",
            linewidth=0.8,
            linestyle="--",
        )
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[2]
    half = x[len(x) // 2 :]
    inside = (half > 0.3) & (half <= inner)
    for field, color, label in (
        (with_pml, "#257de0", "PML"),
        (without, "#f47230", "u = 0 at the edges"),
    ):
        middle = field[len(x) // 2 :, len(x) // 2]
        ax.semilogy(
            half[inside],
            np.abs(middle - exact)[inside],
            color=color,
            linewidth=2,
            label=label,
        )
    ax.set_xlabel("distance from the source", color="#666666")
    ax.set_title("error against the exact solution", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[3]
    for (name, energy), color in zip(energies.items(), ("#257de0", "#f47230")):
        ax.semilogy(t, energy / energy[0], color=color, linewidth=2, label=name)
    ax.set_xlabel("t", color="#666666")
    ax.set_title("a pulse in time: energy inside", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    for ax in axes[2:]:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "absorbing_layers.png")
