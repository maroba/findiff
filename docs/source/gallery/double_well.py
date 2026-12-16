"""The energy levels of a particle in a double well.

The stationary Schroedinger equation is an eigenvalue problem. In a double
well the lowest levels come in pairs: a symmetric and an antisymmetric
state with almost the same energy. The gap between them is the rate at
which the particle tunnels through the barrier.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, Identity


def potential(x):
    return 2 * (x**2 - 1.5**2) ** 2


def compute(n=601, levels=4):
    """Returns the grid, the energies and the normalized eigenstates."""
    x = np.linspace(-3.5, 3.5, n)
    dx = x[1] - x[0]

    hamiltonian = -0.5 * Diff(0, dx) ** 2 + potential(x) * Identity()

    bc = BoundaryConditions(x.shape)
    bc.set_boundary(0)

    energies, states = hamiltonian.eigsh(x.shape, k=levels, which="SM", bc=bc)
    states = states.T / np.sqrt(np.sum(states.T**2, axis=1, keepdims=True) * dx)

    return x, energies, states


def plot(result, path):
    import matplotlib.pyplot as plt

    x, energies, states = result
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=110)
    ax.plot(x, potential(x), color="#191919", linewidth=1.5)
    for k, (energy, state) in enumerate(zip(energies, states)):
        ax.axhline(energy, color="#c2c2c2", linewidth=0.8)
        ax.plot(x, energy + 1.2 * state, color=colors[k % 4], linewidth=2)
        ax.annotate(
            f"E = {energy:.3f}",
            (x[-1], energy),
            xytext=(4, 0),
            textcoords="offset points",
            va="bottom" if k % 2 else "top",
            fontsize=9,
            color="#191919",
        )
    ax.set_xlim(x[0], x[-1] + 1.1)
    ax.set_ylim(-0.5, energies[-1] + 2.5)
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("energy", color="#666666")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "double_well.png")
