"""The hydrogen atom on a non-uniform grid.

The radial Schroedinger equation of the s states of hydrogen is, in atomic
units, -u''/2 - u/r = E u with u(0) = 0. The wave functions vary fast near
the nucleus and slowly far away, so the grid is dense at r = 0 and coarse
outside. The exact energies are -1/(2 n^2).
"""

import numpy as np

from findiff import BoundaryConditions, Diff, Identity

R_MAX = 80.0  # the grid ends where the bound states have died out


def energies_and_states(r, levels=4):
    """Solves the radial equation on the grid r, which starts at 0."""
    potential = np.zeros_like(r)
    potential[1:] = -1 / r[1:]  # r = 0 has a boundary condition instead

    hamiltonian = -0.5 * Diff(0, r) ** 2 + potential * Identity()

    bc = BoundaryConditions(r.shape)
    bc[0] = 0
    bc[-1] = 0

    # On a non-uniform grid the matrix is not symmetric, so eigs instead of
    # eigsh. Shift-invert finds the eigenvalues closest to sigma.
    energies, states = hamiltonian.eigs(r.shape, k=levels, sigma=-1, bc=bc)
    states = states.real.T
    # normalize: the integral of u^2 over r is one (trapezoidal rule)
    weights = np.gradient(r)
    states /= np.sqrt(np.sum(states**2 * weights, axis=1, keepdims=True))
    return energies.real, states


def compute(n=100, levels=4):
    """Returns both grids with the energies and the states found on them."""
    s = np.linspace(0, 1, n)
    uniform = R_MAX * s
    clustered = R_MAX * np.sinh(5 * s) / np.sinh(5)  # dense near the nucleus

    return {
        "uniform": (uniform, *energies_and_states(uniform, levels)),
        "non-uniform": (clustered, *energies_and_states(clustered, levels)),
    }


def plot(result, path):
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    r, energies, states = result["non-uniform"]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 4.2), dpi=110, width_ratios=(3, 2)
    )
    for k, (state, color) in enumerate(zip(states, colors)):
        sign = np.sign(state[np.argmax(np.abs(state))])
        left.plot(r, sign * state, color=color, linewidth=1.8, label=f"n = {k + 1}")
    left.plot(r, np.full_like(r, -0.62), "|", color="#666666", markersize=6)
    left.text(0.3, -0.53, "grid points", va="center", fontsize=9, color="#666666")
    left.set_xlim(0, 35)
    left.set_ylim(-0.7, 0.85)
    left.set_xlabel("distance from the nucleus r (Bohr radii)", color="#666666")
    left.set_ylabel("radial wave function u(r)", color="#666666")
    left.legend(frameon=False, fontsize=9, loc="upper right")

    levels = np.arange(1, len(energies) + 1)
    exact = -0.5 / levels**2
    width = 0.38
    for offset, (name, color) in zip(
        (-width / 2, width / 2), (("uniform", "#c2c2c2"), ("non-uniform", "#257de0"))
    ):
        error = np.abs(result[name][1] / exact - 1)
        right.bar(levels + offset, error, width, color=color, label=f"{name} grid")
    right.set_yscale("log")
    right.set_xticks(levels)
    right.set_xlabel("level n", color="#666666")
    right.set_ylabel("relative error of the energy", color="#666666")
    right.legend(frameon=False, fontsize=9, loc="upper right")

    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "hydrogen.png")
