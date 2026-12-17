"""Advection and diffusion with an outflow condition.

A substance is carried along by a flow of speed v and spreads by diffusion
with coefficient D. The steady concentration solves D u'' - v u' = 0. It is
held at u = 1 where the flow enters. Where it leaves, the Robin condition
u + (D / v) u' = 0 is set. The larger the Peclet number v / D, the thinner
the layer at the outlet.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Diff

SPEED = 1.0
DIFFUSIONS = (0.5, 0.1, 0.02)


def exact(x, diffusion):
    """The solution a + b exp(v x / D), written so that it cannot overflow."""
    small = np.exp(-SPEED / diffusion)
    return 1 - small / (small - 2) + np.exp(SPEED * (x - 1) / diffusion) / (small - 2)


def compute(n=201):
    """Returns the grid and the concentration for each diffusion coefficient."""
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]

    solutions = []
    for diffusion in DIFFUSIONS:
        operator = diffusion * Diff(0, dx) ** 2 - SPEED * Diff(0, dx)

        bc = BoundaryConditions(x.shape)
        bc[0] = 1  # inflow: u = 1
        bc[-1] = 1, Diff(0, dx), diffusion / SPEED, 0  # outflow: u + (D/v) u' = 0

        solutions.append(PDE(operator, np.zeros_like(x), bc).solve())

    return x, solutions


def plot(result, path):
    import matplotlib.pyplot as plt

    x, solutions = result
    colors = ["#257de0", "#f47230", "#00b894"]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    for diffusion, u, color in zip(DIFFUSIONS, solutions, colors):
        ax.plot(x, exact(x, diffusion), color="#191919", linewidth=0.8)
        ax.plot(
            x[::6],
            u[::6],
            "o",
            color=color,
            markersize=4,
            label=f"v / D = {SPEED / diffusion:g}",
        )
    ax.plot([], [], color="#191919", linewidth=0.8, label="exact")
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("concentration", color="#666666")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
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
    plot(compute(), "advection_diffusion.png")
