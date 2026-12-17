"""A rod cools down: the heat equation.

The temperature u(x, t) of a rod with ends held at zero solves
u_t = D u_xx. The initial profile is the sum of two sine modes. Each mode
decays exponentially, the one with five times the wave number 25 times
faster, so the profile smooths out quickly before it fades. The equation is
solved with the method of lines and the Crank-Nicolson scheme.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, TimeDependentPDE

DIFFUSION = 0.01
MODES = {1: 1.0, 5: 0.5}  # wave number in units of pi: amplitude


def exact(x, t):
    return sum(
        amplitude * np.sin(k * np.pi * x) * np.exp(-DIFFUSION * (k * np.pi) ** 2 * t)
        for k, amplitude in MODES.items()
    )


def compute(n=101, end=16.0, steps=320, snapshots=(0, 0.25, 1, 4, 16)):
    """Returns the grid, the times of the snapshots and the temperatures."""
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]
    t = np.linspace(0, end, steps + 1)

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    pde = TimeDependentPDE(DIFFUSION * Diff(0, dx) ** 2, exact(x, 0), bc, t)
    history = pde.solve(method="crank-nicolson", store_every=1)

    rows = [int(np.argmin(np.abs(history.t - time))) for time in snapshots]
    return x, history.t[rows], history.u[rows]


def plot(result, path):
    import matplotlib.pyplot as plt

    x, times, temperatures = result
    colors = plt.get_cmap("inferno")(np.linspace(0.85, 0.15, len(times)))

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    for time, u, color in zip(times, temperatures, colors):
        ax.plot(x, exact(x, time), color="#191919", linewidth=0.8)
        ax.plot(x[::3], u[::3], "o", color=color, markersize=3.5, label=f"t = {time:g}")
    ax.plot([], [], color="#191919", linewidth=0.8, label="exact")
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("temperature", color="#666666")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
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
    plot(compute(), "heat_equation.png")
