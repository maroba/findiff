"""Numerical dispersion: a wave packet on a periodic grid.

The advection equation u_t = -u_x moves every wave to the right with speed
one, so a wave packet keeps its shape and returns after one period. A finite
difference scheme moves short waves too slowly. The packet then lags behind
and leaves a train of wiggles: numerical dispersion. Higher orders and
compact schemes reduce it.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, TimeDependentPDE

SCHEMES = {
    "acc=2": {"acc": 2},
    "acc=6": {"acc": 6},
    "compact=3, acc=6": {"compact": 3, "acc": 6},
}
WAVENUMBER = 12  # of the carrier wave, about 11 grid points per wavelength


def packet(x, center):
    distance = (x - center + np.pi) % (2 * np.pi) - np.pi  # periodic
    return np.exp(-((distance / 0.35) ** 2)) * np.cos(WAVENUMBER * distance)


def simulate(frames=32, n=128, steps=800):
    """Returns the grid, the times and the solutions of each scheme."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx = x[1] - x[0]
    t = np.linspace(0, 2 * np.pi, steps + 1)  # one period
    u0 = packet(x, np.pi)
    no_boundary = BoundaryConditions(x.shape)  # a periodic grid has none

    solutions = {}
    for name, options in SCHEMES.items():
        d_dx = Diff(0, dx, periodic=True, **options)
        pde = TimeDependentPDE(-d_dx, u0, no_boundary, t)
        result = pde.solve(method="rk4", store_every=steps // frames)
        solutions[name] = result.u
    return x, result.t, solutions


def animate(x, times, solutions, path):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    colors = ["#f47230", "#257de0", "#00b894"]
    fig, axes = plt.subplots(3, 1, figsize=(6, 4.2), dpi=70, sharex=True)
    lines = []
    for ax, color, (name, u) in zip(axes, colors, solutions.items()):
        (exact,) = ax.plot(x, packet(x, np.pi), color="#c2c2c2", linewidth=2)
        (line,) = ax.plot(x, u[0], color=color, linewidth=1.5)
        lines.append((exact, line, u))
        ax.text(
            0.01,
            0.92,
            name,
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#191919",
        )
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlim(x[0], x[-1])
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[-1].set_xticks([0, np.pi, 2 * np.pi])
    axes[-1].set_xticklabels(["0", "π", "2π"])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.08, hspace=0.1)

    def update(frame):
        changed = []
        for exact, line, u in lines:
            exact.set_ydata(packet(x, np.pi + times[frame]))
            line.set_ydata(u[frame])
            changed += [exact, line]
        return changed

    animation = FuncAnimation(fig, update, frames=len(times), interval=120)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "dispersion.gif")
