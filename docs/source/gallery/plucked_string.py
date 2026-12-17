"""A plucked string: the wave equation with a kink.

A string of length one, fixed at both ends, is pulled up at x = 0.3 and let
go. Its displacement solves u_tt = u_xx. The exact solution is the sum of two
copies of the initial shape that travel to the left and to the right and are
reflected at the ends with the opposite sign (d'Alembert).
"""

import numpy as np

from findiff import BoundaryConditions, Diff, TimeDependentPDE

PLUCK = 0.3  # where the string is pulled up


def initial(x):
    return np.where(x < PLUCK, x / PLUCK, (1 - x) / (1 - PLUCK))


def exact(x, t):
    """d'Alembert's solution with the initial shape continued as an odd
    function of period two."""

    def continued(s):
        s = np.mod(s, 2)
        return np.where(s <= 1, initial(np.minimum(s, 1)), -initial(2 - s))

    return (continued(x - t) + continued(x + t)) / 2


def simulate(frames=40, n=201, courant=0.5):
    """Returns the grid, the times and the displacement over one period.
    `courant` is the time step in units of the grid spacing."""
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    steps = frames * round(2 / (courant * dx) / frames)
    t = np.linspace(0, 2, steps + 1)  # one period: the wave runs there and back
    pde = TimeDependentPDE(Diff(0, dx) ** 2, initial(x), bc, t, v0=np.zeros_like(x))
    solution = pde.solve(method="verlet", store_every=steps // frames)
    return x, solution.t, solution.u


def animate(x, t, u, path):
    """Writes the animation: the string above, its error below."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6, 4), dpi=70, sharex=True, height_ratios=(3, 2)
    )
    exact_line = top.plot(x, exact(x, t[0]), color="#191919", linewidth=1)[0]
    string = top.plot(x, u[0], color="#257de0", linewidth=2.5, alpha=0.8)[0]
    error = bottom.plot(x, u[0] - exact(x, t[0]), color="#f47230", linewidth=1.5)[0]
    label = top.text(
        0.98,
        0.95,
        "",
        transform=top.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#666666",
    )
    top.set_ylim(-1.1, 1.1)
    top.set_ylabel("displacement", color="#666666")
    bottom.set_ylim(-0.03, 0.03)
    bottom.set_ylabel("error", color="#666666")
    bottom.set_xlabel("x", color="#666666")
    for ax in (top, bottom):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()

    def update(frame):
        reference = exact(x, t[frame])
        exact_line.set_ydata(reference)
        string.set_ydata(u[frame])
        error.set_ydata(u[frame] - reference)
        label.set_text(f"t = {t[frame]:.2f}")
        return exact_line, string, error, label

    animation = FuncAnimation(fig, update, frames=len(u), interval=100)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "plucked_string.gif")
