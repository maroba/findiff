"""A driven oscillator as a boundary value problem.

The equation u'' - u' + 5 u = cos(2t) is solved on 0 <= t <= 10 with the
values u(0) = 0 and u(10) = 1 at both ends. The solution is known exactly,
so the error of the second and the fourth order operator can be compared.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Diff, Identity

FRICTION = -1.0  # negative: the term -u' feeds energy into the oscillator
OMEGA = np.sqrt(5)
END = 10.0


def exact(t):
    """The solution: free oscillation plus the response to the force."""
    beta = np.sqrt(OMEGA**2 - FRICTION**2 / 4)
    decay = -FRICTION / 2

    def response(s):
        return 0.2 * np.cos(2 * s) - 0.4 * np.sin(2 * s)

    c = -response(0)
    d = (1 - response(END) - c * np.exp(decay * END) * np.cos(beta * END)) / (
        np.exp(decay * END) * np.sin(beta * END)
    )
    free = np.exp(decay * t) * (c * np.cos(beta * t) + d * np.sin(beta * t))
    return free + response(t)


def compute(n=300):
    """Returns the grid and the solutions of second and fourth order."""
    t = np.linspace(0, END, n)
    dt = t[1] - t[0]

    bc = BoundaryConditions(t.shape)
    bc[0] = 0
    bc[-1] = 1

    solutions = {}
    for acc in (2, 4):
        d_dt = Diff(0, dt, acc=acc)
        operator = d_dt**2 + FRICTION * d_dt + OMEGA**2 * Identity()
        solutions[acc] = PDE(operator, np.cos(2 * t), bc).solve()

    return t, solutions


def plot(result, path):
    import matplotlib.pyplot as plt

    t, solutions = result
    colors = {2: "#f47230", 4: "#257de0"}

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7, 5), dpi=110, sharex=True, height_ratios=(3, 2)
    )
    top.plot(t, exact(t), color="#191919", linewidth=1, label="exact")
    top.plot(
        t,
        solutions[4],
        color=colors[4],
        linewidth=2,
        linestyle=(0, (4, 3)),
        label="findiff, acc=4",
    )
    top.legend(frameon=False, fontsize=9, loc="lower left")
    top.set_ylabel("u(t)", color="#666666")
    for acc, u in solutions.items():
        bottom.semilogy(
            t[1:-1],
            np.abs(u - exact(t))[1:-1],
            color=colors[acc],
            linewidth=1.5,
            label=f"acc={acc}",
        )
    bottom.set_ylabel("error", color="#666666")
    bottom.set_xlabel("t", color="#666666")
    bottom.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    for ax in (top, bottom):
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
    plot(compute(), "oscillator.png")
