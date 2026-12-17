"""Advection of a square pulse and a smooth bump with different schemes.

The equation u_t + u_x = 0 moves its initial values to the right without
changing them. After one trip around the periodic domain, the exact solution
is the initial shape again. Centered differences oscillate at the jumps,
first order upwind smears them out, and WENO keeps them sharp without
oscillations.
"""

import numpy as np

from findiff import WENO, BoundaryConditions, Diff, TimeDependentPDE


def initial(x):
    """A square pulse and a smooth bump."""
    square = np.where(np.abs(x - 0.3) < 0.12, 1.0, 0.0)
    bump = np.exp(-(((x - 0.72) / 0.06) ** 2))
    return square + bump


SCHEMES = {
    "centered, acc=4": lambda h: Diff(0, h, acc=4, periodic=True),
    "upwind, acc=1": lambda h: Diff(0, h, acc=1, periodic=True, upwind=1),
    "upwind, acc=3": lambda h: Diff(0, h, acc=3, periodic=True, upwind=1),
    "WENO5": lambda h: WENO(0, h, periodic=True),
}


def compute(n=200, courant=0.4):
    """Advects the initial values once around with each scheme and RK4."""
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    u0 = initial(x)
    bc = BoundaryConditions(x.shape)  # periodic: no boundary conditions
    t = np.linspace(0, 1, round(1 / (courant * h)) + 1)
    results = {}
    for name, scheme in SCHEMES.items():
        pde = TimeDependentPDE(-scheme(h), u0, bc, t)
        results[name] = pde.solve(method="rk4")
    return x, u0, results


def plot(result, path):
    import matplotlib.pyplot as plt

    x, u0, results = result
    colors = ["#f47230", "#8c8c8c", "#257de0", "#0a3d91"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), dpi=110, sharey=True)
    for ax, (name, u), color in zip(axes, results.items(), colors):
        ax.plot(x, u0, color="#191919", linewidth=1, label="exact")
        ax.plot(x, u, color=color, linewidth=2, label=name)
        error = np.abs(u - u0).mean()
        ax.set_title(name, fontsize=10, color="#191919")
        ax.text(
            0.97,
            0.95,
            f"mean error {error:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#666666",
        )
        ax.set_ylim(-0.25, 1.35)
        ax.set_xlabel("x", color="#666666")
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
    plot(compute(), "advection_schemes.png")
