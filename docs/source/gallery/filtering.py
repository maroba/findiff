"""Compact filters keep central schemes stable in a nonlinear problem.

The viscous Burgers equation u_t + u u_x = nu u_xx with a small viscosity
forms a steep front. With compact differences of sixth order on 128 points,
the front is too steep for the grid: short waves pile up, and the solution
blows up. A compact filter after each time step removes them.
"""

import warnings

import numpy as np

from findiff import BoundaryConditions, Diff, Filter, TimeDependentPDE

NU = 0.002


def solve(n, filt=None, times=(0.25, 0.5), courant=0.2):
    """Solves the Burgers equation on n points; returns the solution at the
    given times (NaN after it has blown up)."""
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    d_dx = Diff(0, h, periodic=True, acc=6, compact=3)

    def rhs(u):
        return -u * d_dx(u) + NU * d_dx(d_dx(u))

    steps = round(times[-1] / (courant * h))
    t = np.linspace(0, times[-1], steps + 1)
    every = round(times[0] / times[-1] * steps)
    pde = TimeDependentPDE(
        rhs, 0.5 + np.sin(2 * np.pi * x), BoundaryConditions((n,)), t
    )
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        solution = pde.solve("rk4", store_every=every, filter=filt)
    return x, [solution.u[np.argmin(np.abs(solution.t - s))] for s in times]


FILTERS = [(8, 0.45), (8, 0.49), (4, 0.45), (8, 0.0)]


def compute(n=128, n_reference=1024):
    omega = np.linspace(0, np.pi, 300)
    transfer = {
        (acc, alpha): Filter(0, acc=acc, alpha=alpha).transfer_function(omega)
        for acc, alpha in FILTERS
    }
    x, plain = solve(n)
    _, filtered = solve(n, Filter(0, acc=8, alpha=0.45, periodic=True))
    x_ref, reference = solve(n_reference)
    return omega, transfer, x, plain, filtered, x_ref, reference


def plot(result, path):
    import matplotlib.pyplot as plt

    omega, transfer, x, plain, filtered, x_ref, reference = result
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), dpi=110)

    ax = axes[0]
    colors = ["#0a3d91", "#257de0", "#f47230", "#8c8c8c"]
    for ((acc, alpha), values), color in zip(transfer.items(), colors):
        ax.plot(omega, values, color=color, linewidth=2, label=f"acc={acc}, α={alpha}")
    ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_xlabel("ω = kh", color="#666666")
    ax.set_title("transfer functions T(ω)", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    panels = [
        (axes[1], plain[0], reference[0], "#f47230", "no filter, t = 0.25"),
        (axes[2], filtered[1], reference[1], "#257de0", "filtered, t = 0.5"),
    ]
    for ax, u, ref, color, title in panels:
        ax.plot(x_ref, ref, color="#191919", linewidth=1, label="1024 points")
        ax.plot(
            x,
            u,
            color=color,
            linewidth=1.6,
            marker=".",
            markersize=3,
            label="128 points",
        )
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("x", color="#666666")
        ax.set_ylim(-0.9, 2.1)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    for ax in axes:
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
    plot(compute(), "filtering.png")
