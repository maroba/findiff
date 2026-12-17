"""Flux limiters of TVD schemes, compared with ENO and WENO.

A square pulse and a smooth bump are advected once around a periodic domain
with u_t + u_x = 0. TVD schemes keep the solution between 0 and 1; their
limiters decide how sharp the jumps stay and what happens to the bump.
"""

import numpy as np

from findiff import ENO, TVD, WENO, TimeDependentPDE

LIMITERS = ["minmod", "van Leer", "MC", "superbee"]


def initial(x):
    """A square pulse and a smooth bump."""
    square = np.where(np.abs(x - 0.3) < 0.12, 1.0, 0.0)
    bump = np.exp(-(((x - 0.72) / 0.06) ** 2))
    return square + bump


def schemes(h):
    result = {name: TVD(0, h, periodic=True, limiter=name) for name in LIMITERS}
    result["ENO3"] = ENO(0, h, periodic=True)
    result["WENO5"] = WENO(0, h, periodic=True)
    return result


def compute(n=200, courant=0.4):
    """Advects the initial values once around with each scheme and SSP-RK3."""
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    u0 = initial(x)
    t = np.linspace(0, 1, round(1 / (courant * h)) + 1)
    results = {}
    for name, scheme in schemes(h).items():
        results[name] = TimeDependentPDE(-scheme, u0, None, t).solve(method="ssprk3")
    return x, u0, results


def plot(result, path):
    import matplotlib.pyplot as plt

    x, u0, results = result
    colors = {
        "minmod": "#8c8c8c",
        "van Leer": "#257de0",
        "MC": "#0a3d91",
        "superbee": "#f47230",
    }
    r = np.linspace(0, 3, 601)
    formulas = {
        "minmod": np.minimum(r, 1),
        "van Leer": 2 * r / (1 + r),
        "MC": np.minimum(np.minimum(2 * r, (1 + r) / 2), 2),
        "superbee": np.maximum(np.minimum(2 * r, 1), np.minimum(r, 2)),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=110)

    ax = axes[0]
    ax.fill_between(r, 0, np.minimum(2 * r, 2), color="#e1ebf9", label="TVD")
    ax.fill_between(
        r,
        np.minimum(r, 1),
        formulas["superbee"],
        color="#bcd3f3",
        label="TVD, second order",
    )
    for name, color in colors.items():
        ax.plot(r, formulas[name], color=color, linewidth=2, label=name)
    ax.set_xlabel("r", color="#666666")
    ax.set_ylabel(r"$\phi(r)$", color="#666666")
    ax.set_title("limiters in Sweby's diagram", fontsize=10, color="#191919")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2.2)
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    for ax, (lo, hi), title in zip(
        axes[1:], [(0.12, 0.48), (0.55, 0.9)], ["square pulse", "smooth bump"]
    ):
        inside = (x >= lo) & (x <= hi)
        ax.plot(x[inside], u0[inside], color="#191919", linewidth=1, label="exact")
        for name, color in colors.items():
            ax.plot(
                x[inside], results[name][inside], color=color, linewidth=1.6, label=name
            )
        ax.set_title(title + " after one period", fontsize=10, color="#191919")
        ax.set_xlabel("x", color="#666666")
        ax.set_ylim(-0.05, 1.1)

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
    plot(compute(), "flux_limiters.png")
