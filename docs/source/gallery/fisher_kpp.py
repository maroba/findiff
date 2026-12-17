"""A travelling front of the Fisher-KPP equation, with implicit time steps.

u_t = u_xx + u (1 - u) describes a population that grows and spreads. From
a step, a front forms that moves to the right. Its speed approaches 2, but
slowly: the front lags behind 2 t by (3/2) log t (Bramson).
"""

import numpy as np

from findiff import BoundaryConditions, Diff, Identity, TimeDependentPDE


def compute(length=120, n=601, end=40, steps=400):
    x = np.linspace(0, length, n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    u0 = np.where(x < 5, 1.0, 0.0)
    t = np.linspace(0, end, steps + 1)

    pde = TimeDependentPDE(
        lambda u: d2(u) + u * (1 - u),
        u0,
        bc,
        t,
        jacobian=lambda u: d2 + (1 - 2 * u) * Identity(),
    )
    solution = pde.solve(method="crank-nicolson", store_every=10)

    # the front is where u = 1/2
    fronts = np.array([np.interp(0.5, u[::-1], x[::-1]) for u in solution.u])
    return x, solution.t, solution.u, fronts


def plot(result, path):
    import matplotlib.pyplot as plt

    x, t, u, fronts = result
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=110)

    ax = axes[0]
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 5))
    for color, k in zip(shades, np.linspace(0, len(t) - 1, 5).astype(int)):
        ax.plot(x, u[k], color=color, linewidth=1.8, label=f"t = {t[k]:.0f}")
    ax.set_xlabel("x", color="#666666")
    ax.set_title("the front moves to the right", fontsize=10, color="#191919")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    ax = axes[1]
    late = t > 1
    ax.plot(t, fronts, color="#257de0", linewidth=2, label="findiff")
    ax.plot(
        t[late],
        fronts[-1] + 2 * (t[late] - t[-1]) - 1.5 * np.log(t[late] / t[-1]),
        color="#191919",
        linewidth=1,
        linestyle="--",
        label=r"$2t - \frac{3}{2}\log t$ + const",
    )
    ax.set_xlabel("t", color="#666666")
    ax.set_title("position of the front", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    speed = np.diff(fronts) / np.diff(t)
    middle = 0.5 * (t[1:] + t[:-1])
    ax.plot(middle[2:], speed[2:], color="#257de0", linewidth=2, label="findiff")
    ax.plot(
        middle[2:],
        2 - 1.5 / middle[2:],
        color="#191919",
        linewidth=1,
        linestyle="--",
        label=r"$2 - \frac{3}{2t}$",
    )
    ax.axhline(2, color="#f47230", linewidth=1.2, label="2")
    ax.set_ylim(1.4, 2.2)
    ax.set_xlabel("t", color="#666666")
    ax.set_title("speed of the front", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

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
    plot(compute(), "fisher_kpp.png")
