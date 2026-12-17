"""Fractional derivatives: relaxation with memory and diffusion with long
jumps.

The Caputo derivative of order alpha turns the relaxation equation
y' = -y into D^alpha y = -y, whose solution decays like a power of t instead
of exponentially. The Riesz derivative of order alpha, the fractional
Laplacian, turns the diffusion equation into one whose solutions have heavy
tails. Both are solved with FractionalDiff, the Grünwald-Letnikov formula
and its higher order versions.
"""

import numpy as np
from scipy.special import erfcx

from findiff import (
    PDE,
    BoundaryConditions,
    FractionalDiff,
    Identity,
    TimeDependentPDE,
)


def relax(alpha, t, acc=2, exponents=None):
    """Solves D^alpha y = -y with y(0) = 1, for the Caputo derivative."""
    d = FractionalDiff(
        0, alpha, h=t[1] - t[0], kind="caputo", acc=acc, exponents=exponents
    )
    bc = BoundaryConditions(t.shape)
    bc[0] = 1
    return PDE(d + Identity(), np.zeros_like(t), bc).solve()


def powers(alpha, acc):
    """The powers k + j alpha below acc: how the solution starts."""
    count = int(acc / alpha) + 1
    candidates = {k + j * alpha for k in range(acc) for j in range(count)}
    return sorted(q for q in candidates if q < acc)


def convergence(sizes=(26, 51, 101, 201, 401), accs=(1, 2, 3)):
    """The error of the solution for alpha = 1/2, E_(1/2)(-sqrt(t)) =
    erfcx(sqrt(t)), on [0, 5], with the integer powers and with the powers
    k + j/2 in the starting weights."""
    errors = {}
    for acc in accs:
        for fractional in (False, True):
            exponents = powers(0.5, acc) if fractional else None
            errors[acc, fractional] = []
            for n in sizes:
                t = np.linspace(0, 5, n)
                y = relax(0.5, t, acc, exponents)
                errors[acc, fractional].append(np.abs(y - erfcx(np.sqrt(t))).max())
    return np.array(sizes), {k: np.array(v) for k, v in errors.items()}


def relaxation(alphas=(1, 0.75, 0.5, 0.25), n=801):
    """The solutions of D^alpha y = -y on [0, 20]."""
    t = np.linspace(0, 20, n)
    return t, {
        alpha: relax(alpha, t, acc=2, exponents=powers(alpha, 2)) for alpha in alphas
    }


def diffusion(alphas=(2, 1.6, 1.2), n=401, time=0.02):
    """Solves u_t = D^alpha u on [-2, 2], with the Riesz derivative, from a
    narrow peak."""
    x = np.linspace(-2, 2, n)
    u0 = np.exp(-((x / 0.05) ** 2))
    t = np.linspace(0, time, 41)
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    profiles = {}
    for alpha in alphas:
        d = FractionalDiff(0, alpha, h=x[1] - x[0], side="both", shifted=True, acc=2)
        profiles[alpha] = TimeDependentPDE(d, u0, bc, t).solve()
    return x, profiles


def compute():
    return convergence(), relaxation(), diffusion()


def plot(result, path):
    import matplotlib.pyplot as plt

    (sizes, errors), (t, solutions), (x, profiles) = result

    def style(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=110)

    ax = axes[0]
    shades = {1: "#9cc5f2", 2: "#257de0", 3: "#0a3d91"}
    for (acc, fractional), error in errors.items():
        if fractional:
            style_, color, label = "o-", shades[acc], f"acc={acc}, powers k + j/2"
        else:
            style_, color = "s--", "#c2c2c2"
            label = "acc=1, 2, 3, integer powers" if acc == 1 else None
        ax.loglog(sizes - 1, error, style_, color=color, markersize=4, label=label)
    ax.set_xticks(sizes - 1, [str(n - 1) for n in sizes])
    ax.minorticks_off()
    ax.set_title("error of the solution for α = 1/2", fontsize=10.5, color="#191919")
    ax.set_xlabel("time steps", color="#666666")
    ax.set_ylabel("error", color="#666666")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    ax = axes[1]
    colors = {1: "#191919", 0.75: "#0a3d91", 0.5: "#257de0", 0.25: "#5ea3ea"}
    for alpha, y in solutions.items():
        ax.semilogy(t, y, color=colors[alpha], linewidth=1.5, label=f"α = {alpha}")
    ax.semilogy(
        t[::40],
        erfcx(np.sqrt(t[::40])),
        "o",
        color="#f47230",
        markersize=4,
        label="exact, α = 1/2",
    )
    ax.set_ylim(1e-4, 1.2)
    ax.set_title("relaxation: D^α y = -y, y(0) = 1", fontsize=10.5, color="#191919")
    ax.set_xlabel("t", color="#666666")
    ax.set_ylabel("y", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    ax = axes[2]
    colors = {2: "#191919", 1.6: "#257de0", 1.2: "#f47230"}
    for alpha, u in profiles.items():
        label = "α = 2, diffusion" if alpha == 2 else f"α = {alpha}"
        ax.semilogy(
            x, np.maximum(u, 1e-12), color=colors[alpha], linewidth=1.5, label=label
        )
    ax.set_ylim(1e-6, 1)
    ax.set_title(
        "diffusion: u_t = D^α u (Riesz), at t = 0.02", fontsize=10.5, color="#191919"
    )
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("u", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "fractional.png")
