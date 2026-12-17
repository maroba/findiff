"""Slow fronts of the Allen-Cahn equation with the integrators of SciPy.

In one dimension, u_t = eps^2 u_xx + u - u^3 keeps fronts between u = 1
and u = -1 for very long times: two neighbouring fronts attract each other
with a force that falls exponentially with their distance, until they meet
and vanish. Adaptive integrators take large steps while nothing happens and
small ones when fronts meet. Stiff integrators (BDF, Radau, LSODA) do so;
explicit ones (RK45, DOP853, RK23) cannot: their steps are limited by
stability, not accuracy.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, Identity, TimeDependentPDE


def compute(n=201, eps=0.03, end=3e4, end_explicit=200.0, outputs=120):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    d1, d2 = Diff(0, h), Diff(0, h) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = (d1, 0), (d1, 0)
    walls = (0.13, 0.21, 0.45, 0.66, 0.88)
    u0 = -np.prod([np.tanh((x - w) / (np.sqrt(2) * eps)) for w in walls], axis=0)

    calls = []

    def allen_cahn(u, t):
        calls.append(t)  # count the evaluations of the right hand side
        return eps**2 * d2(u) + u - u**3

    def jacobian(u):
        return eps**2 * d2 + (1 - 3 * u**2) * Identity()

    t = np.concatenate([[0], np.logspace(-1, np.log10(end), outputs)])
    solution = None
    evaluations = {}
    for method in ("BDF", "Radau", "LSODA", "RK45", "DOP853", "RK23"):
        calls.clear()
        stiff = method in ("BDF", "Radau", "LSODA")
        times = t if stiff else np.array([0, end_explicit])
        result = TimeDependentPDE(allen_cahn, u0, bc, times, jacobian=jacobian).solve(
            method=method, store_every=1
        )
        if method == "BDF":
            solution = result
        evaluations[method] = np.sort(np.array(calls))
    return x, np.array(solution.t), np.array(solution.u), evaluations


def plot(result, path):
    import matplotlib.pyplot as plt

    x, t, u, evaluations = result
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=110)

    ax = axes[0]
    ax.pcolormesh(x, t[1:], u[1:], cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
    ax.set_yscale("log")
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("t", color="#666666")
    ax.set_title("fronts meet and vanish (BDF)", fontsize=10, color="#191919")

    ax = axes[1]
    colors = {
        "BDF": "#257de0",
        "Radau": "#0a3d91",
        "LSODA": "#8c8c8c",
        "RK45": "#f47230",
        "DOP853": "#191919",
        "RK23": "#f4a971",
    }
    for method, calls in evaluations.items():
        stiff = method in ("BDF", "Radau", "LSODA")
        later = calls > 0
        ax.loglog(
            calls[later],
            np.arange(1, len(calls) + 1)[later],
            color=colors[method],
            linewidth=2 if stiff else 1.5,
            linestyle="-" if stiff else "--",
            label=method,
        )
    ax.set_xlabel("t", color="#666666")
    ax.set_title("evaluations of the right hand side", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, ncol=2)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[1].grid(color="#e7e7e7", linewidth=0.8)
    axes[1].set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "stiff_integrators.png")
