"""Phase separation by the Allen-Cahn equation, with IMEX time steps.

u_t = eps^2 lap(u) + u - u^3 separates a noisy mixture into regions with
u = 1 and u = -1. The diffusion is stiff and linear, the reaction
nonlinear but harmless: an IMEX method treats the first implicitly and the
second explicitly, with time steps far beyond the limit of explicit methods.
"""

import numpy as np

from findiff import Diff, TimeDependentPDE


def compute(n=200, eps=0.012, end=40.0, dt=0.25, snapshots=(4.0, 10.0, 40.0)):
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    dx, dy = Diff(0, h, periodic=True), Diff(1, h, periodic=True)
    diffusion = eps**2 * (dx**2 + dy**2)
    rng = np.random.default_rng(1)
    u0 = 0.1 * rng.standard_normal((n, n))

    def reaction(u):
        return u - u**3

    def energy(u):
        gradient = dx(u) ** 2 + dy(u) ** 2
        return np.mean(eps**2 / 2 * gradient + (1 - u**2) ** 2 / 4)

    # IMEX: diffusion implicit, reaction explicit
    steps = int(round(end / dt))
    every = int(round(1 / dt))
    t = np.linspace(0, end, steps + 1)
    imex = TimeDependentPDE(diffusion, u0, None, t, explicit=reaction).solve(
        method="imex-rk2", store_every=every
    )

    # RK4 for comparison, with a time step close to its stability limit:
    # the largest eigenvalue of the diffusion is 8 eps^2 / h^2, and RK4 is
    # stable up to 2.79 / 8 eps^2 / h^2
    limit = 0.3 * h**2 / eps**2
    ratio = int(np.ceil(dt / limit))
    t_rk4 = np.linspace(0, end, steps * ratio + 1)
    rk4 = TimeDependentPDE(lambda u: diffusion(u) + reaction(u), u0, None, t_rk4).solve(
        method="rk4", store_every=every * ratio
    )

    frames = [imex.u[int(np.argmin(np.abs(np.array(imex.t) - s)))] for s in snapshots]
    return {
        "snapshots": list(snapshots),
        "frames": frames,
        "t": np.array(imex.t),
        "energy_imex": np.array([energy(u) for u in imex.u]),
        "energy_rk4": np.array([energy(u) for u in rk4.u]),
        "steps_imex": steps,
        "steps_rk4": len(t_rk4) - 1,
    }


def plot(result, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 4, figsize=(12, 3.1), dpi=110, gridspec_kw={"width_ratios": [1, 1, 1, 1.5]}
    )
    for ax, time, u in zip(axes, result["snapshots"], result["frames"]):
        ax.imshow(u.T, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {time:g}", fontsize=10, color="#191919")
        for side in ax.spines.values():
            side.set_color("#c2c2c2")

    ax = axes[3]
    ax.semilogy(
        result["t"],
        result["energy_rk4"],
        color="#191919",
        linewidth=1,
        linestyle="--",
        label=f"rk4, {result['steps_rk4']} steps",
    )
    ax.semilogy(
        result["t"],
        result["energy_imex"],
        color="#257de0",
        linewidth=2,
        alpha=0.8,
        label=f"imex-rk2, {result['steps_imex']} steps",
    )
    ax.set_xlabel("t", color="#666666")
    ax.set_title("free energy", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)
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
    plot(compute(), "allen_cahn.png")
