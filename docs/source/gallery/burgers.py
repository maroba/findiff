"""A shock wave: the inviscid Burgers equation with WENO.

The Burgers equation u_t + (u^2 / 2)_x = 0 is the simplest nonlinear
conservation law. Each value of u moves with the speed u, so the crests of a
wave overtake its troughs, and a jump (a shock) forms. Starting from
u = sin(2 pi x) on a periodic domain, the shock forms at t = 1 / (2 pi) at
x = 1/2 and stays there. WENO with a split flux captures it without
oscillations; centered differences do not.
"""

import numpy as np

from findiff import WENO, BoundaryConditions, Diff, TimeDependentPDE

SHOCK_TIME = 1 / (2 * np.pi)


def exact(x, t):
    """The entropy solution from the characteristics x = xi + t sin(2 pi xi).

    For 0 < x < 1/2 the solution comes from the characteristics that start
    in [0, 1/2] left of the shock, and it is odd about x = 1/2."""
    x = np.mod(x, 1.0)
    left = np.minimum(x, 1 - x)  # by symmetry, solve for 0 <= x <= 1/2
    # the part of [0, 1/2] where x(xi) increases
    turn = 0.5
    if t > SHOCK_TIME:
        turn = np.arccos(-1 / (2 * np.pi * t)) / (2 * np.pi)
    xi = np.linspace(0, turn, 4001)
    position = xi + t * np.sin(2 * np.pi * xi)
    start = np.interp(left, position, xi)
    u = np.sin(2 * np.pi * start)
    return np.where(x <= 0.5, u, -u)


def flux(u):
    return u**2 / 2


def speed(u):
    return u


def compute(n=200, courant=0.4, times=(0.0, 0.1, 0.25, 0.5)):
    """Solves the Burgers equation with WENO and, until shortly after the
    shock forms, with centered differences of fourth order. Returns the
    solutions at the given times."""
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    u0 = np.sin(2 * np.pi * x)
    bc = BoundaryConditions(x.shape)  # periodic
    dt = courant * h  # the speed |u| is at most 1

    weno = WENO(0, h, periodic=True, flux=flux, speed=speed)
    centered = Diff(0, h, acc=4, periodic=True)

    results = {}
    for name, rhs, end in (
        ("WENO5", -weno, times[-1]),
        # centered differences of the flux; they fail soon after the shock
        ("centered, acc=4", lambda u: -centered(flux(u)), 0.2),
    ):
        stored = [time for time in times if time <= end] + [end]
        stored = sorted(set(stored))
        t = np.linspace(0, end, round(end / dt) + 1)
        solution = TimeDependentPDE(rhs, u0, bc, t).solve(method="rk4", store_every=1)
        every = [int(np.argmin(np.abs(t - time))) for time in stored]
        results[name] = (t[every], solution.u[every])
    return x, results


def plot(result, path):
    import matplotlib.pyplot as plt

    x, results = result
    fine = np.linspace(0, 1, 2001)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), dpi=110, sharey=True)
    colors = ["#c2c2c2", "#8bb8ee", "#257de0", "#0a3d91"]
    for ax, (name, (times, solutions)) in zip(axes, results.items()):
        for time, u, color in zip(times, solutions, colors):
            ax.plot(fine, exact(fine, time), color="#191919", linewidth=0.8)
            ax.plot(x, u, color=color, linewidth=2, label=f"t = {time:.2g}")
        ax.set_title(name, fontsize=10, color="#191919")
        ax.set_xlabel("x", color="#666666")
        ax.set_ylim(-1.35, 1.35)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "burgers.png")
