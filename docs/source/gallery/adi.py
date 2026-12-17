"""Diffusion in two and three dimensions with the ADI method.

Crank-Nicolson solves one linear system with all grid points in each step.
The alternating direction implicit (ADI) method solves only systems along
single grid lines, one axis after the other. Both are of second order in
time, but the cost of ADI grows only linearly with the number of points.
"""

import time

import numpy as np

from findiff import BoundaryConditions, Laplacian, TimeDependentPDE


def heat_problem(n, ndim):
    """u_t = lap(u) on the unit square or cube with u = 0 on the boundary
    and a product of sines as initial value."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X = np.meshgrid(*([x] * ndim), indexing="ij")
    bc = BoundaryConditions(X[0].shape)
    for axis in range(ndim):
        for side in (0, -1):
            index = [slice(None)] * ndim
            index[axis] = side
            bc[tuple(index)] = 0
    modes = np.arange(1, ndim + 1)
    u0 = np.prod([np.sin(k * np.pi * Xk) for k, Xk in zip(modes, X)], axis=0)
    # the exact solution of the semi-discrete problem decays with the
    # eigenvalue of the discrete Laplacian
    rate = -4 / h**2 * np.sum(np.sin(modes * np.pi * h / 2) ** 2)
    return Laplacian(h=[h] * ndim), u0, bc, rate


def compute(
    n_error=65,
    steps=(5, 10, 20, 40, 80),
    sizes_2d=(33, 65, 129, 257, 513),
    sizes_3d=(9, 17, 25, 33, 49, 65),
    largest_3d_crank_nicolson=33,
):
    methods = ("adi", "crank-nicolson")
    end = 0.05

    # error of the time stepping in 2D
    operator, u0, bc, rate = heat_problem(n_error, 2)
    exact = u0 * np.exp(rate * end)
    errors = {method: [] for method in methods}
    for nt in steps:
        t = np.linspace(0, end, nt + 1)
        for method in methods:
            u = TimeDependentPDE(operator, u0, bc, t).solve(method=method)
            errors[method].append(np.max(np.abs(u - exact)))

    # run time for 20 steps
    times = {}
    for ndim, sizes in ((2, sizes_2d), (3, sizes_3d)):
        for method in methods:
            points, seconds = [], []
            for n in sizes:
                if ndim == 3 and method == "crank-nicolson":
                    if n > largest_3d_crank_nicolson:
                        continue
                operator, u0, bc, rate = heat_problem(n, ndim)
                t = np.linspace(0, end, 21)
                start = time.perf_counter()
                TimeDependentPDE(operator, u0, bc, t).solve(method=method)
                seconds.append(time.perf_counter() - start)
                points.append(n**ndim)
            times[ndim, method] = (np.array(points), np.array(seconds))

    dt = end / np.array(steps)
    return dt, {m: np.array(e) for m, e in errors.items()}, times


def plot(result, path):
    import matplotlib.pyplot as plt

    dt, errors, times = result
    colors = {"adi": "#257de0", "crank-nicolson": "#f47230"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110)

    ax = axes[0]
    for method, error in errors.items():
        ax.loglog(dt, error, "o-", color=colors[method], linewidth=2, label=method)
    ax.loglog(
        dt,
        errors["adi"][-1] * (dt / dt[-1]) ** 2,
        color="#8c8c8c",
        linewidth=1,
        linestyle="--",
        label=r"$\Delta t^2$",
    )
    ax.set_xlabel(r"time step $\Delta t$", color="#666666")
    ax.set_title("error in time (2D, 65 × 65 points)", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    for (ndim, method), (points, seconds) in times.items():
        ax.loglog(
            points,
            seconds,
            "o-" if ndim == 2 else "s--",
            color=colors[method],
            linewidth=2 if ndim == 2 else 1.5,
            label=f"{method}, {ndim}D",
        )
    ax.set_xlabel("grid points", color="#666666")
    ax.set_ylabel("seconds for 20 steps", color="#666666")
    ax.set_title("run time", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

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
    plot(compute(), "adi.png")
