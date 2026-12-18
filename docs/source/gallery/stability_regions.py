"""Stability regions: when explicit time stepping blows up.

findiff solves time-dependent problems with the method of lines: in space,
the operator is a matrix; in time, a method for ordinary differential
equations advances the grid values. A mode with eigenvalue lambda of the
matrix stays bounded if dt * lambda lies in the stability region of the
method. Diffusion has large negative eigenvalues, advection imaginary ones.
"""

import numpy as np

from findiff import BoundaryConditions, Diff
from findiff.analysis import stability_function, stable_time_step

STABILITY = {
    "forward Euler": stability_function("forward-euler"),
    "RK4": stability_function("rk4"),
}


def compute(n=21, diffusion=1.0, speed=1.0):
    """Returns dt * eigenvalues of a diffusion and an advection operator for
    two time steps each, and the time steps relative to their limits."""
    # diffusion u_t = D u_xx on [0, 1] with u = 0 at both ends
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    operator = diffusion * Diff(0, h) ** 2
    matrix = operator.matrix(x.shape).toarray()[1:-1, 1:-1]
    eigenvalues = np.linalg.eigvals(matrix)
    # the largest stable step of Euler, close to h**2 / (2 D)
    bcs = BoundaryConditions(x.shape)
    bcs[0] = bcs[-1] = 0
    euler_limit = stable_time_step(operator, x.shape, "forward-euler", bcs)
    diffusion_steps = {
        factor: factor * euler_limit * eigenvalues for factor in (0.9, 1.25)
    }

    # advection u_t = -c u_x on a periodic grid
    x = np.linspace(0, 1, n - 1, endpoint=False)
    h = x[1] - x[0]
    matrix = (-speed * Diff(0, h, periodic=True)).matrix(x.shape).toarray()
    eigenvalues = np.linalg.eigvals(matrix)
    # the Courant number c dt / h
    advection_steps = {
        courant: courant * h / speed * eigenvalues for courant in (1.0, 3.0)
    }
    return diffusion_steps, advection_steps


def plot(result, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    diffusion_steps, advection_steps = result
    re, im = np.meshgrid(np.linspace(-3.5, 1, 500), np.linspace(-3.5, 3.5, 600))
    z = re + 1j * im
    regions = {"forward Euler": "#257de0", "RK4": "#00b894"}

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), dpi=110, sharey=True)
    panels = [
        (axes[0], diffusion_steps, "diffusion", "dt = {:g} × Euler limit"),
        (axes[1], advection_steps, "advection", "c dt / h = {:g}"),
    ]
    for ax, steps, title, label in panels:
        for (name, color), alpha in zip(regions.items(), (0.22, 0.13)):
            stable = np.abs(STABILITY[name](z)) <= 1
            ax.contourf(re, im, stable, levels=[0.5, 1.5], colors=[color], alpha=alpha)
            ax.contour(re, im, stable, levels=[0.5], colors=[color], linewidths=1.2)
        (small, values_small), (large, values_large) = steps.items()
        ax.plot(
            values_large.real,
            values_large.imag,
            "o",
            markerfacecolor="white",
            markeredgecolor="#f47230",
            markeredgewidth=1.3,
            markersize=7,
            label=label.format(large),
        )
        ax.plot(
            values_small.real,
            values_small.imag,
            "o",
            color="#191919",
            markersize=3,
            label=label.format(small),
        )
        ax.axhline(0, color="#c2c2c2", linewidth=0.8)
        ax.axvline(0, color="#c2c2c2", linewidth=0.8)
        ax.set_xlim(-3.5, 1)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("Re dt·λ", color="#666666")
        handles, labels = ax.get_legend_handles_labels()
        handles += [
            Patch(facecolor=color, alpha=0.4, edgecolor=color)
            for color in regions.values()
        ]
        labels += [f"stable: {name}" for name in regions]
        ax.legend(handles, labels, frameon=False, fontsize=8, loc="upper left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("Im dt·λ", color="#666666")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "stability_regions.png")
