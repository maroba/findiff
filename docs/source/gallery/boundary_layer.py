"""A boundary layer on a non-uniform grid.

The function 1 - exp(-x / 0.01) changes only in a thin layer at x = 0. With
the same number of points, a grid that is dense in the layer gives a far
better derivative than a uniform grid.
"""

import numpy as np

from findiff import Diff

THICKNESS = 0.01


def profile(x):
    return 1 - np.exp(-x / THICKNESS)


def slope(x):
    return np.exp(-x / THICKNESS) / THICKNESS


def compute(n=41):
    """Returns the uniform and the clustered grid with their derivatives."""
    uniform = np.linspace(0, 1, n)
    # points that crowd towards x = 0
    clustered = np.sinh(6 * uniform) / np.sinh(6)

    d_dx_uniform = Diff(0, uniform[1] - uniform[0], acc=4)
    d_dx_clustered = Diff(0, clustered, acc=4)  # coordinates instead of a spacing

    return {
        "uniform": (uniform, d_dx_uniform(profile(uniform))),
        "clustered": (clustered, d_dx_clustered(profile(clustered))),
    }


def plot(result, path):
    import matplotlib.pyplot as plt

    fine = np.linspace(0, 0.1, 400)
    colors = {"uniform": "#f47230", "clustered": "#257de0"}
    labels = {"uniform": "uniform grid", "clustered": "clustered grid"}

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    ax.plot(fine, slope(fine), color="#191919", linewidth=1.5, label="exact")
    for name, (x, derivative) in result.items():
        ax.plot(
            x,
            derivative,
            "o",
            color=colors[name],
            markersize=6,
            markeredgecolor="white",
            label=labels[name] + f", {len(x)} points",
        )
    ax.set_xlim(-0.003, 0.1)
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("derivative of 1 - exp(-x / 0.01)", color="#666666")
    ax.legend(frameon=False, fontsize=10, labelcolor="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "boundary_layer.png")
