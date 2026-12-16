"""Accuracy orders: how fast the error falls when the grid gets finer.

The second derivative of exp(sin(x)) is computed on finer and finer grids
with the accuracy orders 2, 4, 6 and 8. Halving the grid spacing divides the
error by 2 ** order, until rounding errors take over.
"""

import numpy as np

from findiff import Diff

ORDERS = (2, 4, 6, 8)


def compute(sizes=(17, 33, 65, 129, 257, 513, 1025)):
    """Returns the grid spacings and, for each accuracy order, the largest
    error of the second derivative on the whole grid, boundary included."""
    spacings = []
    errors = {acc: [] for acc in ORDERS}
    for n in sizes:
        x = np.linspace(0, 2 * np.pi, n)
        dx = x[1] - x[0]
        f = np.exp(np.sin(x))
        exact = (np.cos(x) ** 2 - np.sin(x)) * f

        d2_dx2 = Diff(0, dx) ** 2
        spacings.append(dx)
        for acc in ORDERS:
            errors[acc].append(np.abs(d2_dx2(f, acc=acc) - exact).max())
    return np.array(spacings), {acc: np.array(e) for acc, e in errors.items()}


def plot(result, path):
    import matplotlib.pyplot as plt

    spacings, errors = result
    colors = {2: "#257de0", 4: "#f47230", 6: "#00b894", 8: "#f2a600"}

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    for acc in ORDERS:
        ax.loglog(
            spacings,
            errors[acc],
            "-o",
            color=colors[acc],
            linewidth=2,
            markersize=5,
            label=f"acc={acc}",
        )
    ax.set_xlabel("grid spacing", color="#666666")
    ax.set_ylabel("largest error of the second derivative", color="#666666")
    ax.legend(frameon=False, fontsize=10, labelcolor="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9, which="both")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "convergence.png")
