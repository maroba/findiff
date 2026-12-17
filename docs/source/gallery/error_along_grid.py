"""Where the error of a derivative sits on the grid.

The first derivative of exp(x) is computed with the accuracy orders 2 to 8.
Inside the grid the stencils are centered. The points near the boundary have
no neighbors on one side and get one-sided stencils of the same order, but
with larger error constants. With boundary="centered" these points use
narrower centered stencils instead, whose order is lower.
"""

import numpy as np

from findiff import Diff

ACCURACIES = (2, 4, 6, 8)


def compute(n=41):
    """Returns the grid and the relative errors for both boundary treatments."""
    x = np.linspace(0, 2, n)
    dx = x[1] - x[0]
    f = np.exp(x)  # its derivative is exp(x) as well

    errors = {}
    for boundary in ("one-sided", "centered"):
        errors[boundary] = {
            acc: np.abs(Diff(0, dx, acc=acc, boundary=boundary)(f) - f) / f
            for acc in ACCURACIES
        }
    return x, errors


def plot(result, path):
    import matplotlib.pyplot as plt

    x, errors = result
    colors = dict(zip(ACCURACIES, ["#257de0", "#00b894", "#f2a600", "#f47230"]))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=110, sharey=True)
    for ax, (boundary, by_acc) in zip(axes, errors.items()):
        for acc, error in by_acc.items():
            ax.semilogy(
                x,
                error,
                "o-",
                color=colors[acc],
                linewidth=1,
                markersize=3,
                label=f"acc={acc}",
            )
        ax.set_title(f'boundary="{boundary}"', fontsize=10, color="#191919")
        ax.set_xlabel("x", color="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("relative error", color="#666666")
    axes[0].set_ylim(1e-15, 1e-2)
    axes[1].legend(frameon=False, fontsize=8, loc="center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "error_along_grid.png")
