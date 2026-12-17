"""The numbers behind the stencils.

The centered finite difference coefficients of the first to fourth
derivative for the accuracy orders 2 to 10, as findiff computes them. With
growing order, the coefficients of the first derivative approach
(-1)**(k+1) / k: the coefficients of a scheme of infinite order, which
differentiates exactly every wave that the grid can represent.
"""

import numpy as np

from findiff import coefficients

DERIVATIVES = (1, 2, 3, 4)
LIMITS = ("+1", "−1/2", "+1/3")
ACCURACIES = (2, 4, 6, 8, 10)


def centered(deriv, acc):
    stencil = coefficients(deriv=deriv, acc=acc)["center"]
    return np.array(stencil["offsets"]), np.array(stencil["coefficients"], float)


def compute(highest=64, neighbors=3):
    """Returns the stencils of all derivatives and orders, and the first
    coefficients of the first derivative for the orders 2, 4, ..., highest."""
    stencils = {
        (deriv, acc): centered(deriv, acc)
        for deriv in DERIVATIVES
        for acc in ACCURACIES
    }

    orders = np.arange(2, highest + 1, 2)
    first = np.zeros((len(orders), neighbors))
    for row, acc in enumerate(orders):
        offsets, values = centered(1, acc)
        for k in range(1, neighbors + 1):
            first[row, k - 1] = values[offsets == k][0] if k in offsets else 0
    return stencils, orders, first


def plot(result, path):
    import matplotlib.pyplot as plt

    stencils, orders, first = result
    shades = ["#c6dcf5", "#8fbcec", "#5a9ce4", "#257de0", "#0f3466"]
    colors = ["#257de0", "#f47230", "#00b894"]

    fig = plt.figure(figsize=(10, 5.2), dpi=110)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.15), wspace=0.32, hspace=0.42)
    for index, deriv in enumerate(DERIVATIVES):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        for shade, acc in zip(shades, ACCURACIES):
            offsets, values = stencils[deriv, acc]
            ax.plot(
                offsets,
                values,
                "o-",
                color=shade,
                markersize=3.5,
                linewidth=1.2,
                label=f"acc={acc}",
            )
        ax.set_title(f"derivative {deriv}", fontsize=10, color="#191919")
        ax.set_xticks(range(-6, 7, 2))
        _style(ax)
        if index == 1:
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        if index >= 2:
            ax.set_xlabel("offset", color="#666666")

    ax = fig.add_subplot(grid[:, 2])
    for k, color in zip(range(1, first.shape[1] + 1), colors):
        limit = (-1) ** (k + 1) / k
        ax.axhline(limit, color=color, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(
            orders,
            first[:, k - 1],
            "o-",
            color=color,
            markersize=3,
            linewidth=1.5,
            label=f"offset {k} → {LIMITS[k - 1]}",
        )
    ax.set_title("first derivative, growing order", fontsize=10, color="#191919")
    ax.set_xlabel("accuracy order", color="#666666")
    ax.set_ylabel("coefficient", color="#666666")
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.7))
    _style(ax)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.1)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    plot(compute(), "coefficients.png")
