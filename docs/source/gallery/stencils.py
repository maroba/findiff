"""The stencils of the Laplacian in the interior, at an edge and in a corner.

In the interior of the grid the Laplacian uses the neighbors on both sides.
At an edge and in a corner there are no neighbors on one side, so findiff
switches to one-sided stencils of the same accuracy order.
"""

from findiff import Laplacian

# position of the grid point: L = lowest index, C = interior, H = highest index
POSITIONS = {
    "interior": ("C", "C"),
    "edge": ("L", "C"),
    "corner": ("L", "L"),
}


def compute(acc=2):
    """Returns the stencils as dicts that map the offsets from the grid point
    to the coefficients, for a grid with spacing one."""
    stencil_set = Laplacian(h=[1, 1], acc=acc).stencil((12, 12))
    return {name: stencil_set.data[key] for name, key in POSITIONS.items()}


def plot(result, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(result), figsize=(9, 3.6), dpi=110)
    for ax, (name, stencil) in zip(axes, result.items()):
        # the grid, cut off at the edge or the corner
        low = [-2.6 if name == "interior" else 0, -2.6 if name != "corner" else 0]
        for k in range(-2, 4):
            if k >= low[0]:
                ax.plot([k, k], [low[1], 3.6], color="#e7e7e7", linewidth=1, zorder=1)
            if k >= low[1]:
                ax.plot([low[0], 3.6], [k, k], color="#e7e7e7", linewidth=1, zorder=1)
        # the grid point at which the derivative is taken
        ax.plot(
            0, 0, "o", markersize=34, color="none", markeredgecolor="#191919", zorder=2
        )
        for (i, j), coefficient in stencil.items():
            ax.plot(
                i,
                j,
                "o",
                markersize=27,
                color="#f47230" if coefficient > 0 else "#257de0",
                markeredgecolor="white",
                markeredgewidth=2,
                zorder=2,
            )
            ax.text(
                i,
                j,
                f"{coefficient:g}",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
                zorder=3,
            )
        ax.set_xlim(-2.7, 3.7)
        ax.set_ylim(-2.7, 3.7)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(name, fontsize=11, color="#191919")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "stencils.png")
