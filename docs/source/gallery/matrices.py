"""Differential operators as matrices.

On a grid, a linear differential operator is a sparse matrix that acts on
the grid values. The pattern of its entries shows the stencils, the
one-sided rows at the boundary and, for a periodic grid, the wrap-around.
"""

import numpy as np

from findiff import Diff, Laplacian

N = 9  # grid points per axis


def compute():
    """Returns the matrices of four operators as dense arrays."""
    operators = {
        "second derivative": (Diff(0, 1) ** 2, (3 * N,)),
        "second derivative, periodic": (Diff(0, 1, periodic=True) ** 2, (3 * N,)),
        "second derivative, acc=4": (Diff(0, 1, acc=4) ** 2, (3 * N,)),
        "Laplacian in 2D": (Laplacian(h=[1, 1]), (N, N)),
        "Laplacian in 2D, periodic": (Laplacian(h=[1, 1], periodic=True), (N, N)),
        "Laplacian in 2D, acc=4": (Laplacian(h=[1, 1], acc=4), (N, N)),
    }
    return {
        name: operator.matrix(shape).toarray()
        for name, (operator, shape) in operators.items()
    }


def plot(result, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), dpi=110)
    for ax, (name, matrix) in zip(axes.flat, result.items()):
        # the scale is set by the interior rows; the larger entries of the
        # one-sided rows at the boundary get the darkest color
        limit = np.median(np.abs(np.diag(matrix)))
        ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(name, fontsize=11, color="#191919")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.94, bottom=0.02, wspace=0.08, hspace=0.14
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "matrices.png")
