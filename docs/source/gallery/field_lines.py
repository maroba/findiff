"""The electric field of three charges.

The field is the negative gradient of the potential. The potential is given
on a grid; the gradient operator turns it into the two components of the
field, whose field lines are drawn on top.
"""

import numpy as np

from findiff import Gradient

# (x, y, charge)
CHARGES = [(-1.0, -0.5, 1.0), (1.0, -0.5, 1.0), (0.0, 0.8, -1.5)]
SIZE = 0.15  # the charges are small balls, not points


def potential(x, y):
    return sum(
        q / np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + SIZE**2) for x0, y0, q in CHARGES
    )


def compute(n=201):
    """Returns the grid, the potential and the field."""
    x = y = np.linspace(-2.5, 2.5, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    phi = potential(X, Y)

    field = -Gradient(h=[h, h], acc=4)(phi)

    return x, y, phi, field


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, phi, field = result
    limit = 0.6 * np.abs(phi).max()

    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=110)
    ax.imshow(
        phi.T,
        origin="lower",
        extent=(x[0], x[-1], y[0], y[-1]),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="bilinear",
    )
    # streamplot expects arrays indexed [y, x]
    ax.streamplot(
        x,
        y,
        field[0].T,
        field[1].T,
        color="#191919",
        linewidth=0.8,
        density=1.3,
        arrowsize=0.9,
    )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "field_lines.png")
