"""The vibration modes of a drum.

The modes of a circular membrane are the eigenfunctions of the Laplacian
that vanish on the rim. The circle is embedded in a square grid: the grid
points next to the rim use the points where the grid lines cross the rim
(the Shortley-Weller method), which keeps the second order of accuracy.
"""

import numpy as np

from findiff import EmbeddedDomain


def compute(n=101, modes=8):
    """Returns the grid, the frequencies and the modes of a drum with radius
    one. The frequencies are in units of wave speed / radius."""
    x = y = np.linspace(-1, 1, n)
    drum = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1)

    operator = -drum.laplacian()
    eigenvalues, eigenmodes = operator.eigs(
        drum.shape, k=modes, sigma=0, bc=drum.boundary_conditions()
    )
    order = np.argsort(eigenvalues.real)
    frequencies = np.sqrt(eigenvalues.real[order])
    return x, y, frequencies, np.moveaxis(eigenmodes.real[..., order], -1, 0)


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, frequencies, modes = result
    rim = np.linspace(0, 2 * np.pi, 200)
    X, Y = np.meshgrid(x, y, indexing="ij")

    fig, axes = plt.subplots(2, 4, figsize=(9, 4.9), dpi=110)
    for ax, frequency, mode in zip(axes.flat, frequencies, modes):
        limit = np.abs(mode).max()
        ax.imshow(
            np.where(X**2 + Y**2 < 1, mode, np.nan).T,
            origin="lower",
            extent=(-1, 1, -1, 1),
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="bilinear",
        )
        ax.plot(np.cos(rim), np.sin(rim), color="#666666", linewidth=1)
        ax.set_title(
            f"{frequency / frequencies[0]:.3f} × lowest", fontsize=10, color="#191919"
        )
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(-1.03, 1.03)
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.subplots_adjust(
        left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.15
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "drum.png")
