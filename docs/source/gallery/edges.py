"""Edges in an image.

An image is an array, and its edges are where the brightness changes fast.
The size of the gradient marks the edges; the Laplacian changes its sign
exactly on them.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from findiff import Gradient, Laplacian


def test_image(n=240):
    """A slightly blurred image of a disk, a ring and a square on a
    background that gets brighter to the right."""
    x = y = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    image = 0.25 + 0.15 * X
    image[np.hypot(X + 0.45, Y - 0.4) < 0.3] = 0.9
    ring = np.hypot(X - 0.45, Y - 0.35)
    image[(ring > 0.2) & (ring < 0.35)] = 0.75
    image[(np.abs(X + 0.1) < 0.5) & (np.abs(Y + 0.5) < 0.2)] = 0.05
    return gaussian_filter(image, 2)


def compute(image=None):
    """Returns the image, the size of its gradient and its Laplacian. The
    grid spacing is one pixel."""
    if image is None:
        image = test_image()

    gradient = Gradient(h=[1, 1], acc=4)(image)
    steepness = np.hypot(*gradient)
    laplacian = Laplacian(h=[1, 1], acc=4)(image)

    return image, steepness, laplacian


def plot(result, path):
    import matplotlib.pyplot as plt

    image, steepness, laplacian = result
    limit = np.abs(laplacian).max()
    panels = [
        ("image", image, {"cmap": "gray", "vmin": 0, "vmax": 1}),
        ("size of the gradient", steepness, {"cmap": "gray_r"}),
        ("Laplacian", laplacian, {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), dpi=110)
    for ax, (title, values, options) in zip(axes, panels):
        ax.imshow(values.T, origin="lower", **options)
        ax.set_title(title, fontsize=11, color="#191919")
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "edges.png")
