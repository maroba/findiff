"""Vortices in a flow.

A velocity field with a row of alternating vortices, as it forms behind an
obstacle. The curl of the velocity, the vorticity, shows where the fluid
rotates and in which sense. The divergence vanishes: the flow neither
creates nor destroys fluid.
"""

import numpy as np

from findiff import Curl, Divergence

CORE = 0.35  # radius of the vortex cores
# (x, y, circulation)
VORTICES = [
    (k - 2.25 + 0.5 * (k % 2), 0.3 * (-1) ** k, 2.0 * (-1) ** k) for k in range(5)
]


def velocity(x, y):
    """A uniform stream with Lamb-Oseen vortices in it."""
    u = np.full_like(x, 0.4)
    v = np.zeros_like(x)
    for x0, y0, circulation in VORTICES:
        r2 = (x - x0) ** 2 + (y - y0) ** 2 + 1e-300
        swirl = circulation / (2 * np.pi * r2) * (1 - np.exp(-r2 / CORE**2))
        u -= swirl * (y - y0)
        v += swirl * (x - x0)
    return np.array([u, v])


def exact_vorticity(x, y):
    return sum(
        circulation
        / (np.pi * CORE**2)
        * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / CORE**2)
        for x0, y0, circulation in VORTICES
    )


def compute(n=121):
    """Returns the grid, the velocity, its curl and its divergence."""
    x = np.linspace(-3, 3, 2 * n - 1)
    y = np.linspace(-1.5, 1.5, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    flow = velocity(X, Y)

    vorticity = Curl(h=[h, h], acc=4)(flow)
    divergence = Divergence(h=[h, h], acc=4)(flow)

    return x, y, flow, vorticity, divergence


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, flow, vorticity, _ = result
    limit = np.abs(vorticity).max()

    fig, ax = plt.subplots(figsize=(8, 4.1), dpi=110)
    ax.imshow(
        vorticity.T,
        origin="lower",
        extent=(x[0], x[-1], y[0], y[-1]),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="bilinear",
    )
    ax.streamplot(
        x,
        y,
        flow[0].T,
        flow[1].T,
        color="#191919",
        linewidth=0.7,
        density=1.4,
        arrowsize=0.8,
    )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "vortices.png")
