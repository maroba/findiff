"""The Laplacian in polar coordinates.

In polar coordinates the Laplacian has coefficients that depend on the
radius. Applied to a vibration mode of a circular membrane, a Bessel
function times a cosine, it must return the mode times a constant.
"""

import numpy as np
from scipy.special import jn_zeros, jv

from findiff import Diff

ORDER = 3  # number of nodal diameters
WAVENUMBER = jn_zeros(ORDER, 2)[-1]  # the mode vanishes at r = 1


def mode(r, phi):
    return jv(ORDER, WAVENUMBER * r) * np.cos(ORDER * phi)


def compute(nr=101, nphi=180):
    """Returns the grid, the mode and its Laplacian."""
    r = np.linspace(0.05, 1, nr)
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    R, PHI = np.meshgrid(r, phi, indexing="ij")
    f = mode(R, PHI)

    d_dr = Diff(0, r[1] - r[0], acc=4)
    d_dphi = Diff(1, phi[1] - phi[0], acc=4, periodic=True)
    laplacian = d_dr**2 + (1 / R) * d_dr + (1 / R**2) * d_dphi**2

    return r, phi, f, laplacian(f)


def plot(result, path):
    import matplotlib.pyplot as plt

    r, phi, f, laplace_f = result
    # close the circle for the plot
    phi = np.append(phi, 2 * np.pi)
    panels = [
        ("mode $f$", np.hstack([f, f[:, :1]])),
        (r"$\nabla^2 f$", np.hstack([laplace_f, laplace_f[:, :1]])),
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(8, 4.2), dpi=110, subplot_kw={"projection": "polar"}
    )
    for ax, (title, values) in zip(axes, panels):
        limit = np.abs(values).max()
        ax.contourf(
            phi, r, values, levels=np.linspace(-limit, limit, 41), cmap="RdBu_r"
        )
        ax.set_title(title, fontsize=12, color="#191919", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["polar"].set_color("#c2c2c2")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.04, wspace=0.1)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "polar.png")
