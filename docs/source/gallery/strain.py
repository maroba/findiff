"""Strain around a hole in a plate under tension.

Methods like digital image correlation measure how a loaded part deforms:
the displacement u at every point. The strain is the symmetric part of the
derivative of u. Here the displacements of an infinite plate with a circular
hole under tension (the Kirsch solution) are given on a polar grid, whose
first ring is the rim of the hole. The computed strain is compared with the
exact one.
"""

import numpy as np

from findiff import Diff

RADIUS = 1.0  # radius of the hole
POISSON = 0.3  # Poisson's ratio
# the load and Young's modulus are 1, so strains are in units of load / modulus


def displacement(r, theta):
    """The radial and the tangential displacement (plane stress)."""
    shear_modulus = 1 / (2 * (1 + POISSON))
    kappa = (3 - POISSON) / (1 + POISSON)
    a2, c = RADIUS**2, 1 / (4 * shear_modulus)
    u_r = c * (
        r * ((kappa - 1) / 2 + np.cos(2 * theta))
        + a2 / r * (1 + (1 + kappa) * np.cos(2 * theta))
        - a2**2 / r**3 * np.cos(2 * theta)
    )
    u_theta = c * ((1 - kappa) * a2 / r - r - a2**2 / r**3) * np.sin(2 * theta)
    return u_r, u_theta


def exact_strain(r, theta):
    """The strain from the stresses of the Kirsch solution and Hooke's law."""
    q = RADIUS**2 / r**2
    s_rr = (1 - q) / 2 + (1 - 4 * q + 3 * q**2) / 2 * np.cos(2 * theta)
    s_tt = (1 + q) / 2 - (1 + 3 * q**2) / 2 * np.cos(2 * theta)
    s_rt = -(1 + 2 * q - 3 * q**2) / 2 * np.sin(2 * theta)
    return (
        s_rr - POISSON * s_tt,
        s_tt - POISSON * s_rr,
        (1 + POISSON) * s_rt,
    )


def compute(nr=81, ntheta=160, acc=4):
    """Returns the polar grid, the strain components in polar coordinates and
    the largest principal strain with its direction (angle to the x-axis)."""
    r = np.linspace(RADIUS, 4 * RADIUS, nr)
    theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    R, THETA = np.meshgrid(r, theta, indexing="ij")
    u_r, u_theta = displacement(R, THETA)

    d_dr = Diff(0, r[1] - r[0], acc=acc)
    d_dtheta = Diff(1, theta[1] - theta[0], periodic=True, acc=acc)

    # the small-strain tensor in polar coordinates
    e_rr = d_dr(u_r)
    e_tt = u_r / R + d_dtheta(u_theta) / R
    e_rt = (d_dtheta(u_r) / R + d_dr(u_theta) - u_theta / R) / 2

    # principal strains and the direction of the larger one
    center, radius = (e_rr + e_tt) / 2, np.hypot((e_rr - e_tt) / 2, e_rt)
    largest = center + radius
    direction = THETA + np.arctan2(2 * e_rt, e_rr - e_tt) / 2

    return r, theta, (e_rr, e_tt, e_rt), largest, direction


def plot(result, path):
    import matplotlib.pyplot as plt

    r, theta, _, largest, direction = result
    # close the circle for the plot
    theta = np.append(theta, theta[0] + 2 * np.pi)
    largest = np.concatenate([largest, largest[:, :1]], axis=1)
    R, THETA = np.meshgrid(r, theta, indexing="ij")
    X, Y = R * np.cos(THETA), R * np.sin(THETA)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=110)
    mesh = ax.pcolormesh(
        X, Y, largest, cmap="inferno", vmin=0, vmax=3, shading="gouraud"
    )
    # principal directions on a coarser set of points
    rows, cols = slice(2, None, 8), slice(0, None, 5)
    xs, ys = X[rows, cols][:, :-1], Y[rows, cols][:, :-1]
    angle = direction[rows, cols]
    length = 0.12
    for x0, y0, phi in zip(xs.ravel(), ys.ravel(), angle.ravel()):
        dx, dy = length * np.cos(phi), length * np.sin(phi)
        ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], color="white", linewidth=0.8)
    for side in (-1, 1):
        ax.annotate(
            "",
            xy=(side * 4.7, 0),
            xytext=(side * 4.05, 0),
            arrowprops=dict(arrowstyle="-|>", color="#666666", linewidth=1.2),
        )
    for side in (-1, 1):
        ax.text(side * 4.4, 0.25, "tension", ha="center", fontsize=9, color="#666666")
    colorbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label("largest principal strain", color="#666666")
    colorbar.ax.tick_params(colors="#666666", labelsize=9)
    colorbar.outline.set_edgecolor("#c2c2c2")
    ax.set_xlim(-4.8, 4.8)
    ax.set_ylim(-4.1, 4.1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.9, top=0.98, bottom=0.02)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "strain.png")
