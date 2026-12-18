"""The acoustic modes of a ball, in spherical coordinates.

The pressure in a spherical cavity with a pressure-release wall vibrates in
modes that are eigenfunctions of the Laplacian and vanish on the wall: a
spherical Bessel function of the radius times a spherical harmonic,
j_l(k r) Y_lm(theta, phi), with the eigenvalue -k^2, where k r = 1 is a
zero of j_l. Each eigenvalue belongs to the 2 l + 1 harmonics of degree l.

The grid in spherical coordinates contains the origin and the poles; the
stencils of the derivatives run through them to the points opposite. The
eigenvalues come out with their multiplicities, and they converge with the
accuracy order, also for the disk in polar coordinates.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import spherical_jn

from findiff import BoundaryConditions, PolarGrid, SphericalGrid


def bessel_zero(degree, number):
    """The zero `number` (1, 2, ...) of the spherical Bessel function j_l."""
    grid = np.linspace(degree + 0.5, degree + 4 * number + 4, 400)
    values = spherical_jn(degree, grid)
    brackets = np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    i = brackets[number - 1]
    return brentq(lambda x: spherical_jn(degree, x), grid[i], grid[i + 1])


# the lowest eigenvalues k^2 of the ball of radius 1: (l, zero) for each
EXACT = {
    (degree, k): bessel_zero(degree, k) ** 2
    for degree, k in ((0, 1), (1, 1), (2, 1), (0, 2), (3, 1))
}


def modes(n=14, acc=4, count=17):
    """The eigenvalues k^2 and the modes of the ball on n radii, n polar
    angles and 2n azimuths."""
    grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=acc)
    bc = BoundaryConditions(grid.shape)
    bc[-1, :, :] = 0  # the pressure vanishes on the wall
    values, vectors = grid.laplacian().eigs(grid.shape, k=count, sigma=0, bc=bc)
    order = np.argsort(-values.real)
    shapes = [vectors[..., i].real for i in order]
    return grid, -values.real[order], shapes


def lowest_eigenvalue(grid):
    """The smallest eigenvalue k^2 of the Laplacian with zero on the rim."""
    bc = BoundaryConditions(grid.shape)
    if grid.R.ndim == 2:
        bc[-1, :] = 0
    else:
        bc[-1, :, :] = 0
    values, _ = grid.laplacian().eigs(grid.shape, k=1, sigma=0, bc=bc)
    return -values.real[0]


def convergence(disk=(10, 20, 40, 80), ball=(8, 12, 16)):
    """The errors of the lowest eigenvalues of the disk (j_01^2) and of the
    ball (pi^2), for the accuracy orders 2 and 4."""
    j01 = 2.404825557695773
    result = {}
    for acc in (2, 4):
        result["disk", acc] = (
            np.array(disk),
            np.array(
                [
                    abs(lowest_eigenvalue(PolarGrid.disk(1.0, n, 2 * n, acc)) - j01**2)
                    for n in disk
                ]
            ),
        )
        result["ball", acc] = (
            np.array(ball),
            np.array(
                [
                    abs(
                        lowest_eigenvalue(SphericalGrid.ball(1.0, n, n, 2 * n, acc))
                        - np.pi**2
                    )
                    for n in ball
                ]
            ),
        )
    return result


def compute(**sizes):
    return modes(**sizes.get("modes", {})), convergence(**sizes.get("convergence", {}))


def plot(result, path):
    import matplotlib.pyplot as plt

    (grid, eigenvalues, shapes), errors = result

    def style(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4), dpi=110, gridspec_kw={"width_ratios": [1, 1.15, 1]}
    )

    ax = axes[0]
    for (degree, _), value in EXACT.items():
        ax.axhline(value, color="#c2c2c2", linewidth=0.8, zorder=0)
        ax.text(
            18.3, value, f" l = {degree}", va="center", fontsize=8.5, color="#8c8c8c"
        )
    ax.plot(
        np.arange(1, len(eigenvalues) + 1),
        eigenvalues,
        "o",
        color="#257de0",
        markersize=5,
    )
    ax.set_xlim(0, 21.5)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_title("eigenvalues $k^2$ and exact values", fontsize=10.5, color="#191919")
    ax.set_xlabel("number of the eigenvalue", color="#666666")
    style(ax)

    ax = axes[1]
    # a mode of degree 2 on the sphere of half the radius
    index = np.argmin(np.abs(grid.r - 0.5))
    mode = shapes[4][index]
    limit = np.abs(mode).max()
    ax.imshow(
        mode,
        origin="upper",
        extent=(0, 360, 180, 0),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="bilinear",
        aspect="auto",
    )
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 45, 90, 135, 180])
    ax.set_xlabel("azimuth φ (degrees)", color="#666666")
    ax.set_ylabel("polar angle θ (degrees)", color="#666666")
    ax.tick_params(colors="#666666", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    ax.set_title(
        f"a mode with l = 2 on the sphere r = {grid.r[index]:.2f}",
        fontsize=10.5,
        color="#191919",
    )

    ax = axes[2]
    colors = {"disk": "#8c8c8c", "ball": "#257de0"}
    for (shape, acc), (sizes, error) in errors.items():
        ax.loglog(
            sizes,
            error,
            "o-" if acc == 4 else "s--",
            color=colors[shape],
            markersize=4,
            label=f"{shape}, acc={acc}",
        )
    ax.set_title("error of the lowest eigenvalue", fontsize=10.5, color="#191919")
    ax.set_xlabel("radial points", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    ticks = [8, 10, 20, 40, 80]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "ball_modes.png")
