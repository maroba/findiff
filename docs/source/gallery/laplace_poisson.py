"""The Laplace and the Poisson equation on a square.

Left: the steady temperature in a square plate. Three edges are held at
zero, the top edge at sin(pi x). Right: the Poisson equation with a source
and zero on all edges. Both problems have exact solutions, so the errors
can be measured.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Laplacian


def compute(n=81, acc=2):
    """Returns the grid, the two solutions and their exact counterparts."""
    x = y = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    laplacian = Laplacian(h=[h, h], acc=acc)

    # Laplace: no source, a sine profile on the top edge
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    bc[:, -1] = np.sin(np.pi * x)
    laplace = PDE(laplacian, np.zeros_like(X), bc).solve()
    laplace_exact = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)

    # Poisson: a source and zero on all edges
    source = -2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    poisson = PDE(laplacian, source, bc).solve()
    poisson_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)

    return x, y, (laplace, laplace_exact), (poisson, poisson_exact)


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, *problems = result
    titles = ["Laplace: ∇²u = 0", "Poisson: ∇²u = −2π² sin(πx) sin(πy)"]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), dpi=110)
    for ax, title, (u, exact) in zip(axes, titles, problems):
        ax.imshow(
            u.T,
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap="inferno",
            interpolation="bilinear",
        )
        lines = ax.contour(
            x, y, u.T, levels=np.linspace(0.1, 0.9, 9), colors="white", linewidths=0.7
        )
        ax.clabel(lines, fontsize=7, fmt="%.1f")
        ax.set_title(title, fontsize=10, color="#191919")
        ax.text(
            0.5,
            -0.03,
            f"largest error {np.abs(u - exact).max():.1e}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color="#666666",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.08, wspace=0.06)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "laplace_poisson.png")
