"""Heat flow in a plate with mixed boundary conditions.

The steady temperature solves the Laplace equation. The bottom edge is held
at 300 and the right edge at a temperature that falls from 300 to 100. The
left and the top edge are insulated: no heat flows across them, which is a
Neumann condition. The heat flux is minus the gradient of the temperature.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Diff, Gradient


def compute(n=100):
    """Returns the grid, the temperature and the heat flux."""
    x = y = np.linspace(0, 1, n)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    laplacian = Diff(0, dx) ** 2 + Diff(1, dy) ** 2

    bc = BoundaryConditions(X.shape)
    bc[0, :] = Diff(0, dx), 0  # insulated: du/dx = 0 at x = 0
    bc[-1, :] = 300 - 200 * Y  # held at a temperature profile
    bc[:, 0] = 300  # held at 300
    bc[1:-1, -1] = Diff(1, dy), 0  # insulated: du/dy = 0 at y = 1

    temperature = PDE(laplacian, np.zeros_like(X), bc).solve()
    flux = -Gradient(h=[dx, dy], acc=2)(temperature)

    return x, y, temperature, flux


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, temperature, flux = result

    fig, ax = plt.subplots(figsize=(6.6, 5), dpi=110)
    image = ax.imshow(
        temperature.T,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap="inferno",
        vmin=100,
        vmax=300,
        interpolation="bilinear",
    )
    ax.streamplot(
        x,
        y,
        flux[0].T,
        flux[1].T,
        color="white",
        linewidth=0.8,
        density=0.9,
        arrowsize=0.8,
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.08)
    colorbar.set_label("temperature", color="#666666")
    colorbar.ax.tick_params(colors="#666666", labelsize=9)
    colorbar.outline.set_edgecolor("#c2c2c2")
    labels = [
        (0.5, -0.02, "300", "center", "top"),
        (1.02, 0.5, "300 → 100", "left", "center"),
        (-0.02, 0.5, "insulated", "right", "center"),
        (0.5, 1.02, "insulated", "center", "bottom"),
    ]
    for u, v, text, ha, va in labels:
        ax.text(
            u,
            v,
            text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=9,
            color="#666666",
            rotation=90 if u < 0 or u > 1 else 0,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    fig.subplots_adjust(left=0.05, right=0.9, top=0.94, bottom=0.06)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "heat_plate.png")
