"""A plate capacitor in a grounded box.

Two plates at the potentials +1/2 and -1/2 sit in a box whose walls are
grounded. The plates are grid points inside the domain with Dirichlet
conditions. The electric field is minus the gradient of the potential, and
the charge on a plate is the flux of the field out of a box around it (Gauss's
law). All lengths are per unit depth, charges in units of the permittivity.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Gradient, Laplacian

WIDTH = 2.0  # of the plates
GAP = 0.5  # between the plates


def flux(ex, ey, x, y, box):
    """The flux of (ex, ey) out of the rectangle box = (x0, x1, y0, y1)."""
    i0, i1 = np.searchsorted(x, box[:2])
    j0, j1 = np.searchsorted(y, box[2:])
    xs, ys = x[i0 : i1 + 1], y[j0 : j1 + 1]

    def integral(values, s):  # trapezoidal rule
        return np.sum((values[1:] + values[:-1]) / 2 * np.diff(s))

    return (
        integral(ey[i0 : i1 + 1, j1], xs)
        - integral(ey[i0 : i1 + 1, j0], xs)
        + integral(ex[i1, j0 : j1 + 1], ys)
        - integral(ex[i0, j0 : j1 + 1], ys)
    )


def compute(h=0.025):
    """Returns the grid, the potential, the field and the capacitance."""
    x = np.arange(-3, 3 + h / 2, h)
    y = np.arange(-2, 2 + h / 2, h)
    X, Y = np.meshgrid(x, y, indexing="ij")

    plates = np.abs(X) <= WIDTH / 2 + h / 4
    top = plates & (np.abs(Y - GAP / 2) < h / 2)
    bottom = plates & (np.abs(Y + GAP / 2) < h / 2)

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)  # the grounded box
    bc[top] = 0.5  # conditions on points inside the grid
    bc[bottom] = -0.5

    potential = PDE(Laplacian(h=[h, h]), np.zeros_like(X), bc).solve()
    ex, ey = -Gradient(h=[h, h])(potential)

    # a box around the upper plate that does not touch the lower one
    around = (-WIDTH / 2 - 0.4, WIDTH / 2 + 0.4, GAP / 2 - 0.12, GAP / 2 + 0.6)
    charge = flux(ex, ey, x, y, around)
    capacitance = charge / 1.0  # the voltage between the plates is 1

    return x, y, potential, (ex, ey), capacitance


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, potential, (ex, ey), capacitance = result

    fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=110)
    ax.imshow(
        potential.T,
        origin="lower",
        extent=(x[0], x[-1], y[0], y[-1]),
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        interpolation="bilinear",
    )
    ax.streamplot(
        x,
        y,
        ex.T,
        ey.T,
        color="#191919",
        linewidth=0.6,
        density=1.3,
        arrowsize=0.6,
    )
    for level, color in ((GAP / 2, "#f47230"), (-GAP / 2, "#257de0")):
        ax.plot([-WIDTH / 2, WIDTH / 2], [level, level], color=color, linewidth=4)
    ax.text(
        0.5,
        -0.02,
        f"capacitance {capacitance:.2f} ε per unit depth "
        f"(ideal plates: {WIDTH / GAP:.0f} ε)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#666666",
    )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.07)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "capacitor.png")
