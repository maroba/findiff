"""Diffraction of a wave at a double slit.

Solves the wave equation u_tt = u_xx + u_yy in a basin. A plane wave arrives
at the left wall, which has two slits; behind them the two circular waves
interfere.
"""

import numpy as np

from findiff import BoundaryConditions, Laplacian, TimeDependentPDE

WAVELENGTH = 0.2
SLIT_DISTANCE = 0.6
SLIT_WIDTH = 0.08


def simulate(frames=32):
    """Returns the grid coordinates x, y and the solution at `frames` times."""
    x = np.linspace(0, 3, 241)
    y = np.linspace(-2, 2, 321)
    h = x[1] - x[0]

    # the wall on the left lets the wave pass only at the two slits
    slits = np.abs(np.abs(y) - SLIT_DISTANCE / 2) < SLIT_WIDTH / 2
    omega = 2 * np.pi / WAVELENGTH  # the wave speed is 1

    bc = BoundaryConditions((len(x), len(y)))
    bc.set_boundary(0)
    bc[0, slits] = lambda t: np.sin(omega * t)

    at_rest = np.zeros((len(x), len(y)))
    t = np.linspace(0, 3, 601)
    pde = TimeDependentPDE(Laplacian(h=[h, h]), at_rest, bc, t, v0=at_rest)
    solution = pde.solve(method="verlet", store_every=len(t) // frames)
    return x, y, solution.u


def animate(x, y, u, path):
    """Writes the animation; only the part of the basin near the slits is shown."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    visible = np.abs(y) <= 1
    fig = plt.figure(figsize=(6, 4), dpi=70)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    image = ax.imshow(
        u[0][:, visible].T,
        origin="lower",
        extent=(x[0], x[-1], -1, 1),
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        interpolation="bilinear",
    )

    def update(frame):
        image.set_data(u[frame][:, visible].T)
        return (image,)

    animation = FuncAnimation(fig, update, frames=len(u), interval=120)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "double_slit.gif")
