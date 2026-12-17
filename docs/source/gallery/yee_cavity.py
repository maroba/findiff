"""Light in a metal box: Maxwell's equations on a Yee grid.

In two dimensions, a wave with the electric field E_z along z and the
magnetic field (H_x, H_y) in the plane solves (in units with c = 1)

    dH_x/dt = -dE_z/dy,   dH_y/dt = dE_z/dx,   dE_z/dt = dH_y/dx - dH_x/dy.

On the staggered grid of Yee (1966), E_z lives on the nodes, H_x halfway
between nodes in y and H_y halfway in x; the time steps are staggered as
well (leapfrog). The walls of the box and a metal post are perfect
conductors, where E_z = 0.
"""

import numpy as np

from findiff import Diff


def operators(h):
    """The derivatives between nodes and midpoints along both axes."""
    to_mid = [Diff(axis, h, to="midpoints") for axis in (0, 1)]
    to_nodes = [Diff(axis, h, to="nodes") for axis in (0, 1)]
    return to_mid, to_nodes


def post(X, Y):
    """The metal post: a square in the box."""
    return (np.abs(X - 0.68) < 0.08) & (np.abs(Y - 0.55) < 0.08)


def simulate(frames=48, n=121, courant=0.5, duration=2.4):
    """Returns the grid, the times, E_z at those times and the largest
    divergence of H during the run."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    (dx_mid, dy_mid), (dx_nodes, dy_nodes) = operators(h)

    metal = post(X, Y)
    metal[[0, -1], :] = metal[:, [0, -1]] = True

    ez = np.exp(-((X - 0.3) ** 2 + (Y - 0.4) ** 2) / 0.05**2)
    ez[metal] = 0
    hx = np.zeros((n, n - 1))  # at (x_i, y_j + h/2)
    hy = np.zeros((n - 1, n))  # at (x_i + h/2, y_j)

    dt = courant * h
    steps_per_frame = round(duration / frames / dt)
    times, fields, divergence = [0.0], [ez.copy()], 0.0
    for frame in range(frames):
        for _ in range(steps_per_frame):
            hx -= dt * dy_mid(ez)
            hy += dt * dx_mid(ez)
            ez += dt * (dx_nodes(hy) - dy_nodes(hx))
            ez[metal] = 0
        divergence = max(divergence, np.abs(dx_mid(hx) + dy_mid(hy)).max())
        times.append((frame + 1) * steps_per_frame * dt)
        fields.append(ez.copy())
    return x, np.array(times), np.array(fields), divergence


def mode_frequency(n=41, courant=0.5, periods=3):
    """Lets the lowest mode of the empty box, E_z = sin(pi x) sin(pi y),
    oscillate and returns its angular frequency, from the zeros of E_z in
    the center of the box."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    (dx_mid, dy_mid), (dx_nodes, dy_nodes) = operators(h)
    dt = courant * h
    omega = np.pi * np.sqrt(2)
    ez = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # the leapfrog scheme needs H half a time step before the start:
    # H(-dt/2) = H(0) - dt/2 dH/dt(0), with H(0) = 0
    hx = 0.5 * dt * dy_mid(ez)
    hy = -0.5 * dt * dx_mid(ez)
    center = n // 2
    values = [ez[center, center]]
    for _ in range(round(periods * 2 * np.pi / omega / dt)):
        hx -= dt * dy_mid(ez)
        hy += dt * dx_mid(ez)
        ez += dt * (dx_nodes(hy) - dy_nodes(hx))
        ez[[0, -1], :] = ez[:, [0, -1]] = 0
        values.append(ez[center, center])
    values = np.array(values)
    # zeros of the cosine, by linear interpolation between the steps
    sign_change = np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    zeros = (sign_change - values[sign_change] / np.diff(values)[sign_change]) * dt
    half_period = np.mean(np.diff(zeros))
    return np.pi / half_period


def discrete_frequency(n=41, courant=0.5):
    """The frequency of the lowest mode predicted by the dispersion relation
    of the Yee scheme: (2/dt sin(w dt/2))^2 = 2 (2/h sin(pi h/2))^2."""
    h = 1 / (n - 1)
    dt = courant * h
    k = 2 / h * np.sin(np.pi * h / 2)
    return 2 / dt * np.arcsin(dt / 2 * np.sqrt(2) * k)


def animate(x, t, fields, divergence, path):
    """Writes the animation of E_z."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    X, Y = np.meshgrid(x, x, indexing="ij")
    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=70)
    image = ax.imshow(
        fields[0].T,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap="RdBu_r",
        vmin=-0.3,
        vmax=0.3,
        interpolation="bilinear",
    )
    ax.contourf(X, Y, post(X, Y).astype(float), levels=[0.5, 1.5], colors="#666666")
    label = ax.text(
        0.98, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=10
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#666666")
        spine.set_linewidth(2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

    def update(frame):
        image.set_data(fields[frame].T)
        label.set_text(f"t = {t[frame]:.2f}")
        return image, label

    animation = FuncAnimation(fig, update, frames=len(fields), interval=100)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "yee_cavity.gif")
