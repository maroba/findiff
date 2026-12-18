"""Slow viscous flow: the Stokes equations on a staggered grid.

In a flow so slow or so viscous that inertia does not matter, the velocity
(u, v) and the pressure p of an incompressible fluid obey the Stokes
equations

    -nu (u_xx + u_yy) + p_x = f_x
    -nu (v_xx + v_yy) + p_y = f_y
                  u_x + v_y = 0.

On the marker-and-cell (MAC) grid of Harlow and Welch (1965), the pressure
lives at the centers of the cells, u at the midpoints of their vertical
faces and v at those of their horizontal faces. The derivatives to and from
the midpoints of a staggered grid couple the three fields without the
oscillating pressure modes of a collocated grid, and the divergence of the
discrete velocity vanishes in every cell.

Each field has one layer of ghost points around the unit square, so that
every operator maps between grids of matching shapes. The equation of a
ghost point is replaced by a boundary condition: a velocity that vanishes,
or takes the speed of the lid, on the wall halfway between a ghost point and
its neighbor. The pressure is only determined up to a constant, which
``pin`` fixes at one cell.
"""

import numpy as np

from findiff import PDE, BlockOperator, BoundaryConditions, Diff, Identity


def grids(n):
    """The points of u, v and p on n x n cells of the unit square, with one
    layer of ghost points around it."""
    h = 1 / n
    nodes = np.arange(-1, n + 2) * h  # the walls are nodes 1 and n + 1
    centers = (np.arange(-1, n + 1) + 0.5) * h
    return (
        h,
        np.meshgrid(nodes, centers, indexing="ij"),
        np.meshgrid(centers, nodes, indexing="ij"),
        np.meshgrid(centers, centers, indexing="ij"),
    )


def stokes(n, fx, fy, lid=0.0, pressure=0.0, viscosity=1.0):
    """Solves the Stokes equations with the forces fx and fy on the points of
    u and v, a lid moving at the given speed and the pressure at the first
    cell; returns u, v and p, ghost points included."""
    h, U, V, P = grids(n)
    laplacian = Diff(0, h) ** 2 + Diff(1, h) ** 2
    system = BlockOperator(
        [
            [-viscosity * laplacian, None, Diff(0, h, to="nodes")],
            [None, -viscosity * laplacian, Diff(1, h, to="nodes")],
            [Diff(0, h, to="midpoints"), Diff(1, h, to="midpoints"), None],
        ]
    )
    # u: zero on the walls x = 0, 1 and on their outer ghost points; on the
    # walls y = 0, 1, the value halfway to the ghost point is the wall speed
    bc_u = BoundaryConditions(U[0].shape)
    bc_u[:, 0] = Identity() + h / 2 * Diff(1, h), 0
    bc_u[:, -1] = Identity() - h / 2 * Diff(1, h), lid
    bc_u[[0, 1, -2, -1], :] = 0
    bc_v = BoundaryConditions(V[0].shape)
    bc_v[0, :] = Identity() + h / 2 * Diff(0, h), 0
    bc_v[-1, :] = Identity() - h / 2 * Diff(0, h), 0
    bc_v[:, [0, 1, -2, -1]] = 0
    bc_p = BoundaryConditions(P[0].shape)  # the ghost cells are not needed
    bc_p[[0, -1], :] = 0
    bc_p[:, [0, -1]] = 0

    pde = PDE(system, (fx, fy, 0), (bc_u, bc_v, bc_p))
    return pde.solve(pin=(2, (1, 1), pressure))


def manufactured(n):
    """The errors of u, v and p and the largest discrete divergence for an
    exact solution of the Stokes equations."""
    pi = np.pi
    h, U, V, P = grids(n)
    (x, y), (s, t) = U, V
    exact = (
        pi * np.sin(pi * x) ** 2 * np.sin(2 * pi * y),
        -pi * np.sin(2 * pi * s) * np.sin(pi * t) ** 2,
        np.cos(pi * P[0]) * np.cos(pi * P[1]),
    )
    fx = 2 * pi**3 * np.sin(2 * pi * y) * (
        2 * np.sin(pi * x) ** 2 - np.cos(2 * pi * x)
    ) - pi * np.sin(pi * x) * np.cos(pi * y)
    fy = 2 * pi**3 * np.sin(2 * pi * s) * (
        np.cos(2 * pi * t) - 2 * np.sin(pi * t) ** 2
    ) - pi * np.cos(pi * s) * np.sin(pi * t)
    u, v, p = stokes(n, fx, fy, pressure=exact[2][1, 1])
    inside = (slice(1, -1), slice(1, -1))
    divergence = Diff(0, h, to="midpoints")(u) + Diff(1, h, to="midpoints")(v)
    errors = [np.abs(a - b)[inside].max() for a, b in zip((u, v, p), exact)]
    return errors + [np.abs(divergence[inside]).max()]


def stream_function(u, h):
    """The stream function on the corners of the cells, from integrating u
    along y."""
    inner = u[1:-1, 1:-1]  # u on the vertical faces of the cells
    psi = np.zeros((inner.shape[0], inner.shape[1] + 1))
    psi[:, 1:] = h * np.cumsum(inner, axis=1)
    return psi


SIZES = np.array([16, 32, 64, 128])


def compute(n=64):
    """Returns the lid-driven cavity on n x n cells and the errors of the
    manufactured solution for several grids."""
    h, U, V, P = grids(n)
    u, v, p = stokes(n, 0 * U[0], 0 * V[0], lid=1.0)
    p = p - p[1:-1, 1:-1].mean()  # the mean pressure is zero
    psi = stream_function(u, h)
    errors = np.array([manufactured(m) for m in SIZES])
    return h, (u, v, p), psi, errors


def plot(result, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    h, (u, v, p), psi, errors = result
    n = p.shape[0] - 2
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), dpi=110)

    corners = np.arange(n + 1) * h
    inner = p[1:-1, 1:-1]
    limit = np.percentile(np.abs(inner), 97)
    image = left.pcolormesh(
        corners,
        corners,
        np.clip(inner, -limit, limit).T,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(0, -limit, limit),
        shading="flat",
    )
    left.contour(
        corners,
        corners,
        psi.T,
        levels=np.linspace(psi.min(), 0, 12)[:-1],
        colors="#191919",
        linewidths=0.8,
        linestyles="solid",
    )
    left.contour(
        corners,
        corners,
        psi.T,
        levels=psi.max() * np.array([0.1, 0.5, 0.9]),
        colors="#191919",
        linewidths=0.6,
        linestyles="dashed",
    )
    fig.colorbar(image, ax=left, label="pressure (clipped)", shrink=0.85)
    left.set_aspect("equal")
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.set_title(f"lid-driven cavity, {n} x {n} cells", fontsize=10, color="#191919")
    left.set_xlabel("x", color="#666666")
    left.set_ylabel("y", color="#666666")

    steps = 1 / SIZES
    colors = ("#257de0", None, "#f47230")
    for k, (label, color) in enumerate(zip(("u", "v", "p"), colors)):
        if k == 1:
            continue  # v has the same error as u by symmetry
        right.loglog(
            steps,
            errors[:, k],
            "o-",
            color=color,
            markersize=5,
            label=f"error of {label}",
        )
    right.loglog(
        steps,
        errors[0, 0] * (steps / steps[0]) ** 2,
        ":",
        color="#666666",
        label="order 2",
    )
    right.loglog(
        steps, errors[:, 3], "s--", color="#cc3b3b", markersize=4, label="divergence"
    )
    right.set_xticks(steps, [f"1/{m}" for m in SIZES])
    right.minorticks_off()
    right.set_xlabel("grid spacing h", color="#666666")
    right.set_ylabel("largest error", color="#666666")
    right.set_title("manufactured solution", fontsize=10, color="#191919")
    right.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        right.spines[side].set_color("#c2c2c2")
    right.grid(color="#e7e7e7", linewidth=0.8)
    right.set_axisbelow(True)
    for ax in (left, right):
        ax.tick_params(colors="#666666", labelsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "stokes.png")
