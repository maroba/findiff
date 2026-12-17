"""Projection onto divergence-free flows on a staggered grid.

Incompressible flow solvers remove the divergence of a velocity field in
every time step: they solve a Poisson equation for a pressure-like potential
p and subtract its gradient. On a staggered (MAC) grid the potential lives on
the nodes and the two velocity components on the midpoints in x and in y.
Then the discrete divergence of the projected flow vanishes to round-off.
With all values on the same points, it does not.
"""

import numpy as np
from scipy.sparse.linalg import spsolve

from findiff import Diff


def flow(X, Y):
    """A periodic flow: a vortex pair (divergence-free) plus the gradient of
    a potential (curl-free)."""
    # stream function psi = sin(x) sin(y) - 0.6 sin(2x) cos(y): (psi_y, -psi_x)
    u = np.sin(X) * np.cos(Y) + 0.6 * np.sin(2 * X) * np.sin(Y)
    v = -np.cos(X) * np.sin(Y) + 1.2 * np.cos(2 * X) * np.cos(Y)
    divergence_free = u, v
    # potential phi = cos(x + 2y) + 0.5 sin(3x): (phi_x, phi_y)
    gradient = (
        -np.sin(X + 2 * Y) + 1.5 * np.cos(3 * X),
        -2 * np.sin(X + 2 * Y),
    )
    return divergence_free, gradient


def solve_poisson(laplacian, rhs):
    """Solves laplacian(p) = rhs on the periodic grid; p is fixed at one
    point, because constants are in the null space."""
    mat = laplacian.matrix(rhs.shape).tolil()
    mat[0, :] = 0
    mat[0, 0] = 1
    b = rhs.ravel().copy()
    b[0] = 0
    return spsolve(mat.tocsr(), b).reshape(rhs.shape)


def project_staggered(n, acc=2):
    """Projects the flow on a staggered n x n grid; returns the grid, the
    velocities before and after and the divergence after."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    to_mid = [Diff(axis, h, acc=acc, periodic=True, to="midpoints") for axis in (0, 1)]
    to_nodes = [Diff(axis, h, acc=acc, periodic=True, to="nodes") for axis in (0, 1)]

    # u lives at (x + h/2, y), v at (x, y + h/2)
    (u0, _), (gu, _) = flow(X + h / 2, Y)
    (_, v0), (_, gv) = flow(X, Y + h / 2)
    u, v = u0 + gu, v0 + gv

    def divergence(u, v):
        return to_nodes[0](u) + to_nodes[1](v)

    laplacian = to_nodes[0] * to_mid[0] + to_nodes[1] * to_mid[1]
    p = solve_poisson(laplacian, divergence(u, v))
    u_new, v_new = u - to_mid[0](p), v - to_mid[1](p)
    return x, (u, v), (u_new, v_new), divergence(u_new, v_new), (u0, v0)


def project_collocated(n, acc=2):
    """The same with all values on the nodes, and the usual Laplacian."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    d = [Diff(axis, h, acc=acc, periodic=True) for axis in (0, 1)]
    (u0, v0), (gu, gv) = flow(X, Y)
    u, v = u0 + gu, v0 + gv

    def divergence(u, v):
        return d[0](u) + d[1](v)

    laplacian = d[0] ** 2 + d[1] ** 2
    p = solve_poisson(laplacian, divergence(u, v))
    u_new, v_new = u - d[0](p), v - d[1](p)
    return x, (u, v), (u_new, v_new), divergence(u_new, v_new), (u0, v0)


def compute(sizes=(16, 32, 64, 128)):
    """Returns the projection on a 32 x 32 grid and the remaining divergence
    and velocity error for several grid sizes."""
    example = project_staggered(32)
    remaining = {}
    for label, project, acc in (
        ("staggered, acc=2", project_staggered, 2),
        ("staggered, acc=4", project_staggered, 4),
        ("collocated, acc=2", project_collocated, 2),
        ("collocated, acc=4", project_collocated, 4),
    ):
        divergences, errors = [], []
        for n in sizes:
            _, _, (u, v), div, (u0, v0) = project(n, acc)
            divergences.append(np.abs(div).max())
            errors.append(max(np.abs(u - u0).max(), np.abs(v - v0).max()))
        remaining[label] = (np.array(divergences), np.array(errors))
    return example, np.array(sizes), remaining


def plot(result, path):
    import matplotlib.pyplot as plt

    (x, before, after, _, _), sizes, remaining = result
    h = x[1] - x[0]
    fig = plt.figure(figsize=(11, 3.5), dpi=110)
    axes = [
        fig.add_axes(rect)
        for rect in (
            (0.01, 0.06, 0.27, 0.82),
            (0.30, 0.06, 0.27, 0.82),
            (0.67, 0.15, 0.31, 0.73),
        )
    ]
    # velocities at the cell midpoints, averaged to the cell centers for arrows
    for ax, (u, v), title in zip(
        axes[:2], (before, after), ("the flow", "after the projection")
    ):
        uc = 0.5 * (u + np.roll(u, -1, axis=1))
        vc = 0.5 * (v + np.roll(v, -1, axis=0))
        xc = x + h / 2
        speed = np.hypot(uc, vc)
        ax.imshow(
            speed.T,
            origin="lower",
            extent=(0, 2 * np.pi, 0, 2 * np.pi),
            cmap="Blues",
            interpolation="bilinear",
            alpha=0.5,
        )
        every = slice(None, None, 2)
        ax.quiver(
            xc[every],
            xc[every],
            uc[every, every].T,
            vc[every, every].T,
            color="#191919",
            width=0.005,
            scale=30,
        )
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")

    ax = axes[2]
    colors = {
        "staggered, acc=2": "#257de0",
        "staggered, acc=4": "#0a3d91",
        "collocated, acc=2": "#f47230",
        "collocated, acc=4": "#b3470f",
    }
    for label, (divergences, _) in remaining.items():
        ax.loglog(
            sizes,
            np.maximum(divergences, 1e-17),
            "o-",
            color=colors[label],
            label=label,
            linewidth=1.5,
            markersize=4,
        )
    ax.set_xlabel("grid points per direction", color="#666666")
    ax.set_ylabel("max |div| after projection", color="#666666")
    ax.set_ylim(1e-17, 1e7)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "projection.png")
