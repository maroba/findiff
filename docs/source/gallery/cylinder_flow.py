"""Potential flow around a cylinder on a curvilinear grid.

The stream function of the flow around a cylinder of radius 1 in a uniform
stream solves the Laplace equation with psi = 0 on the cylinder. The grid
is polar, with radii that grow geometrically, so that the points crowd
towards the cylinder. The exact solution is psi = (r - 1/r) sin(phi).
"""

import numpy as np

from findiff import PDE, BoundaryConditions, CurvilinearGrid

OUTER = 5.0


def make_grid(n, acc):
    """A polar grid with n radii between 1 and OUTER and 2n angles."""
    s = np.linspace(0, np.log(OUTER), n)
    phi = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    S, Phi = np.meshgrid(s, phi, indexing="ij")
    R = np.exp(S)
    return CurvilinearGrid(
        [R * np.cos(Phi), R * np.sin(Phi)], acc=acc, periodic=[False, True]
    )


def exact(X, Y):
    R2 = X**2 + Y**2
    return Y * (1 - 1 / R2)


def solve(n, acc):
    """The stream function, the velocity on the cylinder, and the grid."""
    grid = make_grid(n, acc)
    X, Y = grid.coords
    bc = BoundaryConditions(grid.shape)
    bc[0, :] = 0.0  # the cylinder is a streamline
    bc[-1, :] = exact(X, Y)[-1, :]  # the far field
    psi = PDE(grid.laplacian(), np.zeros(grid.shape), bc).solve()
    # velocity u = dpsi/dy, v = -dpsi/dx
    speed = np.hypot(grid.diff(1)(psi), grid.diff(0)(psi))
    return grid, psi, speed


def error(n, acc):
    """The largest error of the stream function."""
    grid, psi, _ = solve(n, acc)
    return np.abs(psi - exact(*grid.coords)).max()


def compute(sizes=(17, 33, 65), acc_values=(2, 4)):
    errors = {acc: [error(n, acc) for n in sizes] for acc in acc_values}
    grid, psi, speed = solve(33, 4)
    return np.array(sizes), errors, grid, psi, speed


def plot(result, path):
    import matplotlib.pyplot as plt

    sizes, errors, grid, psi, speed = result
    X, Y = grid.coords
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.4), dpi=110, gridspec_kw={"width_ratios": [1.2, 1, 1]}
    )

    ax = axes[0]
    for k in range(0, X.shape[0], 2):
        ax.plot(
            np.append(X[k], X[k, 0]),
            np.append(Y[k], Y[k, 0]),
            color="#d8d8d8",
            linewidth=0.5,
        )
    for k in range(0, X.shape[1], 2):
        ax.plot(X[:, k], Y[:, k], color="#d8d8d8", linewidth=0.5)
    Xc, Yc, Pc = (np.concatenate([a, a[:, :1]], axis=1) for a in (X, Y, psi))
    ax.contour(
        Xc,
        Yc,
        Pc,
        levels=np.linspace(-4, 4, 21),
        colors="#0a3d91",
        linewidths=1,
        linestyles="solid",
    )
    ax.fill(
        np.cos(np.linspace(0, 2 * np.pi, 100)),
        np.sin(np.linspace(0, 2 * np.pi, 100)),
        color="#8c8c8c",
    )
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("grid and streamlines", fontsize=10, color="#191919")

    ax = axes[1]
    phi = np.arctan2(Y[0], X[0]) % (2 * np.pi)
    order = np.argsort(phi)
    exact_speed = 2 * np.abs(np.sin(phi))
    ax.plot(
        phi[order],
        exact_speed[order],
        color="#191919",
        linewidth=1,
        label="exact: 2 |sin φ|",
    )
    ax.plot(
        phi[order],
        speed[0][order],
        "o",
        color="#f47230",
        markersize=3,
        label="33 x 66 points",
    )
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    ax.set_xlabel("φ", color="#666666")
    ax.set_title("speed on the cylinder", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, loc="upper center")
    ax.set_ylim(0, 2.6)

    ax = axes[2]
    colors = {2: "#8c8c8c", 4: "#0a3d91"}
    for acc, e in errors.items():
        ax.loglog(
            sizes - 1,
            e,
            "o-",
            color=colors[acc],
            linewidth=2,
            markersize=4,
            label=f"acc={acc}",
        )
    ax.set_xticks(sizes - 1)
    ax.set_xticklabels([str(n - 1) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("radial intervals", color="#666666")
    ax.set_title("largest error of ψ", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

    for ax in axes[1:]:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "cylinder_flow.png")
