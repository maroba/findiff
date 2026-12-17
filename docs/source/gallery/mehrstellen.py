"""Three Laplacians for the Poisson equation: their stencils and errors.

The 5-point Laplacian is of second order, the Laplacian with acc=4 of fourth
order with a stencil two points wide, and the Mehrstellen Laplacian of
fourth order with the 9-point stencil, which reaches only the nearest
neighbors.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Laplacian, MehrstellenLaplacian


def exact(X, Y):
    return np.exp(X) * np.sin(np.pi * X) * np.sin(2 * np.pi * Y)


def source(X, Y):
    """The Laplacian of the exact solution."""
    return (
        np.exp(X)
        * np.sin(2 * np.pi * Y)
        * ((1 - 5 * np.pi**2) * np.sin(np.pi * X) + 2 * np.pi * np.cos(np.pi * X))
    )


def errors(n):
    """The largest errors of the three Laplacians on an n x n grid."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    u, f = exact(X, Y), source(X, Y)
    bc = BoundaryConditions((n, n))
    for edge in (0, -1):
        bc[edge, :] = u[edge, :]
        bc[:, edge] = u[:, edge]
    mehrstellen = MehrstellenLaplacian(h=[h, h])
    solutions = {
        "5-point, acc=2": PDE(Laplacian(h=[h, h]), f, bc).solve(),
        "acc=4": PDE(Laplacian(h=[h, h], acc=4), f, bc).solve(),
        "Mehrstellen": PDE(mehrstellen, mehrstellen.rhs(f), bc).solve(),
    }
    return {name: np.abs(v - u).max() for name, v in solutions.items()}


def stencils():
    """The weights of the three stencils around the center of a 7 x 7 grid,
    times h^2."""
    shape = (7, 7)
    center = 3 * 7 + 3
    operators = {
        "5-point, acc=2": Laplacian(h=[1, 1]),
        "acc=4": Laplacian(h=[1, 1], acc=4),
        "Mehrstellen": MehrstellenLaplacian(h=[1, 1]),
    }
    return {
        name: op.matrix(shape).toarray()[center].reshape(shape)
        for name, op in operators.items()
    }


def compute(sizes=(11, 21, 41, 81)):
    table = [errors(n) for n in sizes]
    names = list(table[0])
    return (
        np.array(sizes),
        {name: np.array([row[name] for row in table]) for name in names},
        stencils(),
    )


def plot(result, path):
    from fractions import Fraction

    import matplotlib.pyplot as plt

    sizes, errs, weights = result
    colors = {"5-point, acc=2": "#8c8c8c", "acc=4": "#f47230", "Mehrstellen": "#0a3d91"}
    fig = plt.figure(figsize=(11, 3.4), dpi=110)
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.6])
    for k, (name, w) in enumerate(weights.items()):
        ax = fig.add_subplot(grid[0, k])
        ii, jj = np.meshgrid(range(7), range(7), indexing="ij")
        ax.scatter(jj, ii, s=6, color="#d0d0d0")
        for i, j in zip(*np.nonzero(np.abs(w) > 1e-12)):
            text = str(Fraction(w[i, j]).limit_denominator(12))
            ax.scatter(j, i, s=330, color=colors[name], alpha=0.18)
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color="#191919")
        ax.set_xlim(-0.6, 6.6)
        ax.set_ylim(6.6, -0.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name, fontsize=10, color=colors[name])

    ax = fig.add_subplot(grid[0, 3])
    h = 1 / (sizes - 1)
    for name, e in errs.items():
        ax.loglog(h, e, "o-", color=colors[name], linewidth=2, markersize=4, label=name)
    ax.loglog(
        h,
        0.5 * errs["5-point, acc=2"][0] * (h / h[0]) ** 2,
        ":",
        color="#c2c2c2",
        label="h², h⁴",
    )
    ax.loglog(h, 0.5 * errs["Mehrstellen"][0] * (h / h[0]) ** 4, ":", color="#c2c2c2")
    ax.set_xticks(h)
    ax.set_xticklabels([f"1/{n - 1}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("h", color="#666666")
    ax.set_ylabel("largest error", color="#666666")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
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
    plot(compute(), "mehrstellen.png")
