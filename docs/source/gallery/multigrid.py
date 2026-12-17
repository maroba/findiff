"""Multigrid: solving the Poisson equation in a time proportional to the
number of grid points.

Weighted Jacobi removes the oscillating part of the error within a few
sweeps, but hardly changes the smooth part. Multigrid corrects the smooth
part on coarser grids, where it oscillates again. Each cycle reduces the
residual by the same factor on every grid, so the cost grows only linearly
with the number of grid points, while the direct solver gets expensive
quickly in three dimensions.
"""

import time

import numpy as np
from scipy import sparse

from findiff import PDE, BoundaryConditions, Diff, Laplacian, Multigrid


def system(shape):
    """The matrix of the Poisson equation with u = 0 on the boundary, and
    the rows of the boundary points."""
    h = [1 / (n - 1) for n in shape]
    laplacian = sparse.csr_matrix(Laplacian(h=h).matrix(shape))
    interior = np.zeros(shape, dtype=bool)
    interior[tuple(slice(1, -1) for _ in shape)] = True
    keep = interior.ravel().astype(float)
    matrix = sparse.diags(keep) @ laplacian + sparse.diags(1 - keep)
    return sparse.csr_matrix(matrix), np.nonzero(~interior.ravel())[0]


def smoothing(n=65, sweeps=(0, 1, 3, 10), omega=2 / 3):
    """A random error on a 1D grid after some sweeps of weighted Jacobi."""
    x = np.linspace(0, 1, n)
    A = sparse.csr_matrix((Diff(0, x[1] - x[0]) ** 2).matrix(x.shape))[1:-1, 1:-1]
    error = np.random.default_rng(3).uniform(-1, 1, n - 2)
    inverse_diagonal = 1 / A.diagonal()
    errors = {}
    for sweep in range(max(sweeps) + 1):
        if sweep in sweeps:
            errors[sweep] = np.concatenate([[0], error, [0]])
        error = error - omega * inverse_diagonal * (A @ error)
    return x, errors


def residuals(sizes=(33, 65, 129, 257), cycles=12):
    """The residual after each V-cycle for the 2D Poisson equation with a
    random right-hand side, with Jacobi and Gauss-Seidel smoothing."""
    histories = {}
    for n in sizes:
        A, rows = system((n, n))
        b = np.random.default_rng(n).standard_normal(n * n)
        b[rows] = 0
        for smoother in ("jacobi", "gauss-seidel"):
            multigrid = Multigrid(A, (n, n), smoother=smoother, rows=rows)
            try:
                multigrid.solve(b, rtol=1e-14, maxiter=cycles)
            except RuntimeError:
                pass
            norms = np.array(multigrid.residual_norms)
            histories[n, smoother] = norms / norms[0]
    return histories


def timings(
    sizes_direct=(9, 13, 17, 25, 33, 41),
    sizes_multigrid=(9, 13, 17, 25, 33, 41, 57, 81, 97),
):
    """The time to solve the 3D Poisson equation to a relative residual of
    1e-10 with the direct solver, GMRES with ILU and multigrid."""

    def problem(n):
        x = np.linspace(0, 1, n)
        h = x[1] - x[0]
        bc = BoundaryConditions((n, n, n))
        bc.set_boundary(0)
        return PDE(Laplacian(h=[h, h, h]), np.ones((n, n, n)), bc)

    def seconds(n, **kwargs):
        pde = problem(n)
        start = time.perf_counter()
        pde.solve(**kwargs)
        return time.perf_counter() - start

    result = {}
    for name, sizes, kwargs in (
        ("direct", sizes_direct, {}),
        (
            "GMRES with ILU",
            sizes_direct,
            {"solver": "gmres", "preconditioner": "ilu", "rtol": 1e-10},
        ),
        ("multigrid", sizes_multigrid, {"solver": "multigrid", "rtol": 1e-10}),
    ):
        result[name] = (
            np.array([n**3 for n in sizes]),
            np.array([seconds(n, **kwargs) for n in sizes]),
        )
    return result


def compute(**sizes):
    return (
        smoothing(),
        residuals(**sizes.get("residuals", {})),
        timings(**sizes.get("timings", {})),
    )


def plot(result, path):
    import matplotlib.pyplot as plt

    (x, errors), histories, times = result

    def style(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=110)

    ax = axes[0]
    colors = ["#c2c2c2", "#8c8c8c", "#257de0", "#0a3d91"]
    for color, (sweep, error) in zip(colors, errors.items()):
        label = (
            "random error"
            if sweep == 0
            else f"after {sweep} sweep{'s' if sweep > 1 else ''}"
        )
        ax.plot(x, error, color=color, linewidth=1.4 if sweep else 0.9, label=label)
    ax.set_title("Jacobi smooths the error", fontsize=10.5, color="#191919")
    ax.set_xlabel("x", color="#666666")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
    style(ax)

    ax = axes[1]
    shades = dict(
        zip(
            sorted({n for n, _ in histories}),
            ["#9cc5f2", "#5ea3ea", "#257de0", "#0a3d91"],
        )
    )
    for (n, smoother), norms in histories.items():
        color = shades[n] if smoother == "jacobi" else "#f47230"
        label = f"Jacobi, {n}²" if smoother == "jacobi" else None
        if smoother == "gauss-seidel" and n == max(shades):
            label = "Gauss-Seidel, all grids"
        ax.semilogy(
            np.arange(len(norms)), norms, "o-", color=color, markersize=3, label=label
        )
    ax.set_title("residual per V-cycle, 2D Poisson", fontsize=10.5, color="#191919")
    ax.set_xlabel("cycle", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    ax = axes[2]
    for (name, (points, seconds)), color in zip(
        times.items(), ["#8c8c8c", "#f47230", "#257de0"]
    ):
        ax.loglog(points, seconds, "o-", color=color, markersize=4, label=name)
    reference = times["multigrid"][0]
    ax.loglog(
        reference,
        times["multigrid"][1][-1] * reference / reference[-1],
        "--",
        color="#c2c2c2",
        linewidth=1,
        label="∝ grid points",
    )
    ax.set_title("time to solve, 3D Poisson", fontsize=10.5, color="#191919")
    ax.set_xlabel("grid points", color="#666666")
    ax.set_ylabel("seconds", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "multigrid.png")
