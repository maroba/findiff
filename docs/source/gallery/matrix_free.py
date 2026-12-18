"""Matrix-free Krylov solvers: a 3D boundary value problem without its matrix.

The operator a(x, y, z) * Laplacian, with a coefficient that varies by a
factor of 1.5, is applied to vectors by its stencils, and GMRES solves the
system with these products alone. Without a preconditioner, the number of
iterations grows with the grid; with the fast Poisson solver as the
preconditioner, it stays the same. Without the matrix, the solve needs less
memory and less time, since the matrix need not be assembled.
"""

import time
import tracemalloc
import warnings

import numpy as np

from findiff import PDE, BoundaryConditions, Diff, FastPoisson


def problem(n):
    """a * Laplacian(u) = f on the unit cube, with the exact solution
    u = sin(pi x) sin(pi y) sin(pi z) + x y z, and u = exact on the boundary."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    a = 1 + 0.5 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z) + X * Y * Z
    f = -3 * np.pi**2 * a * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)

    L = a * (Diff(0, h) ** 2 + Diff(1, h) ** 2 + Diff(2, h) ** 2)
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(exact)
    return PDE(L, f, bc), h, exact


def solve(n, preconditioned=True):
    """The solution, and the residual after each GMRES iteration."""
    pde, h, exact = problem(n)
    norms = []
    options = {}
    if preconditioned:
        options["preconditioner"] = FastPoisson(exact.shape, h).aslinearoperator()
    with warnings.catch_warnings():
        # old SciPy versions warn about the default of atol
        warnings.simplefilter("ignore", DeprecationWarning)
        u = pde.solve(
            solver="gmres",
            matrix_free=True,
            rtol=1e-10,
            restart=50,
            maxiter=100000,
            callback=norms.append,
            callback_type="pr_norm",
            **options,
        )
    return u, exact, np.array(norms)


def histories(sizes=(17, 33, 65)):
    """The residuals per iteration, with and without preconditioner."""
    result = {}
    for n in sizes:
        for preconditioned in (False, True):
            _, _, norms = solve(n, preconditioned=preconditioned)
            result[n, preconditioned] = norms
    return result


def solve_with(pde, preconditioner, matrix_free):
    """BiCGSTAB with the preconditioner, with the matrix or without it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return pde.solve(
            solver="bicgstab",
            matrix_free=matrix_free,
            preconditioner=preconditioner,
            rtol=1e-10,
        )


def costs(sizes=(17, 25, 33, 49, 65)):
    """The time of BiCGSTAB with the FFT preconditioner, and the memory it
    allocates on top of the problem (in bytes per grid point, as NumPy and
    SciPy report it), with the matrix and without it. Also the largest
    error of the solution, compared with the exact one."""
    result = {}
    for matrix_free in (False, True):
        seconds, per_point, errors = [], [], []
        for n in sizes:
            pde, h, exact = problem(n)
            preconditioner = FastPoisson(exact.shape, h).aslinearoperator()
            start = time.perf_counter()
            u = solve_with(pde, preconditioner, matrix_free)
            seconds.append(time.perf_counter() - start)
            errors.append(np.abs(u - exact).max())
            # a second run for the memory, since tracing slows it down
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            solve_with(pde, preconditioner, matrix_free)
            per_point.append((tracemalloc.get_traced_memory()[1] - before) / n**3)
            tracemalloc.stop()
        name = "matrix-free" if matrix_free else "with the matrix"
        result[name] = (
            np.array([n**3 for n in sizes]),
            np.array(seconds),
            np.array(per_point),
            np.array(errors),
        )
    return result


def compute(**sizes):
    return (
        histories(**sizes.get("histories", {})),
        costs(**sizes.get("costs", {})),
    )


def plot(result, path):
    import matplotlib.pyplot as plt

    residuals, measured = result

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
    sizes = sorted({n for n, _ in residuals})
    shades = dict(zip(sizes, ["#9cc5f2", "#5ea3ea", "#257de0", "#0a3d91"]))
    oranges = dict(zip(sizes, ["#f9b98f", "#f47230", "#b4470f", "#7a2c05"]))
    for (n, preconditioned), norms in residuals.items():
        norms = norms / norms[0]
        if preconditioned:
            ax.semilogy(norms, "o-", color=shades[n], markersize=3, label=f"FFT, {n}³")
        else:
            ax.semilogy(norms, color=oranges[n], linewidth=1.2, label=f"none, {n}³")
    ax.set_xscale("symlog", linthresh=20)
    ax.set_title("GMRES residual, by preconditioner", fontsize=10.5, color="#191919")
    ax.set_xlabel("iteration", color="#666666")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style(ax)

    colors = ["#8c8c8c", "#257de0"]
    ax = axes[1]
    for (name, (points, seconds, _, _)), color in zip(measured.items(), colors):
        ax.loglog(points, seconds, "o-", color=color, markersize=4, label=name)
    ax.set_title("time of BiCGSTAB, FFT preconditioner", fontsize=10.5, color="#191919")
    ax.set_xlabel("grid points", color="#666666")
    ax.set_ylabel("seconds", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    ax = axes[2]
    for (name, (points, _, per_point, _)), color in zip(measured.items(), colors):
        ax.semilogx(points, per_point, "o-", color=color, markersize=4, label=name)
    ax.set_ylim(0, None)
    ax.set_title("memory of BiCGSTAB", fontsize=10.5, color="#191919")
    ax.set_xlabel("grid points", color="#666666")
    ax.set_ylabel("bytes per grid point", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "matrix_free.png")
