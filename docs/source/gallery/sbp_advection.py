"""Advection with an inflow boundary: strong boundary values against SBP-SAT.

A pulse enters through the left end of [0, 1] and leaves through the right
end: u_t + u_x = 0. Central differences of fourth order with one-sided
stencils at the ends, and the inflow value set at the first grid point,
have eigenvalues with positive real parts: the solution explodes. The
summation-by-parts operator of the same order with the inflow condition as
a penalty (SAT) is stable by construction.
"""

import warnings

import numpy as np

from findiff import SBP, BoundaryConditions, Diff, TimeDependentPDE

N = 81
ACC = 4


def inflow(t):
    """The pulse that enters at x = 0."""
    return np.exp(-(((t - 0.3) / 0.08) ** 2))


def strong(x, t):
    """One-sided stencils and the inflow value set at the first point."""
    bc = BoundaryConditions(x.shape)
    bc[0] = inflow
    operator = -Diff(0, x[1] - x[0], acc=ACC)
    with warnings.catch_warnings():
        # findiff warns that the time step is unstable: that is the point
        warnings.simplefilter("ignore", RuntimeWarning)
        pde = TimeDependentPDE(operator, np.zeros_like(x), bc, t)
        solution = pde.solve(
            method="rk4",
            store_every=1,
            # stop once the solution has exploded
            callback=lambda step, time, u: bool(np.abs(u).max() < 1e8),
        )
    return solution


def sbp_sat(x, t):
    """The SBP operator with the inflow condition as a penalty."""
    sbp = SBP(len(x), h=x[1] - x[0], acc=ACC)
    sat = sbp.inflow("left", inflow, speed=1)
    pde = TimeDependentPDE(
        -sbp.diff() + sat, np.zeros_like(x), None, t, source=sat.source
    )
    return pde.solve(method="rk4", store_every=1)


def spectra(x):
    """The eigenvalues of both operators, times the grid spacing."""
    h = x[1] - x[0]
    # the inflow value is fixed, so only the other points evolve
    one_sided = -Diff(0, h, acc=ACC).matrix(x.shape).toarray()[1:, 1:]
    sbp = SBP(len(x), h=h, acc=ACC)
    penalized = (-sbp.diff() + sbp.inflow("left", 0, speed=1)).matrix(len(x))
    return (
        np.linalg.eigvals(one_sided) * h,
        np.linalg.eigvals(penalized.toarray()) * h,
    )


def compute(n=N, end=3.0):
    x = np.linspace(0, 1, n)
    t = np.linspace(0, end, int(round(end / (0.25 * (x[1] - x[0])))) + 1)
    runs = {"one-sided, strong": strong(x, t), "SBP-SAT": sbp_sat(x, t)}
    exact = inflow(t[:, None] - x)  # the pulse, which leaves at t = 1.3
    sbp = runs["SBP-SAT"]
    error = np.abs(sbp.u - exact).max()
    return x, spectra(x), runs, error


def plot(result, path):
    import matplotlib.pyplot as plt

    x, (one_sided, penalized), runs, error = result
    colors = {"one-sided, strong": "#f47230", "SBP-SAT": "#257de0"}
    fig, axes = plt.subplots(
        1, 2, figsize=(9.5, 3.9), dpi=110, gridspec_kw={"width_ratios": (1, 1.15)}
    )
    ax = axes[0]
    ax.axvspan(0, 1, color="#f47230", alpha=0.08, linewidth=0)
    ax.axvline(0, color="#c2c2c2", linewidth=0.8)
    ax.plot(
        penalized.real,
        penalized.imag,
        "o",
        color=colors["SBP-SAT"],
        markersize=4.5,
        label="SBP-SAT",
    )
    ax.plot(
        one_sided.real,
        one_sided.imag,
        "o",
        color=colors["one-sided, strong"],
        markersize=2.5,
        label="one-sided, strong",
    )
    ax.set_xlim(-1.2, 0.7)
    ax.text(0.35, 0.1, "unstable", ha="center", fontsize=9, color="#f47230")
    ax.set_xlabel("Re λ·h", color="#666666")
    ax.set_ylabel("Im λ·h", color="#666666")
    ax.set_title(
        f"eigenvalues, acc={ACC}, {len(x)} points", fontsize=10, color="#191919"
    )
    ax.legend(frameon=False, fontsize=8, loc="lower left", markerscale=1.5)

    ax = axes[1]
    for name, solution in runs.items():
        ax.semilogy(
            solution.t,
            np.abs(solution.u).max(axis=1) + 1e-16,
            color=colors[name],
            linewidth=2,
            label=name,
        )
    ax.set_ylim(1e-6, 1e8)
    ax.set_xlim(0, solution.t[-1])
    ax.set_xlabel("t", color="#666666")
    ax.set_title("largest |u|", fontsize=10, color="#191919")
    ax.legend(frameon=False, fontsize=8, loc="center right")

    for ax in axes:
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
    plot(compute(), "sbp_advection.png")
