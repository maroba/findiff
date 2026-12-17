"""Why high-order boundary stencils can make a problem unstable.

The eigenvalues of the second derivative d²/dx² decide how its modes evolve
in time: in the heat equation, a mode with eigenvalue lambda changes like
exp(lambda t). On a grid with Dirichlet conditions, the exact eigenvalues are
negative and real. The one-sided stencils at the boundary move some of them
into the complex plane, from acc=6 on even to positive real parts, and the
solution explodes. With boundary="centered" all eigenvalues stay negative.
"""

import warnings

import numpy as np

from findiff import BoundaryConditions, Diff, TimeDependentPDE

ACCURACIES = (2, 4, 6, 8)


def spectrum(acc, boundary, n=51):
    """The eigenvalues of d²/dx² on [0, 1] with u = 0 at both ends, times dx²."""
    dx = 1 / (n - 1)
    matrix = (Diff(0, dx, acc=acc, boundary=boundary) ** 2).matrix((n,))
    # the boundary values are fixed, so only the interior points evolve
    interior = matrix.toarray()[1:-1, 1:-1]
    return np.linalg.eigvals(interior) * dx**2


def heat(boundary, acc=6, n=51):
    """Solves u_t = u_xx with u = sin(pi x) at t = 0.

    Returns the times and the largest deviation from the exact solution
    exp(-pi² t) sin(pi x) at each time."""
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    t = np.linspace(0, 0.02, 201)
    operator = Diff(0, dx, acc=acc, boundary=boundary) ** 2
    with warnings.catch_warnings():
        # findiff warns that the one-sided version is unstable: that is the point
        warnings.simplefilter("ignore", RuntimeWarning)
        pde = TimeDependentPDE(operator, np.sin(np.pi * x), bc, t)
        solution = pde.solve(method="crank-nicolson", store_every=1)
    exact = np.exp(-(np.pi**2) * solution.t)[:, None] * np.sin(np.pi * x)
    return solution.t, np.abs(solution.u - exact).max(axis=1)


def compute():
    """Returns the spectra for both boundary treatments and the heat equation."""
    spectra = {
        boundary: {acc: spectrum(acc, boundary) for acc in ACCURACIES}
        for boundary in ("one-sided", "centered")
    }
    runs = {boundary: heat(boundary) for boundary in ("one-sided", "centered")}
    return spectra, runs


def plot(result, path):
    import matplotlib.pyplot as plt

    spectra, runs = result
    colors = dict(zip(ACCURACIES, ["#257de0", "#00b894", "#f2a600", "#f47230"]))

    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.9), dpi=110, gridspec_kw={"width_ratios": (1, 1, 1.1)}
    )
    for ax, boundary in zip(axes, ("one-sided", "centered")):
        ax.axvspan(0, 6, color="#f47230", alpha=0.08, linewidth=0)
        ax.axvline(0, color="#c2c2c2", linewidth=0.8)
        for acc in reversed(ACCURACIES):
            values = spectra[boundary][acc]
            ax.plot(
                values.real,
                values.imag,
                "o",
                color=colors[acc],
                markersize=3.5,
                label=f"acc={acc}",
            )
        ax.set_title(f'boundary="{boundary}"', fontsize=10, color="#191919")
        ax.set_xlim(-7, 6)
        ax.set_ylim(-6.5, 6.5)
        ax.set_xlabel("Re λ·dx²", color="#666666")
        ax.text(
            3,
            5.6,
            "unstable",
            ha="center",
            va="center",
            fontsize=9,
            color="#f47230",
        )
    axes[0].set_ylabel("Im λ·dx²", color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles[::-1], labels[::-1], frameon=False, fontsize=8, loc="lower left"
    )

    ax = axes[2]
    t, one_sided = runs["one-sided"]
    t, centered = runs["centered"]
    ax.semilogy(t[1:], one_sided[1:], color="#f47230", linewidth=2, label='"one-sided"')
    ax.semilogy(t[1:], centered[1:], color="#257de0", linewidth=2, label='"centered"')
    ax.set_xticks([0, 0.01, 0.02])
    ax.set_title("heat equation, acc=6", fontsize=10, color="#191919")
    ax.set_xlabel("t", color="#666666")
    ax.set_ylabel("error", color="#666666")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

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
    plot(compute(), "boundary_stability.png")
