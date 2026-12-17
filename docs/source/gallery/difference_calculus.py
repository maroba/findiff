"""The classical calculus of finite differences: interpolating a table,
integrating it with Gregory's formula, and summing a series with the
Euler-Maclaurin formula.

All three come from the same identity, E = exp(hD), between the shift E and
the derivative D: Newton's, Stirling's and Bessel's formulas are series of
the fractional shift E^s, Gregory's formula is the series of the integral
Delta / ln(1 + Delta), and the Euler-Maclaurin formula the series of the
indefinite sum 1 / (exp(D) - 1).
"""

import numpy as np
from sympy import oo, symbols

from findiff import calculus


def interpolation(n=11, degree=3):
    """The error of the four interpolation formulas for exp(x) on a table of
    n points in [0, 1]."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    fine = np.linspace(0, 1, 801)
    errors = {}
    for formula in ("newton-forward", "newton-backward", "bessel", "stirling"):
        f = calculus.DifferenceInterpolation(
            np.exp(x),
            x0=0,
            h=h,
            formula=formula,
            degree=degree + 1 if formula == "stirling" else degree,
        )
        errors[formula] = np.abs(f(fine) - np.exp(fine))
    return fine, x, errors


def quadrature(sizes=(9, 17, 33, 65, 129, 257), orders=(0, 2, 4, 6)):
    """The error of Gregory's formula for the integral of 1 / (1 + x) over
    [0, 1], which is ln 2, and of Simpson's rule."""
    exact = np.log(2)
    errors = {}
    for order in orders:
        errors[order] = []
        for n in sizes:
            x = np.linspace(0, 1, n)
            value = calculus.gregory(1 / (1 + x), x[1] - x[0], order=order)
            errors[order].append(abs(value - exact))
    errors["simpson"] = []
    for n in sizes:
        x = np.linspace(0, 1, n)
        weights = np.ones(n)
        weights[1:-1:2], weights[2:-1:2] = 4, 2
        value = (x[1] - x[0]) / 3 * weights @ (1 / (1 + x))
        errors["simpson"].append(abs(value - exact))
    return np.array(sizes), {k: np.array(v) for k, v in errors.items()}


def series(starts=range(2, 21), terms=(0, 1, 2, 3)):
    """The error of pi^2 / 6 = sum 1/k^2 when the terms up to N - 1 are summed
    and the rest is estimated by the Euler-Maclaurin formula."""
    k = symbols("k", positive=True)
    exact = np.pi**2 / 6
    tails = {
        j: [
            float(calculus.euler_maclaurin(1 / k**2, k, N, oo, terms=j)) for N in starts
        ]
        for j in terms
    }
    errors = {}
    for j, tail in tails.items():
        errors[j] = np.array(
            [
                abs(sum(1 / m**2 for m in range(1, N)) + t - exact)
                for N, t in zip(starts, tail)
            ]
        )
    plain = np.array([abs(sum(1 / m**2 for m in range(1, N)) - exact) for N in starts])
    return np.array(starts), errors, plain


def compute():
    return interpolation(), quadrature(), series()


def plot(result, path):
    import matplotlib.pyplot as plt

    (
        (fine, x, interpolation_errors),
        (sizes, quadrature_errors),
        (
            starts,
            series_errors,
            plain,
        ),
    ) = result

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
    colors = {
        "newton-forward": "#8c8c8c",
        "newton-backward": "#c2c2c2",
        "bessel": "#257de0",
        "stirling": "#f47230",
    }
    labels = {
        "newton-forward": "Newton forward, cubic",
        "newton-backward": "Newton backward, cubic",
        "bessel": "Bessel, cubic",
        "stirling": "Stirling, quartic",
    }
    for formula, error in interpolation_errors.items():
        ax.semilogy(
            fine,
            np.maximum(error, 1e-16),
            color=colors[formula],
            linewidth=1.2,
            label=labels[formula],
        )
    ax.set_ylim(1e-10, 1e-3)
    ax.set_title("interpolating a table of exp(x)", fontsize=10.5, color="#191919")
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("error", color="#666666")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax.set_xticks(x[::2])
    style(ax)

    ax = axes[1]
    shades = {0: "#c2c2c2", 2: "#5ea3ea", 4: "#257de0", 6: "#0a3d91"}
    for order, errors in quadrature_errors.items():
        errors = np.maximum(errors, 1e-16)  # some are exactly zero
        if order == "simpson":
            ax.loglog(
                sizes - 1, errors, "s--", color="#f47230", markersize=4, label="Simpson"
            )
        else:
            label = "trapezoidal" if order == 0 else f"Gregory, order {order}"
            ax.loglog(
                sizes - 1, errors, "o-", color=shades[order], markersize=4, label=label
            )
    ax.set_ylim(1e-16, 1e-2)
    ax.set_title("integral of 1/(1 + x) over [0, 1]", fontsize=10.5, color="#191919")
    ax.set_xlabel("intervals", color="#666666")
    ax.set_ylabel("error", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    ax = axes[2]
    ax.semilogy(
        starts, plain, "o-", color="#c2c2c2", markersize=3, label="partial sum only"
    )
    shades = {0: "#9cc5f2", 1: "#5ea3ea", 2: "#257de0", 3: "#0a3d91"}
    for j, errors in series_errors.items():
        ax.semilogy(
            starts,
            errors,
            "o-",
            color=shades[j],
            markersize=3,
            label=f"Euler-Maclaurin, {j} terms",
        )
    ax.set_title(
        "π²/6 = Σ 1/k²: sum to N - 1, estimate the rest", fontsize=10.5, color="#191919"
    )
    ax.set_xlabel("N", color="#666666")
    ax.set_ylabel("error", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "difference_calculus.png")
