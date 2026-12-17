"""The Bratu problem: a nonlinear boundary value problem with two solutions.

u'' + lambda exp(u) = 0 on [0, 1] with u(0) = u(1) = 0 has two solutions
for lambda below 3.5138 and none above. Newton's method finds both: the
lower one from the initial guess zero, the upper one from a large initial
guess, and both branches by continuation in lambda.
"""

import numpy as np
from scipy.optimize import brentq

from findiff import BoundaryConditions, Diff, Identity, NonlinearPDE


def exact(x, lam, upper):
    """u = -2 log(cosh((x - 1/2) theta/2) / cosh(theta/4)), where theta
    solves theta = sqrt(2 lambda) cosh(theta/4)."""

    def equation(theta):
        return theta - np.sqrt(2 * lam) * np.cosh(theta / 4)

    # the two roots lie on both sides of the minimum of the equation
    turn = brentq(lambda th: 1 - np.sqrt(2 * lam) * np.sinh(th / 4) / 4, 0, 20)
    theta = brentq(equation, turn, 40) if upper else brentq(equation, 0, turn)
    return -2 * np.log(np.cosh((x - 0.5) * theta / 2) / np.cosh(theta / 4))


def compute(n=101, lambdas=None):
    if lambdas is None:
        lambdas = np.linspace(0.25, 3.45, 17)
    x = np.linspace(0, 1, n)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0

    def solve(lam, guess):
        pde = NonlinearPDE(
            lambda u: d2(u) + lam * np.exp(u),
            0,
            bc,
            jacobian=lambda u: d2 + lam * np.exp(u) * Identity(),
        )
        return pde.solve(guess), pde.residual_norms

    # both branches by continuation: each solution is the initial guess
    # for the next value of lambda
    branches = {}
    for name, guess in (("lower", 0 * x), ("upper", 30 * x * (1 - x))):
        solutions = []
        for lam in lambdas if name == "lower" else lambdas[::-1]:
            guess, _ = solve(lam, guess)
            solutions.append(guess)
        branches[name] = solutions if name == "lower" else solutions[::-1]

    errors = {
        name: max(
            np.abs(u - exact(x, lam, name == "upper")).max()
            for lam, u in zip(lambdas, branches[name])
        )
        for name in branches
    }
    # Newton's method at lambda = 1, from the two initial guesses
    history = {
        "lower": solve(1.0, 0 * x)[1],
        "upper": solve(1.0, 14 * x * (1 - x))[1],
    }
    return x, lambdas, branches, errors, history


def plot(result, path):
    import matplotlib.pyplot as plt

    x, lambdas, branches, errors, history = result
    colors = {"lower": "#257de0", "upper": "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), dpi=110)

    ax = axes[0]
    curve = np.linspace(0.02, 3.5137, 400)
    for name in ("lower", "upper"):
        top = [exact(np.array([0.5]), lam, name == "upper")[0] for lam in curve]
        ax.plot(curve, top, color="#191919", linewidth=1)
        ax.plot(
            lambdas,
            [u.max() for u in branches[name]],
            "o",
            color=colors[name],
            markersize=4,
            label=name + " branch",
        )
    ax.set_xlabel(r"$\lambda$", color="#666666")
    ax.set_ylabel(r"$u(1/2)$", color="#666666")
    ax.set_title("both solutions, exact and Newton", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    for name, index in (("lower", 3), ("upper", 3)):
        u = branches[name][index]
        ax.plot(x, u, color=colors[name], linewidth=2, label=name)
    ax.set_xlabel("x", color="#666666")
    ax.set_title(
        r"the two solutions for $\lambda = %.2f$" % lambdas[3],
        fontsize=10,
        color="#191919",
    )
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    for name, norms in history.items():
        ax.semilogy(range(len(norms)), norms, "o-", color=colors[name], label=name)
    ax.set_xlabel("Newton step", color="#666666")
    ax.set_title(r"residual, $\lambda = 1$", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False)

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
    plot(compute(), "bratu.png")
