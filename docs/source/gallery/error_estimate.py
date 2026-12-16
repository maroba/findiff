"""Estimating the error of a derivative without knowing the exact result.

`estimate_error` evaluates the derivative with two accuracy orders and takes
the difference as an estimate of the error. Here it is compared with the true
error for a function with a steep flank.
"""

import numpy as np

from findiff import Diff


def compute(n=201):
    """Returns the grid, the estimated and the true error of the derivative."""
    x = np.linspace(-2, 2, n)
    f = np.tanh(5 * x)
    exact = 5 / np.cosh(5 * x) ** 2

    d_dx = Diff(0, x[1] - x[0], acc=4)
    estimate = d_dx.estimate_error(f)

    true_error = np.abs(estimate.derivative - exact)
    return x, estimate.error, true_error


def plot(result, path):
    import matplotlib.pyplot as plt

    x, estimated, true_error = result

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    ax.semilogy(x, true_error, color="#257de0", linewidth=2, label="true error")
    ax.semilogy(
        x,
        estimated,
        color="#f47230",
        linewidth=2,
        linestyle=(0, (4, 2)),
        label="estimated error",
    )
    ax.set_xlabel("x", color="#666666")
    ax.set_ylabel("error of the first derivative of tanh(5x)", color="#666666")
    ax.set_ylim(1e-12, 1)
    ax.legend(frameon=False, fontsize=10, labelcolor="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9, which="both")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "error_estimate.png")
