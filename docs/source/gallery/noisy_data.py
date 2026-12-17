"""The derivative of noisy data.

Measured data carry noise. A finite difference divides differences of the
data by the grid spacing h, so the noise in the derivative grows like
noise / h, while the truncation error falls like h ** acc. The total error
is smallest in between. Averaging the data over blocks of points before
differentiating removes most of the noise.
"""

import numpy as np

from findiff import Diff

NOISE = 1e-3  # standard deviation of the measurement noise


def pulse(x):
    return np.exp(-(((x - 0.5) / 0.1) ** 2))


def slope(x):
    return -200 * (x - 0.5) * pulse(x)


def rms(values):
    return np.sqrt(np.mean(values**2))


def compute(accs=(2, 4, 6), samples=40, block=20):
    """Returns the error against the grid spacing for each accuracy order and
    the derivative of one data set, without and with averaging."""
    rng = np.random.RandomState(0)

    # error against grid spacing, averaged over several sets of noise
    sizes = np.unique(np.logspace(1.2, 4, 29).astype(int))
    spacings = 1 / (sizes - 1)
    errors = {}
    for acc in accs:
        errors[acc] = []
        for n in sizes:
            x = np.linspace(0, 1, n)
            d_dx = Diff(0, x[1] - x[0], acc=acc)
            squares = [
                np.mean(
                    (d_dx(pulse(x) + NOISE * rng.standard_normal(n)) - slope(x)) ** 2
                )
                for _ in range(samples)
            ]
            errors[acc].append(np.sqrt(np.mean(squares)))

    # one data set on a fine grid
    x = np.linspace(0, 1, 2001)
    data = pulse(x) + NOISE * rng.standard_normal(x.size)
    naive = Diff(0, x[1] - x[0])(data)

    # the remedy: mean values over blocks of points, then the derivative
    blocks = (x.size - 1) // block
    x_mean = x[: blocks * block].reshape(blocks, block).mean(axis=1)
    data_mean = data[: blocks * block].reshape(blocks, block).mean(axis=1)
    averaged = Diff(0, x_mean[1] - x_mean[0])(data_mean)

    return spacings, errors, (x, naive), (x_mean, averaged)


def plot(result, path):
    import matplotlib.pyplot as plt

    spacings, errors, (x, naive), (x_mean, averaged) = result
    colors = ["#257de0", "#f47230", "#00b894"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=110)
    for (acc, error), color in zip(errors.items(), colors):
        left.loglog(
            spacings, error, "o-", color=color, markersize=3.5, label=f"acc={acc}"
        )
    left.set_xlabel("grid spacing h", color="#666666")
    left.set_ylabel("error of the derivative", color="#666666")
    left.text(
        0.04, 0.06, "noise wins", transform=left.transAxes, fontsize=9, color="#666666"
    )
    left.text(
        0.96,
        0.92,
        "truncation wins",
        transform=left.transAxes,
        ha="right",
        fontsize=9,
        color="#666666",
    )
    left.legend(frameon=False, fontsize=9, loc="upper center")

    fine = np.linspace(0, 1, 400)
    right.plot(
        x, naive, color="#f47230", linewidth=0.6, alpha=0.8, label="from the raw data"
    )
    right.plot(fine, slope(fine), color="#191919", linewidth=1, label="exact")
    right.plot(
        x_mean, averaged, "o", color="#257de0", markersize=3.5, label="averaged first"
    )
    right.set_ylim(-14, 14)
    right.set_xlabel("x", color="#666666")
    right.set_ylabel("derivative", color="#666666")
    right.legend(frameon=False, fontsize=9, loc="upper right")

    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "noisy_data.png")
