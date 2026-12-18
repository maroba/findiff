"""The derivative of noisy data.

Measured data carry noise. A finite difference divides differences of the
data by the grid spacing h, so the noise in the derivative grows like
noise / h, while the truncation error falls like h ** acc. The total error
is smallest in between. Averaging the data over blocks of points before
differentiating removes most of the noise; least squares polynomials over a
window (SmoothDiff) and regularized derivatives do better. For a derivative
with jumps, total variation regularization keeps them sharp.
"""

import numpy as np

from findiff import Diff, SmoothDiff, tikhonov_derivative, tv_derivative

NOISE = 1e-3  # standard deviation of the measurement noise


def pulse(x):
    return np.exp(-(((x - 0.5) / 0.1) ** 2))


def slope(x):
    return -200 * (x - 0.5) * pulse(x)


def rms(values):
    return np.sqrt(np.mean(values**2))


# the speed of a vehicle: piecewise constant, with jumps
TIMES = [0.0, 2.5, 5.0, 7.5, 10.0]
SPEEDS = [1.0, 3.0, 0.5, 2.0]


def speed(t):
    return np.array(SPEEDS)[np.clip(np.searchsorted(TIMES, t, "right") - 1, 0, 3)]


def position(t):
    return np.interp(
        t, TIMES, np.concatenate([[0], np.cumsum(np.diff(TIMES) * SPEEDS)])
    )


def compute(accs=(2, 4, 6), samples=40, block=20, window=121, alpha=1e-8, points=401):
    """Returns the error against the grid spacing for each accuracy order,
    the derivative of one data set without and with averaging, smoothed
    by SmoothDiff and by Tikhonov regularization, and the speed of a
    vehicle from noisy positions."""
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

    # least squares polynomials over a window, and Tikhonov regularization
    h = x[1] - x[0]
    smoothed = {
        "SmoothDiff, %d points" % window: SmoothDiff(0, h, window=window, degree=3)(
            data
        ),
        "Tikhonov": tikhonov_derivative(data, h, alpha=alpha),
    }

    # a derivative with jumps: the speed from noisy positions
    rng = np.random.RandomState(1)
    t = np.linspace(0, 10, points)
    dt = t[1] - t[0]
    positions = position(t) + 0.02 * rng.standard_normal(t.size)
    speeds = {
        "SmoothDiff, 11 points": SmoothDiff(0, dt, window=11, degree=2)(positions),
        "Tikhonov": tikhonov_derivative(positions, dt, alpha=1e-4),
        "total variation": tv_derivative(positions, dt, alpha=1e-3),
    }

    return (
        spacings,
        errors,
        (x, naive),
        (x_mean, averaged),
        smoothed,
        (t, speeds),
    )


def plot(result, path):
    import matplotlib.pyplot as plt

    spacings, errors, (x, naive), (x_mean, averaged), smoothed, (t, speeds) = result
    colors = ["#257de0", "#f47230", "#00b894"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), dpi=110)
    (left, right), (lower_left, lower_right) = axes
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

    lower_left.axhline(0, color="#191919", linewidth=0.8)
    lower_left.plot(
        x_mean,
        averaged - slope(x_mean),
        "o",
        color="#257de0",
        markersize=3.5,
        label="averaged first (error %.3f)" % rms(averaged - slope(x_mean)),
    )
    for (name, values), color in zip(smoothed.items(), ("#f47230", "#00b894")):
        error = rms(values - slope(x))
        lower_left.plot(
            x,
            values - slope(x),
            color=color,
            linewidth=1,
            label=f"{name} (error {error:.3f})",
        )
    lower_left.set_ylim(-0.12, 0.12)
    lower_left.set_xlabel("x", color="#666666")
    lower_left.set_ylabel("error of the derivative", color="#666666")
    lower_left.set_title("smoothed while differentiating", fontsize=10, color="#191919")
    lower_left.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)

    fine = np.linspace(0, 10, 2000)
    lower_right.plot(fine, speed(fine), color="#191919", linewidth=1, label="exact")
    for (name, values), color in zip(speeds.items(), ("#9cc5f2", "#00b894", "#f47230")):
        error = rms(values - speed(t))
        lower_right.plot(
            t, values, color=color, linewidth=1.1, label=f"{name} (error {error:.2f})"
        )
    lower_right.set_ylim(-0.2, 5.2)
    lower_right.set_xlabel("time", color="#666666")
    lower_right.set_ylabel("speed", color="#666666")
    lower_right.set_title(
        "speed from noisy positions: total variation keeps the jumps",
        fontsize=10,
        color="#191919",
    )
    lower_right.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)

    for ax in axes.flat:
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
