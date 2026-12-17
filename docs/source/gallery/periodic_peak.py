"""A sharp periodic peak on a uniform and on a clustered periodic grid.

The periodic function exp(10 (cos x - 1)) has a narrow peak at x = 0 and is
almost zero elsewhere. A grid that is dense near the peak differentiates it
much more accurately than a uniform grid with the same number of points.
"""

import numpy as np

from findiff import Diff

PERIOD = 2 * np.pi


def peak(x):
    return np.exp(10 * (np.cos(x) - 1))


def peak_derivative(x):
    return -10 * np.sin(x) * peak(x)


def clustered(n, strength=0.5):
    """n points on [-pi, pi), dense near 0."""
    xi = np.linspace(-np.pi, np.pi, n, endpoint=False)
    return xi - strength * np.sin(xi)


def uniform(n):
    return np.linspace(-np.pi, np.pi, n, endpoint=False)


def error(x, acc, periodic_grid):
    if periodic_grid == "uniform":
        d_dx = Diff(0, x[1] - x[0], periodic=True, acc=acc)
    else:
        d_dx = Diff(0, x, period=PERIOD, acc=acc)
    return np.abs(d_dx(peak(x)) - peak_derivative(x)).max()


def compute(sizes=(20, 40, 80, 160)):
    errors = {}
    for acc in (2, 4):
        errors[("uniform", acc)] = [error(uniform(n), acc, "uniform") for n in sizes]
        errors[("clustered", acc)] = [
            error(clustered(n), acc, "clustered") for n in sizes
        ]
    return np.array(sizes), errors


def plot(result, path):
    import matplotlib.pyplot as plt

    sizes, errors = result
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.3), dpi=110, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    ax = axes[0]
    fine = np.linspace(-np.pi, np.pi, 600)
    ax.plot(fine, peak(fine), color="#191919", linewidth=1.2)
    for x, level, color, name in (
        (uniform(40), -0.12, "#8c8c8c", "uniform"),
        (clustered(40), -0.24, "#0a3d91", "clustered"),
    ):
        ax.plot(x, np.full_like(x, level), "|", color=color, markersize=8)
        ax.text(np.pi + 0.1, level, name, va="center", fontsize=8, color=color)
    ax.set_xlim(-np.pi, np.pi + 1.2)
    ax.set_ylim(-0.35, 1.1)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.set_title("the peak and 40 grid points of each grid", fontsize=10)

    ax = axes[1]
    styles = {
        ("uniform", 2): ("#8c8c8c", "--"),
        ("uniform", 4): ("#8c8c8c", "-"),
        ("clustered", 2): ("#0a3d91", "--"),
        ("clustered", 4): ("#0a3d91", "-"),
    }
    for key, e in errors.items():
        color, style = styles[key]
        ax.loglog(
            sizes,
            e,
            "o" + style,
            color=color,
            linewidth=2,
            markersize=4,
            label=f"{key[0]}, acc={key[1]}",
        )
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("grid points", color="#666666")
    ax.set_title("largest error of the derivative", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.title.set_color("#191919")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "periodic_peak.png")
