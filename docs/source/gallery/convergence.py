"""Accuracy orders: how fast the error falls when the grid gets finer.

The first and the second derivative of exp(sin(x)) are computed on finer and
finer grids, with the accuracy orders 2, 4, 6 and 8 of findiff and with
numpy.gradient. Halving the grid spacing divides the error by 2 ** order,
until rounding errors take over.
"""

import numpy as np

from findiff import Diff

ORDERS = (2, 4, 6, 8)


def compute(sizes=(17, 33, 65, 129, 257, 513, 1025)):
    """Returns the grid spacings and the largest errors on the whole grid,
    boundary included, as errors[derivative][method]."""
    spacings = []
    errors = {1: {}, 2: {}}

    def record(derivative, method, result, exact):
        errors[derivative].setdefault(method, []).append(np.abs(result - exact).max())

    for n in sizes:
        x = np.linspace(1, 6, n)
        dx = x[1] - x[0]
        f = np.exp(np.sin(x))
        exact = {1: np.cos(x) * f, 2: (np.cos(x) ** 2 - np.sin(x)) * f}
        spacings.append(dx)

        d_dx = Diff(0, dx)
        for acc in ORDERS:
            record(1, f"findiff, acc={acc}", d_dx(f, acc=acc), exact[1])
            record(2, f"findiff, acc={acc}", (d_dx**2)(f, acc=acc), exact[2])

        # numpy.gradient is a first derivative; applied twice it gives the
        # second one. edge_order says how accurate it is at the boundary.
        for name, options in (
            ("numpy.gradient", {}),
            ("numpy.gradient, edge_order=2", {"edge_order": 2}),
        ):
            first = np.gradient(f, dx, **options)
            record(1, name, first, exact[1])
            record(2, name, np.gradient(first, dx, **options), exact[2])

    return np.array(spacings), {
        derivative: {method: np.array(e) for method, e in by_method.items()}
        for derivative, by_method in errors.items()
    }


def plot(result, path):
    import matplotlib.pyplot as plt

    spacings, errors = result
    styles = {
        "findiff, acc=2": {"color": "#257de0", "marker": "o"},
        "findiff, acc=4": {"color": "#f47230", "marker": "o"},
        "findiff, acc=6": {"color": "#00b894", "marker": "o"},
        "findiff, acc=8": {"color": "#f2a600", "marker": "o"},
        "numpy.gradient": {"color": "#191919", "linestyle": (0, (1, 2))},
        "numpy.gradient, edge_order=2": {"color": "#191919", "linestyle": (0, (5, 3))},
    }
    titles = {1: "first derivative", 2: "second derivative"}

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), dpi=110, sharey=True)
    for ax, derivative in zip(axes, (1, 2)):
        for method, style in styles.items():
            ax.loglog(
                spacings,
                errors[derivative][method],
                linewidth=2 if "marker" in style else 1.6,
                markersize=4.5,
                label=method,
                **style,
            )
        ax.set_title(titles[derivative], fontsize=11, color="#191919")
        ax.set_xlabel("grid spacing", color="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9, which="both")
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("largest error", color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor="#191919",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "convergence.png")
