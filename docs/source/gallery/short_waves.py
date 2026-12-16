"""Short waves: compact schemes resolve what explicit schemes smear out.

The derivative of sin(kx) is computed on a periodic grid for longer and
shorter waves. The fewer grid points a wavelength has, the larger the error;
compact schemes stay accurate much longer than explicit ones.
"""

import numpy as np

from findiff import Diff

SCHEMES = {
    "explicit, acc=2": {"acc": 2},
    "explicit, acc=6": {"acc": 6},
    "compact=3, acc=6": {"compact": 3, "acc": 6},
    "compact=5, spectral": {"compact": 5, "acc": 4, "spectral": True},
}


def compute(n=120):
    """Returns the points per wavelength and the relative error of each scheme."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx = x[1] - x[0]
    wavenumbers = np.arange(4, n // 3 + 1)

    errors = {}
    for name, options in SCHEMES.items():
        d_dx = Diff(0, dx, periodic=True, **options)
        errors[name] = np.array(
            [
                np.abs(d_dx(np.sin(k * x)) - k * np.cos(k * x)).max() / k
                for k in wavenumbers
            ]
        )
    return n / wavenumbers, errors


def plot(result, path):
    import matplotlib.pyplot as plt

    points_per_wavelength, errors = result
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    for color, (name, error) in zip(colors, errors.items()):
        ax.loglog(points_per_wavelength, error, color=color, linewidth=2, label=name)
    ax.set_xlabel("grid points per wavelength", color="#666666")
    ax.set_ylabel("relative error of the derivative", color="#666666")
    ax.set_xticks([3, 4, 6, 10, 20, 30])
    ax.set_xticklabels(["3", "4", "6", "10", "20", "30"])
    ax.minorticks_off()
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
    plot(compute(), "short_waves.png")
