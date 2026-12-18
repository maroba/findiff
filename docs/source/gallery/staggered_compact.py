"""Compact schemes on a staggered grid: derivatives between the points.

On a staggered grid, the derivative is taken halfway between the points
where the function is known, as for the pressure gradient on the faces of
the cells of a flow solver. Explicit and compact schemes both exist there;
their modified wavenumbers show how many points per wavelength they need.
The staggered schemes keep the shortest wave on the grid, which centered
schemes on the points themselves differentiate to zero.
"""

import numpy as np

from findiff import Diff

SCHEMES = {
    "explicit, acc=2": {"acc": 2, "to": "midpoints"},
    "explicit, acc=6": {"acc": 6, "to": "midpoints"},
    "compact=3, acc=4": {"compact": 3, "acc": 4, "to": "midpoints"},
    "compact=3, acc=6": {"compact": 3, "acc": 6, "to": "midpoints"},
    "compact=3, acc=6, on the points": {"compact": 3, "acc": 6},
}


def modified_wavenumbers(options, n=128):
    """k_eff h of a scheme, from its derivative of the waves exp(ikx) on a
    periodic grid with n points, for k h = 2 pi m / n."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    d_dx = Diff(0, h, periodic=True, **options)
    target = x[0] + h / 2 if "to" in options else x[0]
    m = np.arange(1, n // 2 + 1)
    k_eff = [(d_dx(np.exp(1j * k * x))[0] / np.exp(1j * k * target)).imag for k in m]
    return m * h, np.array(k_eff) * h


def points_per_wavelength(w, modified, tolerance=0.01):
    """The fewest grid points per wavelength with a relative error below tolerance."""
    bad = np.nonzero(np.abs(modified - w) > tolerance * w)[0]
    largest = w[bad[0]] if len(bad) else np.pi
    return 2 * np.pi / largest


def compute():
    """Returns the scaled wavenumbers w = k h, the modified wavenumbers of
    each scheme and the points per wavelength it needs for 1 % accuracy."""
    modified = {}
    for name, options in SCHEMES.items():
        w, modified[name] = modified_wavenumbers(options)
    needed = {name: points_per_wavelength(w, k) for name, k in modified.items()}
    return w, modified, needed


def plot(result, path):
    import matplotlib.pyplot as plt

    w, modified, needed = result
    colors = ["#c2c2c2", "#257de0", "#f9a66c", "#f47230", "#00b894"]
    styles = ["-", "-", "-", "-", (0, (5, 2))]

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=110)
    ax.plot(w, w, color="#191919", linewidth=1, linestyle=(0, (4, 3)), label="exact")
    for color, style, (name, k) in zip(colors, styles, modified.items()):
        ax.plot(
            w,
            k,
            color=color,
            linewidth=2,
            linestyle=style,
            label=f"{name}: {needed[name]:.1f} points",
        )
    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, np.pi)
    ticks = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    labels = ["0", "π/4", "π/2", "3π/4", "π"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("k h   (2π / points per wavelength)", color="#666666")
    ax.set_ylabel("modified wavenumber  k_eff h", color="#666666")
    ax.legend(
        frameon=False,
        fontsize=8.5,
        labelcolor="#191919",
        loc="upper left",
        title="points per wavelength for 1 % error",
        title_fontsize=8.5,
    )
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
    plot(compute(), "staggered_compact.png")
