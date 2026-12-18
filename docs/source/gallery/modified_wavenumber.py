"""The modified wavenumber: how finite differences see a wave.

A finite difference scheme applied to the wave exp(ikx) returns the wave
times i k_eff, where the modified wavenumber k_eff depends on the scheme.
An exact derivative has k_eff = k. Long waves are differentiated almost
exactly, short waves come out too slow. The curves follow from the
coefficients of the schemes alone; findiff.analysis.modified_wavenumber
computes them for any derivative.
"""

import numpy as np

from findiff import Diff
from findiff.analysis import modified_wavenumber

EXPLICIT = (2, 4, 6, 8, 10)
OPTIMIZED = {"optimized=7, acc=4": {"optimized": 7, "acc": 4}}
COMPACT = {
    "compact=3, acc=6": {"compact": 3, "acc": 6},
    "compact=5, spectral": {"compact": 5, "acc": 4, "spectral": True},
}


def points_per_wavelength(w, modified, tolerance=0.01):
    """The fewest grid points per wavelength with a relative error below tolerance."""
    bad = np.nonzero(np.abs(modified - w) > tolerance * w)[0]
    largest = w[bad[0]] if len(bad) else np.pi
    return 2 * np.pi / largest


def compute(samples=2001):
    """Returns the scaled wavenumbers w = k h, the modified wavenumbers
    and the points per wavelength each scheme needs for 1 % accuracy."""
    w = np.linspace(1e-4, np.pi, samples)
    schemes = {f"explicit, acc={acc}": Diff(0, 1.0, acc=acc) for acc in EXPLICIT}
    for name, options in {**OPTIMIZED, **COMPACT}.items():
        schemes[name] = Diff(0, 1.0, **options)
    # centered schemes do not damp, so the modified wavenumber is real
    modified = {name: modified_wavenumber(d, w).real for name, d in schemes.items()}

    needed = {name: points_per_wavelength(w, k) for name, k in modified.items()}
    return w, modified, needed


def plot(result, path):
    import matplotlib.pyplot as plt

    w, modified, needed = result
    colors = [
        "#c2c2c2",
        "#9ec5f0",
        "#257de0",
        "#1b5aa3",
        "#0f3466",
        "#c58f00",
        "#f47230",
        "#00b894",
    ]

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=110)
    ax.plot(w, w, color="#191919", linewidth=1, linestyle=(0, (4, 3)), label="exact")
    for color, (name, k) in zip(colors, modified.items()):
        ax.plot(
            w,
            k,
            color=color,
            linewidth=2,
            label=f"{name}: {needed[name]:.1f} points",
        )
    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, np.pi)
    ticks = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_yticks(ticks)
    ax.set_yticklabels(["0", "π/4", "π/2", "3π/4", "π"])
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
    plot(compute(), "modified_wavenumber.png")
