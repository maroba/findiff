"""Creates the figure at the top of the README: a function on a grid and
some of its derivatives.

    python docs/source/scripts/make_readme_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from findiff import Diff

TARGET = Path(__file__).resolve().parents[2] / "assets" / "derivatives.png"


def derivatives():
    """Returns the panels of the figure as (formula, code, values)."""
    x = y = np.linspace(-3, 3, 200)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(2 * X) * np.cos(Y) * np.exp(-(X**2 + Y**2) / 4)

    d_dx = Diff(0, dx)
    d_dy = Diff(1, dy)

    return [
        (r"$f$", "f", f),
        (r"$\partial f/\partial x$", "d_dx(f)", d_dx(f)),
        (
            r"$\partial^2 f/\partial x\,\partial y$",
            "(d_dx * d_dy)(f)",
            (d_dx * d_dy)(f),
        ),
        (
            r"$\partial^2 f/\partial x^2 + \partial^2 f/\partial y^2$",
            "(d_dx**2 + d_dy**2)(f)",
            (d_dx**2 + d_dy**2)(f),
        ),
    ]


def make_figure(path=TARGET):
    panels = derivatives()
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.3), dpi=100)
    for ax, (formula, code, values) in zip(axes, panels):
        limit = np.abs(values).max()
        ax.imshow(
            values.T,
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="bilinear",
        )
        ax.set_axis_off()
        ax.set_title(formula, fontsize=16, color="#1f2328", pad=10)
        ax.text(
            0.5,
            -0.06,
            code,
            transform=ax.transAxes,
            ha="center",
            va="top",
            family="monospace",
            fontsize=11.5,
            color="#59636e",
        )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.13, wspace=0.06)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
