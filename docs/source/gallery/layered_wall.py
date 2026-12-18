"""Heat flow through a layered wall: the coefficient at the midpoints.

A house wall of brick, insulation and render separates 20 °C inside from
-10 °C outside. In the steady state the temperature solves (k u')' = 0, where
the thermal conductivity k jumps by a factor of 25 between the layers. The
heat flux -k u' is the same everywhere, so the temperature is piecewise
linear: it falls mostly in the insulation.

DivGrad discretizes (k u')' in conservative form, with k at the midpoints
between the grid points. The way k gets there decides the accuracy: the
arithmetic mean of the neighboring grid values smears out the insulation,
the harmonic mean is better, and the exact mean over each cell, the
harmonic mean of k over the cell, gives the exact temperatures at the grid
points, wherever the layer boundaries are.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, DivGrad

# thickness (m) and thermal conductivity (W/(m K)) of the layers, inside first
LAYERS = [("brick", 0.24, 0.8), ("insulation", 0.12, 0.035), ("render", 0.02, 0.87)]
EDGES = np.concatenate([[0], np.cumsum([d for _, d, _ in LAYERS])])
CONDUCTIVITY = np.array([k for _, _, k in LAYERS])
INSIDE, OUTSIDE = 20.0, -10.0  # °C

# the thermal resistance of the wall and the heat flux through it
RESISTANCE = sum(d / k for _, d, k in LAYERS)
FLUX = (INSIDE - OUTSIDE) / RESISTANCE  # W/m^2


def conductivity(x):
    """The conductivity at the points x."""
    layer = np.searchsorted(EDGES, x, side="right") - 1
    return CONDUCTIVITY[np.clip(layer, 0, len(LAYERS) - 1)]


def resistance(a, b):
    """The integral of 1/k from a to b."""
    lower = np.clip(EDGES[:-1], a, b)
    upper = np.clip(EDGES[1:], a, b)
    return np.sum((upper - lower) / CONDUCTIVITY)


def exact(x):
    return np.array([INSIDE - FLUX * resistance(0, p) for p in x])


def solve(n, average):
    """The temperature on n grid points, with the conductivity carried to the
    midpoints by the given average: "arithmetic", "harmonic" or "cell"."""
    x = np.linspace(0, EDGES[-1], n)
    h = x[1] - x[0]
    if average == "cell":
        # the mean over each cell between two grid points, one array per axis
        midpoints = np.array([h / resistance(a, b) for a, b in zip(x, x[1:])])
        div_grad = DivGrad([midpoints], h=h)
    else:
        div_grad = DivGrad(conductivity(x), h=h, average=average)

    bc = BoundaryConditions(x.shape)
    bc[0] = INSIDE
    bc[-1] = OUTSIDE
    return x, PDE(div_grad, np.zeros(n), bc).solve()


AVERAGES = ("arithmetic", "harmonic", "cell")


def compute(coarse=20, sizes=(20, 40, 80, 160, 320, 640)):
    """Returns the solutions on the coarse grid and the largest errors of the
    temperature for each average and number of grid points."""
    profiles = {average: solve(coarse, average) for average in AVERAGES}
    errors = {
        average: [
            np.abs(u - exact(x)).max()
            for x, u in map(solve, sizes, [average] * len(sizes))
        ]
        for average in AVERAGES
    }
    return profiles, np.array(sizes), errors


def plot(result, path):
    import matplotlib.pyplot as plt

    profiles, sizes, errors = result
    colors = {"arithmetic": "#f47230", "harmonic": "#257de0", "cell": "#00b894"}
    labels = {
        "arithmetic": "arithmetic mean",
        "harmonic": "harmonic mean",
        "cell": "mean over the cell",
    }
    markers = {"arithmetic": "s", "harmonic": "o", "cell": "x"}

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), dpi=110)

    x = np.linspace(0, EDGES[-1], 400)
    for (name, _, _), a, b, shade in zip(
        LAYERS, EDGES, EDGES[1:], ("#f3e3d8", "#fdf6d8", "#ececec")
    ):
        left.axvspan(100 * a, 100 * b, color=shade, linewidth=0)
        left.text(
            100 * (a + b) / 2,
            21,
            name,
            ha="center",
            va="bottom",
            fontsize=7,
            color="#666666",
        )
    left.plot(100 * x, exact(x), color="#191919", linewidth=1, label="exact")
    for average in AVERAGES:
        xs, u = profiles[average]
        left.plot(
            100 * xs,
            u,
            markers[average],
            color=colors[average],
            markersize=5,
            fillstyle="none" if average != "cell" else "full",
            label=labels[average],
        )
    left.set_xlim(0, 100 * EDGES[-1])
    left.set_ylim(-12, 24)
    left.set_xlabel("depth in the wall (cm)", color="#666666")
    left.set_ylabel("temperature (°C)", color="#666666")
    left.set_title(
        f"{len(profiles['cell'][0])} grid points", fontsize=10, color="#191919"
    )
    left.legend(frameon=False, fontsize=8, loc="lower left")

    for average in AVERAGES:
        right.loglog(
            sizes,
            np.maximum(errors[average], 1e-16),
            markers[average] + "-",
            color=colors[average],
            markersize=5,
            fillstyle="none" if average != "cell" else "full",
            label=labels[average],
        )
    right.set_xticks(sizes, [str(n) for n in sizes])
    right.minorticks_off()
    right.set_xlabel("grid points", color="#666666")
    right.set_ylabel("largest error (°C)", color="#666666")
    right.set_title("error of the temperature", fontsize=10, color="#191919")
    right.legend(frameon=False, fontsize=8, loc="center right")
    right.set_ylim(1e-15, 1e2)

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
    plot(compute(), "layered_wall.png")
