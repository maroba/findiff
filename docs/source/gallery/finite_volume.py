"""Finite volumes: heat conduction in a plate with a copper layer.

A square plate is heated in a small square and cooled on its left edge,
where the temperature is held at 0; the other edges are insulated. A thin
layer of copper, which conducts heat 100 times better than the plate, runs
across it. The temperature solves div(a grad u) = -q in the cells of a
cell-centered grid, with the conditions on the faces of the boundary cells.

The heat generated in the plate leaves it through the cooled edge, and the
discrete equation keeps this balance to rounding errors on every grid. With
the harmonic average of the conductivity on the faces, the temperatures
converge with order 2, with the arithmetic average only with order 1, since
the faces at the copper layer then conduct as if they were half copper.
"""

import numpy as np

from findiff import PDE, CellBoundaryConditions, DivGrad

CONDUCTIVITY = 100.0  # of the copper layer, relative to the plate


def problem(n):
    """The cell centers, conductivity and heat source on n x n cells."""
    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    a = np.where((Y > 0.5) & (Y < 0.625), CONDUCTIVITY, 1.0)
    q = np.where((X > 0.625) & (X < 0.875) & (Y > 0.125) & (Y < 0.375), 1.0, 0.0)
    return h, x, a, q


def solve(n, average="harmonic"):
    """The temperature in the cells, and the heat flux through the cooled
    edge, per cell along it."""
    h, x, a, q = problem(n)
    bc = CellBoundaryConditions((n, n))
    bc.dirichlet(0, 0, 0.0)  # cooled to 0 on the left face
    bc.neumann(0, -1, 0.0)  # insulated elsewhere
    bc.neumann(1, 0, 0.0)
    bc.neumann(1, -1, 0.0)
    L = DivGrad(a, h=[h, h], location="cells", average=average)
    u = PDE(L, -q, bc).solve()
    # the flux a (u_0 - 0) / (h/2) through the left face, as the scheme has it
    outflow = a[0] * u[0] / (h / 2) * h
    return u, outflow


def balance(sizes=(16, 32, 64, 128, 256)):
    """The heat generated in the plate, and the heat leaving it."""
    result = []
    for n in sizes:
        h, _, _, q = problem(n)
        _, outflow = solve(n)
        result.append((n, q.sum() * h**2, outflow.sum()))
    return result


def convergence(sizes=(16, 32, 64, 128, 256), reference=512):
    """The error of the mean temperature for both averages, against a
    Richardson extrapolation of the two finest harmonic solutions."""
    finest = solve(reference)[0].mean()
    finer = solve(reference // 2)[0].mean()
    exact = (4 * finest - finer) / 3
    errors = {}
    for average in ("harmonic", "arithmetic"):
        errors[average] = np.array(
            [abs(solve(n, average)[0].mean() - exact) for n in sizes]
        )
    return np.array(sizes), errors


def compute(n=128, **sizes):
    h, x, a, q = problem(n)
    u, outflow = solve(n)
    # the heat flux -a grad u at the cell centers, for the stream lines
    gx, gy = np.gradient(u, h)
    return (
        (x, u, -a * gx, -a * gy, outflow / h),
        balance(**sizes.get("balance", {})),
        convergence(**sizes.get("convergence", {})),
    )


def plot(result, path):
    import matplotlib.pyplot as plt

    (x, u, fx, fy, outflow), _, (sizes, errors) = result

    def style(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4), dpi=110, gridspec_kw={"width_ratios": [1.15, 1, 1]}
    )

    ax = axes[0]
    image = ax.imshow(
        u.T,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap="inferno",
        interpolation="bilinear",
    )
    ax.streamplot(
        x, x, fx.T, fy.T, color="white", linewidth=0.7, density=0.8, arrowsize=0.7
    )
    for y in (0.5, 0.625):
        ax.axhline(y, color="#5ea3ea", linewidth=1)
    ax.add_patch(
        plt.Rectangle((0.625, 0.125), 0.25, 0.25, fill=False, ec="#f9b98f", lw=1)
    )
    ax.text(
        0.98, 0.5625, "copper", color="#9cc5f2", fontsize=8.5, ha="right", va="center"
    )
    ax.text(0.75, 0.39, "heated", color="#f9b98f", fontsize=8.5, ha="center")
    ax.text(
        -0.03,
        0.5,
        "cooled, u = 0",
        rotation=90,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color="#666666",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.tick_params(colors="#666666", labelsize=8)
    colorbar.outline.set_edgecolor("#c2c2c2")
    ax.set_title("temperature and heat flux", fontsize=10.5, color="#191919")

    ax = axes[1]
    ax.plot(x, outflow, color="#257de0")
    ax.fill_between(x, outflow, color="#9cc5f2", alpha=0.4)
    ax.axvspan(0.5, 0.625, color="#e7e7e7", zorder=0)
    ax.set_title("heat flux out of the cooled edge", fontsize=10.5, color="#191919")
    ax.set_xlabel("y", color="#666666")
    style(ax)

    ax = axes[2]
    colors = {"harmonic": "#257de0", "arithmetic": "#8c8c8c"}
    for average, error in errors.items():
        ax.loglog(
            sizes, error, "o-", color=colors[average], markersize=4, label=average
        )
    for order, start, error in (
        (1, sizes[0], errors["arithmetic"][0]),
        (2, sizes[0], errors["harmonic"][0]),
    ):
        guide = error * 0.5 * (sizes / start) ** -order
        ax.loglog(sizes, guide, ":", color="#c2c2c2")
        ax.text(
            sizes[-1],
            guide[-1],
            f" order {order}",
            fontsize=8,
            color="#8c8c8c",
            va="center",
        )
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_title("error of the mean temperature", fontsize=10.5, color="#191919")
    ax.set_xlabel("cells per side", color="#666666")
    ax.legend(frameon=False, fontsize=8.5, title="average", title_fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "finite_volume.png")
