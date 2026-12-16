"""Peaks, pits and passes: the critical points of a landscape.

Where the gradient vanishes, a landscape has a summit, a hollow or a pass.
The second derivatives tell which one it is. All derivatives are taken from
the heights on a grid.
"""

import numpy as np

from findiff import Diff, Gradient


def landscape(x, y):
    return (
        3 * (1 - x) ** 2 * np.exp(-(x**2) - (y + 1) ** 2)
        - 10 * (x / 5 - x**3 - y**5) * np.exp(-(x**2) - y**2)
        - np.exp(-((x + 1) ** 2) - y**2) / 3
    )


def compute(n=241):
    """Returns the grid, the heights and the critical points as a list of
    (x, y, kind) with kind 'summit', 'hollow' or 'pass'."""
    x = y = np.linspace(-3, 3, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = landscape(X, Y)

    fx, fy = Gradient(h=[h, h], acc=4)(f)
    d_dx, d_dy = Diff(0, h, acc=4), Diff(1, h, acc=4)
    fxx, fyy, fxy = (d_dx**2)(f), (d_dy**2)(f), (d_dx * d_dy)(f)

    # candidates: grid points where the slope is smaller than at all neighbors
    steepness = np.hypot(fx, fy)
    inner = steepness[1:-1, 1:-1]
    smallest = np.ones_like(inner, dtype=bool)
    for i in (0, 1, 2):
        for j in (0, 1, 2):
            if (i, j) != (1, 1):
                smallest &= inner <= steepness[i : i + n - 2, j : j + n - 2]
    candidates = np.argwhere(smallest) + 1

    points = []
    for i, j in candidates:
        hessian = np.array([[fxx[i, j], fxy[i, j]], [fxy[i, j], fyy[i, j]]])
        # one Newton step from the grid point to the critical point
        step = np.linalg.solve(hessian, [fx[i, j], fy[i, j]])
        if np.abs(step).max() > h:
            continue  # the slope is small here, but it does not vanish nearby
        if np.linalg.det(hessian) < 0:
            kind = "pass"
        else:
            kind = "hollow" if fxx[i, j] > 0 else "summit"
        points.append((x[i] - step[0], y[j] - step[1], kind))
    return x, y, f, points


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, f, points = result
    markers = {"summit": "^", "hollow": "v", "pass": "X"}
    colors = {"summit": "#f47230", "hollow": "#257de0", "pass": "#191919"}

    fig, ax = plt.subplots(figsize=(6.2, 5), dpi=110)
    limit = np.abs(f).max()
    ax.contourf(
        x, y, f.T, levels=np.linspace(-limit, limit, 25), cmap="RdBu_r", alpha=0.85
    )
    ax.contour(
        x, y, f.T, levels=np.linspace(-limit, limit, 25), colors="white", linewidths=0.4
    )
    for kind in markers:
        px = [p[0] for p in points if p[2] == kind]
        py = [p[1] for p in points if p[2] == kind]
        ax.plot(
            px,
            py,
            markers[kind],
            color=colors[kind],
            markersize=10,
            markeredgecolor="white",
            linestyle="none",
            label=kind,
        )
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_axis_off()
    ax.legend(
        frameon=False,
        fontsize=10,
        labelcolor="#191919",
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "critical_points.png")
