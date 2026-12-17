"""The Poisson equation in a curved domain on a square grid.

The domain is a flower with five petals. Its boundary does not pass through
the grid points. Setting the boundary values at the grid points outside
the domain ("steps") is only of first order; using the points where the
grid lines cross the boundary (Shortley-Weller) is of second order.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, EmbeddedDomain, Laplacian


def flower(X, Y):
    """The level set: negative inside the flower."""
    return np.hypot(X, Y) - (0.8 + 0.15 * np.cos(5 * np.arctan2(Y, X)))


def exact(X, Y):
    return np.exp(X) * np.sin(2 * Y) + X * Y**2


def source(X, Y):
    """The Laplacian of the exact solution."""
    return -3 * np.exp(X) * np.sin(2 * Y) + 2 * X


def embedded(n):
    """Shortley-Weller: the boundary values at the crossings."""
    x = y = np.linspace(-1.1, 1.1, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    domain = EmbeddedDomain([x, y], flower, boundary=exact)
    u = domain.solve(domain.laplacian(), source(X, Y))
    return X, Y, u


def nearby_boundary_values(X, Y):
    """The boundary values where the ray from the center through (X, Y)
    meets the boundary: the boundary values are only known there."""
    angle = np.arctan2(Y, X)
    radius = 0.8 + 0.15 * np.cos(5 * angle)
    return exact(radius * np.cos(angle), radius * np.sin(angle))


def steps(n):
    """The boundary values at all grid points outside the domain."""
    x = y = np.linspace(-1.1, 1.1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    outside = flower(X, Y) >= 0
    bc = BoundaryConditions((n, n))
    bc[outside] = nearby_boundary_values(X, Y)[outside]
    u = PDE(Laplacian(h=[h, h]), source(X, Y), bc).solve()
    return X, Y, np.where(outside, np.nan, u)


def compute(sizes=(23, 45, 89, 177)):
    errors = {"steps": [], "Shortley-Weller": []}
    for n in sizes:
        for name, method in (("steps", steps), ("Shortley-Weller", embedded)):
            X, Y, u = method(n)
            errors[name].append(np.nanmax(np.abs(u - exact(X, Y))))
    X, Y, u = embedded(45)
    return np.array(sizes), errors, X, Y, u


def plot(result, path):
    import matplotlib.pyplot as plt

    sizes, errors, X, Y, u = result
    fig, axes = plt.subplots(
        1, 2, figsize=(9.5, 3.9), dpi=110, gridspec_kw={"width_ratios": [1, 1.15]}
    )
    ax = axes[0]
    ax.scatter(X, Y, s=1.5, color="#d0d0d0")
    ax.scatter(X, Y, c=u, s=9, cmap="viridis")
    angle = np.linspace(0, 2 * np.pi, 400)
    radius = 0.8 + 0.15 * np.cos(5 * angle)
    ax.plot(radius * np.cos(angle), radius * np.sin(angle), color="#191919", lw=1)
    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")
    ax.set_title("solution on 45 × 45 points", fontsize=10, color="#191919")

    ax = axes[1]
    h = 2.2 / (sizes - 1)
    colors = {"steps": "#8c8c8c", "Shortley-Weller": "#0a3d91"}
    for name, e in errors.items():
        ax.loglog(h, e, "o-", color=colors[name], lw=2, markersize=4, label=name)
    ax.loglog(h, errors["steps"][0] * (h / h[0]), ":", color="#c2c2c2", label="h, h²")
    ax.loglog(h, errors["Shortley-Weller"][0] * (h / h[0]) ** 2, ":", color="#c2c2c2")
    ax.set_xticks(h)
    ax.set_xticklabels([f"{spacing:g}" for spacing in h])
    ax.minorticks_off()
    ax.set_xlabel("grid spacing h", color="#666666")
    ax.set_title("largest error", fontsize=10, color="#191919")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "embedded_boundary.png")
