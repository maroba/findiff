"""The curvature of a surface.

The Gaussian curvature of a surface z = f(x, y) follows from the first and
second partial derivatives of f. It is positive on hills and in hollows and
negative on saddles.
"""

import numpy as np

from findiff import Diff


def egg_carton(x, y):
    return np.sin(x) * np.sin(y)


def compute(surface=egg_carton, extent=2 * np.pi, n=121):
    """Returns the grid, the heights and the Gaussian and mean curvature."""
    x = y = np.linspace(-extent / 2, extent / 2, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = surface(X, Y)

    d_dx, d_dy = Diff(0, h, acc=4), Diff(1, h, acc=4)
    fx, fy = d_dx(f), d_dy(f)
    fxx, fyy, fxy = (d_dx**2)(f), (d_dy**2)(f), (d_dx * d_dy)(f)

    metric = 1 + fx**2 + fy**2
    gaussian = (fxx * fyy - fxy**2) / metric**2
    mean = ((1 + fy**2) * fxx - 2 * fx * fy * fxy + (1 + fx**2) * fyy) / (
        2 * metric**1.5
    )
    return X, Y, f, gaussian, mean


def plot(result, path):
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    X, Y, f, gaussian, _ = result
    limit = np.abs(gaussian).max()
    norm = Normalize(-limit, limit)

    fig = plt.figure(figsize=(7, 4.2), dpi=110)
    ax = fig.add_axes([-0.12, -0.3, 1.05, 1.6], projection="3d")
    ax.plot_surface(
        X,
        Y,
        f,
        facecolors=cm.RdBu_r(norm(gaussian)),
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    ax.set_box_aspect((1, 1, 0.32))
    ax.view_init(elev=32, azim=-60)
    ax.set_axis_off()
    colorbar = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap="RdBu_r"),
        cax=fig.add_axes([0.86, 0.25, 0.02, 0.5]),
    )
    colorbar.set_label("Gaussian curvature", color="#666666")
    colorbar.ax.tick_params(colors="#666666", labelsize=9)
    colorbar.outline.set_visible(False)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "curvature.png")
