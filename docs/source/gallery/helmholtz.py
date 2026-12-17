"""The Helmholtz decomposition of a flow.

Every smooth flow v is the sum of a curl-free part, the gradient of a
potential phi, and a divergence-free part. The potential solves the Poisson
equation laplace(phi) = div(v). Here the flow is made of a source, a sink
and a vortex, and the decomposition separates them again.
"""

import numpy as np

from findiff import PDE, BoundaryConditions, Curl, Divergence, Gradient, Laplacian

WIDTH = 0.6


def bump(X, Y, x0, y0):
    return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / WIDTH**2)


def parts(X, Y):
    """The exact potentials: a source and a sink, and a vortex."""
    phi = bump(X, Y, -1.2, 0.8) - bump(X, Y, -1.2, -0.8)
    psi = 1.5 * bump(X, Y, 1.2, 0)
    return phi, psi


def exact_flows(X, Y):
    """The curl-free part grad(phi) and the divergence-free part
    (d psi/dy, -d psi/dx), computed by hand."""
    phi, psi = parts(X, Y)
    source = bump(X, Y, -1.2, 0.8)
    sink = bump(X, Y, -1.2, -0.8)
    s = -2 / WIDTH**2
    curl_free = np.array(
        [
            s * ((X + 1.2) * source - (X + 1.2) * sink),
            s * ((Y - 0.8) * source - (Y + 0.8) * sink),
        ]
    )
    divergence_free = np.array([s * (Y - 0) * psi, -s * (X - 1.2) * psi])
    return curl_free, divergence_free


def compute(n=141, acc=4):
    """Returns the grid, the flow, its two parts and their exact values."""
    x = y = np.linspace(-3.5, 3.5, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    curl_free_exact, divergence_free_exact = exact_flows(X, Y)
    flow = curl_free_exact + divergence_free_exact  # the "measured" flow

    # the potential: laplace(phi) = div(v), phi = 0 far away
    divergence = Divergence(h=[h, h], acc=acc)(flow)
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    phi = PDE(Laplacian(h=[h, h], acc=acc), divergence, bc).solve()

    curl_free = Gradient(h=[h, h], acc=acc)(phi)
    divergence_free = flow - curl_free

    return (
        x,
        y,
        flow,
        (curl_free, divergence_free),
        (curl_free_exact, divergence_free_exact),
    )


def plot(result, path):
    import matplotlib.pyplot as plt

    x, y, flow, (curl_free, divergence_free), _ = result
    h = x[1] - x[0]
    titles = ["the flow", "curl-free part", "divergence-free part"]
    fields = [flow, curl_free, divergence_free]
    divergence = Divergence(h=[h, h], acc=4)(flow)
    vorticity = Curl(h=[h, h], acc=4)(flow)
    backgrounds = [None, divergence, vorticity]
    limit = max(np.abs(divergence).max(), np.abs(vorticity).max())

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), dpi=110)
    for ax, title, field, background in zip(axes, titles, fields, backgrounds):
        if background is not None:
            ax.imshow(
                background.T,
                origin="lower",
                extent=(x[0], x[-1], y[0], y[-1]),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                interpolation="bilinear",
                alpha=0.6,
            )
        speed = np.hypot(*field)
        # no streamlines where the flow has practically stopped
        still = speed < 0.005 * speed.max()
        ax.streamplot(
            x,
            y,
            np.ma.masked_where(still, field[0]).T,
            np.ma.masked_where(still, field[1]).T,
            color="#191919",
            linewidth=0.3 + 1.5 * speed.T / speed.max(),
            density=1.1,
            arrowsize=0.7,
        )
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_facecolor("#f9f9f9")
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-2.2, 2.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.02, wspace=0.04)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "helmholtz.png")
