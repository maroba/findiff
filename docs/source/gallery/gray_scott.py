"""Patterns from chemistry: the Gray-Scott reaction-diffusion system.

Two chemicals diffuse in a thin layer and react. The substrate u is fed
from a reservoir, the autocatalyst v turns it into more of itself and decays:

    u_t = D_u (u_xx + u_yy) - u v^2 + F (1 - u)
    v_t = D_v (v_xx + v_yy) + u v^2 - (F + k) v.

Depending on the feed rate F and the decay rate k, a few seeds of v grow
into spots that divide again and again, or into a labyrinth of stripes
(Pearson, 1993). The diffusion is linear and one block operator; the
reaction is a function of the two fields. The grid is periodic.
"""

import numpy as np

from findiff import BlockOperator, Diff, TimeDependentPDE

D_U, D_V = 2e-5, 1e-5  # diffusion constants (Pearson 1993)
SPACING = 2.5 / 128
PATTERNS = {"spots": (0.03, 0.062), "stripes": (0.04, 0.06)}  # feed F, decay k


def initial(n, seed=1):
    """The fields at rest, u = 1 and v = 0, with five square seeds and a
    little noise."""
    rng = np.random.default_rng(seed)
    size = n * SPACING
    x = np.arange(n) * SPACING
    X, Y = np.meshgrid(x, x, indexing="ij")
    u, v = np.ones((n, n)), np.zeros((n, n))
    for cx, cy in rng.uniform(0.2 * size, 0.8 * size, (5, 2)):
        seed_area = (np.abs(X - cx) < 0.06) & (np.abs(Y - cy) < 0.06)
        u[seed_area], v[seed_area] = 0.5, 0.25
    u += 0.02 * rng.standard_normal(u.shape)
    v += 0.02 * rng.standard_normal(v.shape)
    return u, v


def solve(feed, decay, n=96, duration=10000, frames=32):
    """The autocatalyst v at frames + 1 times."""
    h = SPACING
    laplace = Diff(0, h, periodic=True) ** 2 + Diff(1, h, periodic=True) ** 2
    diffusion = BlockOperator([[D_U * laplace, None], [None, D_V * laplace]])

    def reaction(fields):
        u, v = fields
        uvv = u * v * v
        return -uvv + feed * (1 - u), uvv - (feed + decay) * v

    t = np.linspace(0, duration, int(duration) + 1)  # time steps of 1
    pde = TimeDependentPDE(diffusion, initial(n), None, t, explicit=reaction)
    solution = pde.solve("forward-euler", store_every=len(t) // frames)
    return solution.t, solution.u[1]


def simulate(frames=32, n=96, duration=10000):
    """Both patterns, from the same seeds."""
    results = {
        name: solve(feed, decay, n, duration, frames)
        for name, (feed, decay) in PATTERNS.items()
    }
    t = results["spots"][0]
    return t, results["spots"][1], results["stripes"][1]


def animate(t, spots, stripes, path):
    """Writes the animation of the autocatalyst for both patterns."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), dpi=80)
    images = []
    for ax, frames, name in zip(axes, (spots, stripes), PATTERNS):
        feed, decay = PATTERNS[name]
        images.append(
            ax.imshow(
                frames[0].T,
                origin="lower",
                cmap="viridis",
                vmin=0,
                vmax=0.4,
                interpolation="bilinear",
            )
        )
        ax.set_title(f"{name}: F = {feed}, k = {decay}", fontsize=10, color="#191919")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")
    label = fig.text(0.5, 0.03, "", ha="center", fontsize=10, color="#666666")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.1, wspace=0.05)

    def update(frame):
        for image, frames in zip(images, (spots, stripes)):
            image.set_data(frames[frame].T)
        label.set_text(f"t = {t[frame]:.0f}")
        return (*images, label)

    animation = FuncAnimation(fig, update, frames=len(t), interval=120)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "gray_scott.gif")
