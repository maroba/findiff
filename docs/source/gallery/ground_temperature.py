"""The daily temperature wave in the ground.

The surface of the ground warms up by day and cools down at night. Below the
surface, the temperature solves the heat equation u_t = D u_zz. The daily
cycle enters the ground as a damped wave: the deeper, the smaller the
swing and the later the peak. The surface temperature is a boundary value
that depends on time.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, TimeDependentPDE

DIFFUSIVITY = 5e-7  # m^2/s, a typical value for moist soil
DAY = 24 * 3600.0  # s
OMEGA = 2 * np.pi / DAY
MEAN = 15.0  # mean temperature, °C
SWING = 10.0  # amplitude of the daily cycle at the surface, °C
PEAK = 14 * 3600.0  # the surface is warmest at 2 pm


def surface(t):
    return MEAN + SWING * np.cos(OMEGA * (t - PEAK))


def exact(z, t):
    """The periodic solution, which the ground settles into after a few days."""
    depth = np.sqrt(2 * DIFFUSIVITY / OMEGA)  # damping depth
    return MEAN + SWING * np.exp(-z / depth) * np.cos(OMEGA * (t - PEAK) - z / depth)


def compute(days=10, steps_per_day=96):
    """Returns the depths, the times and the temperatures of the last day."""
    z = np.linspace(0, 1, 101)  # depth in m
    dz = z[1] - z[0]

    bc = BoundaryConditions(z.shape)
    bc[0] = surface  # the surface temperature, a function of time
    bc[-1] = MEAN  # the daily cycle does not reach a depth of 1 m

    t = np.linspace(0, days * DAY, days * steps_per_day + 1)
    start = np.full(z.shape, MEAN)  # the ground starts at the mean temperature
    pde = TimeDependentPDE(DIFFUSIVITY * Diff(0, dz) ** 2, start, bc, t)
    solution = pde.solve(method="crank-nicolson", store_every=1)

    last_day = solution.t >= (days - 1) * DAY
    return z, solution.t[last_day], solution.u[last_day]


def plot(result, path):
    import matplotlib.pyplot as plt

    z, t, u = result
    hours = (t - t[0]) / 3600
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 4.4), dpi=110, width_ratios=(2, 3)
    )

    # profiles every three hours and the envelope of the exact solution
    envelope = SWING * np.exp(-z / np.sqrt(2 * DIFFUSIVITY / OMEGA))
    for k in range(0, len(t) - 1, len(t) // 8):
        left.plot(u[k], z, color="#257de0", linewidth=1, alpha=0.7)
    left.plot(MEAN + envelope, z, color="#191919", linewidth=1, linestyle="--")
    left.plot(MEAN - envelope, z, color="#191919", linewidth=1, linestyle="--")
    left.set_ylim(0.6, 0)
    left.set_xlabel("temperature (°C)", color="#666666")
    left.set_ylabel("depth (m)", color="#666666")
    left.set_title("profiles every 3 hours", fontsize=10, color="#191919")

    # the temperature over the day at four depths
    for depth, color in zip((0, 0.1, 0.2, 0.3), colors):
        k = int(np.argmin(np.abs(z - depth)))
        right.plot(hours, exact(z[k], t), color="#191919", linewidth=0.8)
        right.plot(
            hours[::4],
            u[::4, k],
            "o",
            color=color,
            markersize=4,
            label=f"{100 * z[k]:.0f} cm",
        )
    right.plot([], [], color="#191919", linewidth=0.8, label="exact")
    right.set_xlim(0, 24)
    right.set_xticks(range(0, 25, 6))
    right.set_xlabel("time of day (h)", color="#666666")
    right.set_ylabel("temperature (°C)", color="#666666")
    right.set_title("at four depths", fontsize=10, color="#191919")
    right.legend(frameon=False, fontsize=9, loc="upper center", ncol=5)
    right.set_ylim(4, 28)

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
    plot(compute(), "ground_temperature.png")
