"""Newton's law of gravitation from the orbit of a planet.

The positions of a planet on its ellipse are given at equidistant times.
The second derivative with respect to time is the acceleration. It points
to the sun, and its size falls with the square of the distance.
"""

import numpy as np

from findiff import Diff

ECCENTRICITY = 0.6


def orbit(n):
    """Positions on a Kepler ellipse (semi-major axis 1, period 2 pi) at n
    equidistant times. The sun is at the origin."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    anomaly = t.copy()
    for _ in range(50):  # Newton's method for Kepler's equation
        anomaly -= (anomaly - ECCENTRICITY * np.sin(anomaly) - t) / (
            1 - ECCENTRICITY * np.cos(anomaly)
        )
    x = np.cos(anomaly) - ECCENTRICITY
    y = np.sqrt(1 - ECCENTRICITY**2) * np.sin(anomaly)
    return t, np.array([x, y])


def compute(n=400):
    """Returns the positions and the accelerations of the planet."""
    t, position = orbit(n)

    # the motion repeats after one period, so the time axis is periodic
    d2_dt2 = Diff(1, t[1] - t[0], acc=6, periodic=True) ** 2
    acceleration = d2_dt2(position)

    return position, acceleration


def plot(result, path):
    import matplotlib.pyplot as plt

    position, acceleration = result
    distance = np.hypot(*position)
    size = np.hypot(*acceleration)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), dpi=110)

    left.plot(*position, color="#257de0", linewidth=2)
    some = slice(None, None, len(distance) // 16)
    # the arrows grow with the square root of the acceleration, so that the
    # small ones far away from the sun stay visible
    left.quiver(
        *position[:, some],
        *(acceleration[:, some] / np.sqrt(size[some])),
        color="#f47230",
        angles="xy",
        scale_units="xy",
        scale=4,
        width=0.006,
    )
    left.plot(0, 0, "o", color="#f2a600", markersize=12, markeredgecolor="white")
    left.annotate(
        "sun", (0, 0), xytext=(0, 10), textcoords="offset points", ha="center"
    )
    left.set_aspect("equal")
    left.set_axis_off()
    left.set_title("orbit and acceleration", fontsize=11, color="#191919")

    right.loglog(
        distance, size, "o", color="#f47230", markersize=4, label="from the orbit"
    )
    r = np.array([distance.min(), distance.max()])
    right.loglog(r, 1 / r**2, color="#191919", linewidth=1.2, label="1 / distance²")
    right.set_xticks([0.4, 0.6, 1, 1.6])
    right.set_xticklabels(["0.4", "0.6", "1", "1.6"])
    right.set_yticks([0.5, 1, 2, 4, 6])
    right.set_yticklabels(["0.5", "1", "2", "4", "6"])
    right.minorticks_off()
    right.set_xlabel("distance from the sun", color="#666666")
    right.set_ylabel("acceleration", color="#666666")
    right.legend(frameon=False, fontsize=10, labelcolor="#191919")
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        right.spines[side].set_color("#c2c2c2")
    right.tick_params(colors="#666666", labelsize=9, which="both")
    right.grid(color="#e7e7e7", linewidth=0.8)
    right.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "kepler.png")
