"""A thick beam: the Timoshenko beam as a system of two equations.

A beam under a uniform load q bends. The Euler-Bernoulli theory assumes that
cross sections stay perpendicular to the axis of the beam, which holds for
slender beams. In a thick beam, the cross sections also shear, and they
rotate by an angle theta that differs from the slope w' of the deflection w.
The Timoshenko theory has two equations for the two fields,

    kappa G A (w'' - theta') = -q
    E I theta'' + kappa G A (w' - theta) = 0,

which are one block operator. A simply supported beam has w = 0 and no
bending moment, theta' = 0, at both ends.
"""

import numpy as np

from findiff import PDE, BlockOperator, BoundaryConditions, Diff

E = 210e9  # Young's modulus of steel, Pa
G = 81e9  # shear modulus, Pa
KAPPA = 5 / 6  # shear correction factor of a rectangular cross section
LOAD = 1e4  # N/m
LENGTH = 1.0  # m


def section(height, width=0.05):
    """The area and the second moment of area of a rectangular cross section."""
    return width * height, width * height**3 / 12


def exact(x, height):
    """The deflection and the rotation of the simply supported beam."""
    area, inertia = section(height)
    bending = LOAD * x * (LENGTH**3 - 2 * LENGTH * x**2 + x**3) / (24 * E * inertia)
    shear = LOAD * x * (LENGTH - x) / (2 * KAPPA * G * area)
    rotation = LOAD * (LENGTH**3 - 6 * LENGTH * x**2 + 4 * x**3) / (24 * E * inertia)
    return bending + shear, rotation


def euler_bernoulli(x, height):
    """The deflection of the slender beam theory, without shear."""
    _, inertia = section(height)
    return LOAD * x * (LENGTH**3 - 2 * LENGTH * x**2 + x**3) / (24 * E * inertia)


def solve(height, n=101, acc=4):
    """The deflection and the rotation on n grid points."""
    x = np.linspace(0, LENGTH, n)
    h = x[1] - x[0]
    d1 = Diff(0, h, acc=acc)
    d2 = d1**2
    area, inertia = section(height)
    shear = KAPPA * G * area

    beam = BlockOperator(
        [
            [shear * d2, -shear * d1],
            [shear * d1, E * inertia * d2 - shear],
        ]
    )
    bc_w = BoundaryConditions(x.shape)
    bc_w[0] = 0
    bc_w[-1] = 0
    bc_theta = BoundaryConditions(x.shape)
    bc_theta[0] = d1, 0  # no bending moment at the supports
    bc_theta[-1] = d1, 0

    w, theta = PDE(beam, (-LOAD, 0), (bc_w, bc_theta)).solve()
    return x, w, theta


SLENDERNESS = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32])  # length / height


def compute(deep=1 / 3):
    """Returns the solutions for a deep beam and the deflection at midspan,
    relative to the Euler-Bernoulli value, for several slendernesses."""
    profile = solve(deep)
    ratios = []
    for slenderness in SLENDERNESS:
        x, w, _ = solve(LENGTH / slenderness)
        middle = len(x) // 2
        ratios.append(w[middle] / euler_bernoulli(x[middle], LENGTH / slenderness))
    return deep, profile, np.array(ratios)


def plot(result, path):
    import matplotlib.pyplot as plt

    deep, (x, w, theta), ratios = result
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), dpi=110)

    fine = np.linspace(0, LENGTH, 300)
    left.plot(
        fine,
        1e6 * euler_bernoulli(fine, deep),
        color="#f47230",
        linewidth=1.5,
        label="Euler-Bernoulli",
    )
    left.plot(
        fine, 1e6 * exact(fine, deep)[0], color="#191919", linewidth=1, label="exact"
    )
    left.plot(
        x[::5],
        1e6 * w[::5],
        "o",
        color="#257de0",
        markersize=4,
        label="Timoshenko, findiff",
    )
    left.invert_yaxis()
    left.set_xlabel("position along the beam (m)", color="#666666")
    left.set_ylabel("deflection (µm)", color="#666666")
    left.set_title(
        f"beam of length {LENGTH:g} m and height {100 * deep:.0f} cm",
        fontsize=10,
        color="#191919",
    )
    left.legend(frameon=False, fontsize=8, loc="upper center")

    area, inertia = section(1.0)
    s = np.linspace(SLENDERNESS[0], SLENDERNESS[-1], 200)
    right.semilogx(
        s,
        1 + 48 * E * inertia / (5 * KAPPA * G * area * s**2),
        color="#191919",
        linewidth=1,
        label="formula",
    )
    right.semilogx(
        SLENDERNESS, ratios, "o", color="#257de0", markersize=5, label="findiff"
    )
    right.set_xticks(SLENDERNESS, [str(s) for s in SLENDERNESS])
    right.minorticks_off()
    right.set_xlabel("length / height", color="#666666")
    right.set_ylabel("deflection / Euler-Bernoulli", color="#666666")
    right.set_title("deflection at midspan", fontsize=10, color="#191919")
    right.legend(frameon=False, fontsize=8)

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
    plot(compute(), "timoshenko_beam.png")
