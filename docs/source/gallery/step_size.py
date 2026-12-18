"""The step size of a finite difference: truncation against round-off.

The derivative of exp at x = 1 is computed with finite differences for
steps from 1e-14 to 1: large steps suffer from the truncation error of the
stencil, small steps from the round-off error of the function values,
divided by the step. Between them lies the best step, and findiff's default
step is close to it. Ridders' extrapolation and the complex step get past
this limit. The second panel compares the error estimates of `derivative`
with the actual errors for several functions and points.
"""

import numpy as np

from findiff import derivative

METHODS = {
    "central, acc=2": {"acc": 2},
    "central, acc=4": {"acc": 4},
    "central, acc=6": {"acc": 6},
    "forward, acc=2": {"method": "forward"},
    "complex step": {"method": "complex"},
}

# functions, their derivatives, and points to test the error estimates
TESTS = [
    (np.exp, np.exp, [-2.0, 0.0, 1.0, 5.0]),
    (np.sin, np.cos, [0.3, 1.0, 2.0, 10.0]),
    (np.log, lambda x: 1 / x, [0.1, 1.0, 50.0]),
    (np.arctan, lambda x: 1 / (1 + x**2), [-3.0, 0.5, 20.0]),
    (np.sqrt, lambda x: 0.5 / np.sqrt(x), [0.01, 2.0, 1e4]),
    (lambda x: x**7, lambda x: 7 * x**6, [0.5, 3.0]),
]


def errors_against_step(steps=None, x=1.0):
    """The relative error of the derivative of exp for each method and step,
    and the default step with its error."""
    if steps is None:
        steps = np.logspace(-14, 0, 57)
    exact = np.exp(x)
    curves = {}
    for name, options in METHODS.items():
        errors = [
            abs(derivative(np.exp, x, step=h, **options).value - exact) / exact
            for h in steps
        ]
        default = derivative(np.exp, x, **options)
        curves[name] = (
            np.array(errors),
            default.step,
            abs(default.value - exact) / exact,
        )
    ridders = derivative(np.exp, x, richardson=True)
    return steps, curves, abs(ridders.value - exact) / exact


def estimates():
    """The actual and the estimated error, relative to the derivative, for
    the default step and for Ridders' method."""
    result = {"default": [], "richardson": []}
    for f, df, points in TESTS:
        for x in points:
            exact = abs(df(x))
            for name, options in (
                ("default", {}),
                ("richardson", {"richardson": True}),
            ):
                r = derivative(f, x, **options)
                result[name].append((abs(r.value - df(x)) / exact, r.error / exact))
    return {name: np.array(values) for name, values in result.items()}


def compute(**sizes):
    return errors_against_step(**sizes.get("steps", {})), estimates()


def plot(result, path):
    import matplotlib.pyplot as plt

    (steps, curves, ridders), measured = result

    def style(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=110)
    floor = 1e-17

    ax = axes[0]
    colors = ["#9cc5f2", "#257de0", "#0a3d91", "#f47230", "#8c8c8c"]
    for (name, (errors, step, error)), color in zip(curves.items(), colors):
        ax.loglog(
            steps, np.maximum(errors, floor), color=color, linewidth=1.3, label=name
        )
        ax.loglog(
            step,
            max(error, floor),
            "o",
            color=color,
            markersize=6,
            markeredgecolor="white",
        )
    ax.axhline(max(ridders, floor), color="#191919", linestyle="--", linewidth=1)
    ax.text(
        1e-14,
        max(ridders, floor) * 2,
        "Ridders' extrapolation",
        fontsize=8.5,
        color="#191919",
    )
    ax.set_ylim(floor / 2, 10)
    ax.set_title(
        "relative error of exp'(1); dots: default steps", fontsize=10.5, color="#191919"
    )
    ax.set_xlabel("step h", color="#666666")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)

    ax = axes[1]
    for (name, values), color in zip(measured.items(), ("#257de0", "#f47230")):
        actual = np.maximum(values[:, 0], floor)
        estimated = np.maximum(values[:, 1], floor)
        ax.loglog(
            estimated, actual, "o", color=color, markersize=4.5, alpha=0.8, label=name
        )
    line = np.array([floor, 1e-5])
    ax.loglog(line, line, color="#8c8c8c", linewidth=0.8)
    ax.text(
        3e-6,
        1.2e-6,
        "actual = estimated",
        fontsize=8,
        color="#8c8c8c",
        ha="right",
        rotation=35,
    )
    ax.set_title("error estimates of derivative()", fontsize=10.5, color="#191919")
    ax.set_xlabel("estimated relative error", color="#666666")
    ax.set_ylabel("actual relative error", color="#666666")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "step_size.png")
