import matplotlib.pyplot as plt
import numpy as np

from findiff import CompactScheme, Diff


def get_started_plot_1():
    x = np.linspace(-np.pi, np.pi, 31)
    dx = x[1] - x[0]
    f = np.sin(x)
    d_dx = Diff(0, dx)
    df_dx = d_dx(f)

    fine = np.linspace(-np.pi, np.pi, 300)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
    ax.plot(fine, np.sin(fine), color="#257de0", linewidth=1.5)
    ax.plot(fine, np.cos(fine), color="#f47230", linewidth=1.5)
    ax.plot(x, f, "o", color="#257de0", markersize=5, label="f = sin(x) on the grid")
    ax.plot(x, df_dx, "o", color="#f47230", markersize=5, label="d_dx(f), computed")
    ax.set_xlabel("x", color="#666666")
    ax.legend(frameon=False, fontsize=9, labelcolor="#191919", loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("get_started_plot_1.png", facecolor="white")
    plt.close(fig)


def compact_modified_wavenumber():
    """Modified wavenumber of explicit, maximal-order compact and spectral schemes."""
    w = np.linspace(0, np.pi, 400)
    schemes = [
        ("explicit, 7 points (6th order)", CompactScheme._solve_jointly(1, 0, 3)),
        ("compact=5, 7 points (10th order)", CompactScheme._solve_jointly(1, 2, 3)),
        (
            "compact=5, 7 points, spectral (4th order)",
            CompactScheme.spectral(1, 5, 7, acc=4),
        ),
    ]

    plt.figure(figsize=(6, 4.5))
    plt.plot(w, w, "k--", label="exact")
    for label, scheme in schemes:
        plt.plot(w, scheme.modified_wavenumber(w), label=label)
    plt.xlabel("wavenumber $w = kh$")
    plt.ylabel("modified wavenumber $w'$")
    plt.xlim(0, np.pi)
    plt.ylim(0, np.pi)
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig("../images/compact_modified_wavenumber.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    get_started_plot_1()
    compact_modified_wavenumber()
