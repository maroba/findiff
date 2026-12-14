"""A quantum particle tunnels through a barrier.

Solves the time-dependent Schroedinger equation

    i psi_t = -1/2 psi_xx + V(x) psi

for a wave packet that hits a potential barrier higher than its energy.
Classically the particle would be reflected; here a part of the wave gets
through.
"""

import numpy as np

from findiff import BoundaryConditions, Diff, Identity, TimeDependentPDE

MOMENTUM = 5.0  # the energy of the particle is MOMENTUM**2 / 2 = 12.5
BARRIER_HEIGHT = 14.0
BARRIER_WIDTH = 0.4


def simulate(frames=60):
    """Returns the grid x, the potential and the wave function at `frames` times."""
    x = np.linspace(-20, 20, 2001)
    dx = x[1] - x[0]
    potential = np.where(np.abs(x) < BARRIER_WIDTH / 2, BARRIER_HEIGHT, 0.0)

    # a Gaussian wave packet that moves to the right
    psi0 = np.exp(-((x + 7) ** 2) / 4 + 1j * MOMENTUM * x)
    psi0 /= np.sqrt(np.sum(np.abs(psi0) ** 2) * dx)

    hamiltonian = -0.5 * Diff(0, dx) ** 2 + potential * Identity()
    bc = BoundaryConditions(x.shape)
    bc.set_boundary(0)

    t = np.linspace(0, 3, 601)
    pde = TimeDependentPDE(-1j * hamiltonian, psi0, bc, t)
    solution = pde.solve(method="crank-nicolson", store_every=len(t) // frames)
    return x, potential, solution.u


def animate(x, potential, psi, path):
    """Writes the animation of the probability density."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    density = np.abs(psi) ** 2
    fig, ax = plt.subplots(figsize=(6, 3), dpi=80)
    ax.fill_between(x, potential > 0, color="0.75", label="barrier", step="mid")
    (line,) = ax.plot(x, density[0], color="C0", label=r"$|\psi|^2$")
    ax.set(xlim=(-15, 15), ylim=(0, 1), xlabel="x", yticks=[])
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    def update(frame):
        line.set_ydata(density[frame])
        return (line,)

    animation = FuncAnimation(fig, update, frames=len(psi), interval=80)
    animation.save(path, writer="pillow")
    plt.close(fig)


if __name__ == "__main__":
    animate(*simulate(), "tunneling.gif")
