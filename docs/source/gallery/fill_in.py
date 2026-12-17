"""Fill-in: why direct solvers get expensive in three dimensions.

To solve a boundary value problem, PDE.solve factorizes the sparse matrix of
the problem into triangular factors L and U. The factors have nonzero
entries where the matrix has none: fill-in. On a 2D grid the fill-in is
moderate, on a 3D grid of the same size it is several times larger. An
incomplete factorization (ILU), the preconditioner of the iterative solvers,
drops small entries and stays sparse.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spilu, splu

from findiff import Laplacian


def system(shape):
    """The matrix of the Laplace equation with Dirichlet conditions on the
    boundary, the matrix that PDE.solve factorizes."""
    h = [1 / (n - 1) for n in shape]
    laplacian = sparse.csr_matrix(Laplacian(h=h).matrix(shape))

    interior = np.zeros(shape, dtype=bool)
    interior[tuple(slice(1, -1) for _ in shape)] = True
    keep = interior.ravel().astype(float)
    # boundary rows: the condition u = value replaces the equation
    matrix = sparse.diags(keep) @ laplacian + sparse.diags(1 - keep)
    # rows scaled to unit maximum, as PDE.solve does before it factorizes
    largest = np.asarray(abs(matrix).max(axis=1).todense()).ravel()
    return sparse.csc_matrix(sparse.diags(1 / largest) @ matrix)


def nonzeros(matrix):
    """Nonzeros of the matrix, of its LU factors and of its ILU factors."""
    lu = splu(matrix)
    ilu = spilu(matrix)
    return matrix.nnz, lu.L.nnz + lu.U.nnz, ilu.L.nnz + ilu.U.nnz


def compute(sizes_2d=(20, 40, 60, 90, 120), sizes_3d=(8, 12, 16, 20, 25)):
    """Returns small example matrices with their LU factors, and the
    nonzeros on growing 2D and 3D grids."""
    examples = {}
    for shape in ((15, 15), (6, 6, 6)):
        matrix = system(shape)
        lu = splu(matrix)
        examples[shape] = (matrix, lu.L + lu.U)

    growth = {}
    for dims, sizes in ((2, sizes_2d), (3, sizes_3d)):
        unknowns = np.array([n**dims for n in sizes])
        counts = np.array([nonzeros(system((n,) * dims)) for n in sizes])
        growth[dims] = (unknowns, counts)
    return examples, growth


def plot(result, path):
    import matplotlib.pyplot as plt

    examples, growth = result

    fig = plt.figure(figsize=(10, 5.4), dpi=110)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.6), wspace=0.3, hspace=0.3)
    for row, (shape, (matrix, factors)) in enumerate(examples.items()):
        label = "×".join(str(n) for n in shape)
        for column, (name, pattern) in enumerate(
            (("matrix", matrix), ("L + U", factors))
        ):
            ax = fig.add_subplot(grid[row, column])
            ax.spy(
                pattern, markersize=0.6, color="#257de0" if column == 0 else "#f47230"
            )
            ax.set_title(
                f"{label} grid: {name}, {pattern.nnz} nonzeros",
                fontsize=8.5,
                color="#191919",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c2c2c2")

    ax = fig.add_subplot(grid[:, 2])
    styles = {2: "o-", 3: "s-"}
    for dims, (unknowns, counts) in growth.items():
        ax.semilogx(
            unknowns,
            counts[:, 1] / counts[:, 0],
            styles[dims],
            color="#f47230",
            markersize=4,
            label=f"LU, {dims}D",
        )
        ax.semilogx(
            unknowns,
            counts[:, 2] / counts[:, 0],
            styles[dims],
            color="#00b894",
            markersize=4,
            label=f"ILU, {dims}D",
        )
    ax.set_xlabel("grid points", color="#666666")
    ax.set_ylabel("nonzeros of the factors / nonzeros of the matrix", color="#666666")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.1)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "fill_in.png")
