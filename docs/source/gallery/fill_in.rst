=======
Fill-In
=======

.. image:: ../images/gallery/fill_in.png
    :width: 720
    :align: center
    :alt: Sparsity patterns of a matrix and its LU factors, and the growth of fill-in

On a grid, the Laplace equation becomes a sparse linear system: each row has
only the few entries of one stencil. ``PDE.solve`` solves it with a sparse LU
factorization, :math:`A = LU`. The triangular factors are sparse as well, but
they have entries where :math:`A` has none, called fill-in. The left panels show
the pattern of the matrix and of its factors for a :math:`15 \times 15` and a
:math:`6 \times 6 \times 6` grid. The factorization reorders rows and columns to
keep the fill-in small, which is why the patterns of the factors look
scrambled.

The right panel shows how the fill-in grows with the grid. In two dimensions,
the factors of a :math:`120 \times 120` grid have 16 times as many entries as
the matrix. In three dimensions it is much worse: on a :math:`25 \times 25
\times 25` grid, with about the same number of points, the factors have 85 times
as many entries, 7.5 million instead of 89 thousand. Memory and time of the
direct solver grow accordingly, and on finer 3D grids they become the limit.

An incomplete factorization (ILU) keeps only the larger entries. Its factors
stay at seven to nine times the size of the matrix in 2D and 3D alike, and the
iterative solvers use it as a preconditioner, ``pde.solve(solver="gmres",
preconditioner="ilu")``. On small and medium 2D grids the direct solver is
still faster; iterative solvers pay off for large 3D problems.

.. literalinclude:: fill_in.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`fill_in.py <fill_in.py>`. :doc:`../guides/solving-pdes` explains the
solvers, and :doc:`../theory/boundary-value-problems` how the linear system is
set up.
