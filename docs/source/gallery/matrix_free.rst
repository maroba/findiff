==================
Matrix-Free Solves
==================

.. image:: ../images/gallery/matrix_free.png
    :width: 720
    :align: center
    :alt: GMRES residuals with and without the FFT preconditioner on three 3D grids, and the time and memory of BiCGSTAB with and without the matrix

The equation :math:`a\,\nabla^2 u = f` on the unit cube, with a coefficient
:math:`a = 1 + \tfrac12 \sin(\pi x)\sin(\pi y)\sin(\pi z)` and Dirichlet
conditions, is solved here without its matrix: with ``matrix_free=True``,
the Krylov solvers of SciPy apply the operator to vectors with its stencils.

Without a preconditioner (left panel, orange), GMRES needs 83 iterations on
:math:`17^3` points, 232 on :math:`33^3` and 577 on :math:`65^3`: the
condition number of the Laplacian grows like :math:`1/h^2`. With the fast
Poisson solver as the preconditioner, which applies the inverse of the
Laplacian with two sine transforms and needs no matrix either, the number is
11 on every grid (blue). The preconditioned operator has the eigenvalues
:math:`a`, between 1 and 1.5, whatever the grid.

The other two panels compare BiCGSTAB with the same preconditioner, once with
the assembled matrix and once without it. The matrix of the operator has
seven entries per grid point; without it, the solve takes about 140 instead
of 200 bytes per grid point on top of the arrays of the problem (the rest
are the vectors of BiCGSTAB and the transforms of the preconditioner). It
also takes a fifth of the time, since assembling the matrix costs more than
the twelve products with it. Both give the same solution, whose error,
:math:`2 \cdot 10^{-4}` on :math:`65^3` points, is that of the
discretization. The times depend on the computer, the ratios hardly.

.. literalinclude:: matrix_free.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`matrix_free.py <matrix_free.py>`. :doc:`../guides/solving-pdes`
explains matrix-free solves, :doc:`../guides/matrix-representation` the
adjoint and ``aslinearoperator``, and
:doc:`../theory/boundary-value-problems` the theory.
