=========
Multigrid
=========

.. image:: ../images/gallery/multigrid.png
    :width: 720
    :align: center
    :alt: A random error smoothed by Jacobi sweeps, residuals per multigrid cycle on four grids, and the time to solve the 3D Poisson equation with three solvers

Simple iterations like Jacobi's take a number of sweeps that grows with the
square of the number of points per axis. The left panel shows why: on a 1D
grid with 65 points, weighted Jacobi (:math:`\omega = 2/3`) removes the
oscillating part of a random error within a few sweeps, but after ten sweeps
the smooth part is still there, at its full size. Jacobi does not solve the
problem, it **smooths** the error.

A smooth error can be represented on a grid with half the points, where it
oscillates twice as fast and Jacobi is effective again. Multigrid solves the
equation for the error on coarser and coarser grids and adds the corrections
back. The middle panel shows the residual after each V-cycle for the Poisson
equation in 2D on grids from :math:`33^2` to :math:`257^2` points. The
curves lie on top of each other: each cycle reduces the residual by a factor
of 0.11 with Jacobi and 0.045 with Gauss-Seidel, independent of the grid.

The cost of a cycle is proportional to the number of grid points, and so is
the cost of the solution. The right panel compares the time to solve the 3D
Poisson equation (to a relative residual of :math:`10^{-10}` for the
iterative solvers). On a :math:`41^3` grid, the direct solver takes about 25
seconds, GMRES with an incomplete LU factorization about 4, and multigrid a
quarter of a second, a hundred times less than the direct solver. Multigrid
solves a :math:`97^3` grid, with almost a million points, in five seconds;
the direct solver would need much more time and memory than the computer has
(see :doc:`fill_in`). The times depend on the computer, the slopes do not.

.. literalinclude:: multigrid.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`multigrid.py <multigrid.py>`. :doc:`../guides/solving-pdes`
explains how to use multigrid, also as a preconditioner, and
:doc:`../theory/boundary-value-problems` how it works and where its limits
are.
