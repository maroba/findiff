===
ADI
===

.. image:: ../images/gallery/adi.png
    :width: 760
    :align: center
    :alt: ADI and Crank-Nicolson have errors of second order in time; the run time of ADI grows linearly with the number of grid points, that of Crank-Nicolson faster, and in 3D much faster

Crank-Nicolson integrates the heat equation :math:`u_t = \nabla^2 u` with
second order in time and is stable for any time step. But each step solves a
linear system that couples all grid points. In two dimensions the
factorization of its matrix fills in, and in three dimensions much more so:
the cost grows faster than the number of points.

The **alternating direction implicit** (ADI) method of Douglas splits the
operator into its parts along the axes, :math:`\nabla^2 = \partial_x^2 +
\partial_y^2 + \partial_z^2`, and treats one axis after the other
implicitly. Each of these systems couples only the points along one grid
line, so their factors are as sparse as the matrices. Pass ``method="adi"``:

.. literalinclude:: adi.py
    :language: python
    :end-before: def plot(

The left panel shows the error in time on a 65 × 65 grid, measured against
the exact solution of the semi-discrete problem: both methods are of second
order, and ADI is even slightly more accurate here. The right panel shows
the run time for 20 steps. That of ADI grows in proportion to the number of
grid points, in 2D as in 3D. Crank-Nicolson keeps up in 2D, but in 3D it
takes about 25 times as long as ADI already on :math:`33^3` points, and the
gap grows quickly with the grid.

ADI needs an operator that is a sum of terms along single axes, such as
the Laplacian with coefficients, :math:`a\,\partial_x^2 + b\,\partial_y^2 +
c`, and Dirichlet boundary conditions. For mixed derivatives, Neumann or
Robin conditions, use ``crank-nicolson``. The complete program, including
the plot, is :download:`adi.py <adi.py>`. :doc:`../theory/time-dependent`
derives the method and its accuracy.
