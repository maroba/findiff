=============================
Laplace and Poisson Equations
=============================

.. image:: ../images/gallery/laplace_poisson.png
    :width: 700
    :align: center
    :alt: Solutions of the Laplace and the Poisson equation on a square

The Laplace equation :math:`\nabla^2 u = 0` describes, for instance, the
steady temperature in a plate. On the left, three edges of a square are held
at zero and the top edge at :math:`\sin \pi x`. The Poisson equation
:math:`\nabla^2 u = f` adds a source :math:`f`; on the right, the source is
chosen such that the solution is :math:`\sin \pi x \, \sin \pi y`, with zero
on all edges.

Both problems are set up the same way: the ``Laplacian``, the right-hand side
and a ``BoundaryConditions`` object. ``set_boundary(0)`` puts the value zero
on every edge, and a single edge can then be overwritten. On a grid of
:math:`81 \times 81` points, the largest error is :math:`4.5 \cdot 10^{-5}`
for the Laplace and :math:`1.3 \cdot 10^{-4}` for the Poisson equation. With
``acc=4`` it drops by three to four orders of magnitude.

.. literalinclude:: laplace_poisson.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`laplace_poisson.py <laplace_poisson.py>`.
:doc:`../guides/solving-pdes` explains boundary value problems and, for large
grids, iterative solvers.
