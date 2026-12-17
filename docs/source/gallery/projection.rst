=================================
Projection on a Staggered Grid
=================================

.. image:: ../images/gallery/projection.png
    :width: 760
    :align: center
    :alt: A flow, its divergence-free part, and the divergence left after the projection

Solvers for incompressible flow remove the divergence of the velocity in
every time step. They solve a Poisson equation for a potential :math:`p` and
subtract its gradient,

.. math::

   \nabla^2 p = \nabla\cdot\mathbf{u}, \qquad
   \mathbf{u}_\text{new} = \mathbf{u} - \nabla p ,

so that :math:`\nabla\cdot\mathbf{u}_\text{new} = 0`. With finite differences,
this works exactly only if the discrete Laplacian is the discrete divergence
of the discrete gradient. On a staggered grid it is: the potential lives on the
grid points (the nodes), the velocity component :math:`u` halfway between
neighboring nodes in :math:`x` and :math:`v` halfway in :math:`y`, the
arrangement of the marker-and-cell (MAC) method. The gradient takes the
potential from the nodes to the midpoints, ``Diff(..., to="midpoints")``, the
divergence takes the velocity back, ``Diff(..., to="nodes")``, and their
product is the Laplacian:

.. literalinclude:: projection.py
    :language: python
    :pyobject: project_staggered

The flow on the left is a pair of vortices plus the gradient of a potential,
on a periodic :math:`32 \times 32` grid. The projection in the middle leaves
the vortices. On the right is the largest divergence after the projection.
On the staggered grid it is at the level of rounding errors, for second and
fourth order alike; the rounding errors of the linear solver grow slowly with
the grid size. With all values on the nodes and the usual Laplacian, the
divergence of the projected flow is only small: it falls with the accuracy
order of the scheme, because the Laplacian differs from the divergence of the
gradient by a truncation error. On the coarsest grid nearly all of it is left.

The velocity is also more accurate on the staggered grid: on
:math:`64 \times 64` points, the divergence-free part is recovered to
:math:`1.5\cdot 10^{-3}` with second order and :math:`8\cdot 10^{-6}` with fourth
order, against :math:`3.8\cdot 10^{-2}` and :math:`6.7\cdot 10^{-4}` on the
collocated grid. A derivative at the midpoint of two nodes has a smaller error
than a derivative at a node, and the collocated Laplacian decouples the even
from the odd grid points (see :doc:`../theory/staggered-grids`).

The complete program, including the plot, is :download:`projection.py
<projection.py>`. :doc:`helmholtz` shows the same decomposition on a
collocated grid, and :doc:`../guides/staggered-grids` the operators on
staggered grids.
