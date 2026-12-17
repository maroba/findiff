======================
The Mehrstellen Scheme
======================

.. image:: ../images/gallery/mehrstellen.png
    :width: 760
    :align: center
    :alt: The stencils of three Laplacians and their errors for the Poisson equation

Three discrete Laplacians for the Poisson equation :math:`\nabla^2 u = f` on
the unit square, with the exact solution
:math:`u = e^x \sin(\pi x) \sin(2\pi y)` and its values on the boundary as
Dirichlet conditions:

.. literalinclude:: mehrstellen.py
    :language: python
    :pyobject: errors

**Left:** the stencils, times :math:`h^2`. The 5-point Laplacian is of
second order. ``acc=4`` gets fourth order with a cross two points wide,
whose outer points do not fit next to the boundary, where it needs
one-sided formulas. The Mehrstellen stencil reaches only the nearest
neighbors, the diagonal ones included, and is of fourth order as well,
because the right-hand side is weighted, too: ``mehrstellen.rhs(f)``
replaces :math:`f_{ij}` by :math:`(8 f_{ij} + f_{i\pm1,j} + f_{i,j\pm1})/12`.

**Right:** the largest errors. The 5-point Laplacian converges with
:math:`h^2`, the other two with :math:`h^4`. On coarse grids, the wide
stencil suffers from its boundary formulas: with 11 points it is worse than
the 5-point Laplacian. On 41 x 41 points, the Mehrstellen error is
:math:`1.9 \cdot 10^{-6}`, 20 times smaller than with ``acc=4``
(:math:`3.9 \cdot 10^{-5}`) and 1500 times smaller than with the 5-point
Laplacian, with the same number of matrix entries as ``acc=4``.

The scheme needs the Laplacian of the solution to be known, which is
:math:`f`. It works for the Poisson equation and for terms such as
:math:`k^2 u` in the Helmholtz equation, but not for general operators.

The complete program, including the plot, is :download:`mehrstellen.py
<mehrstellen.py>`. :doc:`../guides/mehrstellen` shows how to use the
operator, also for the Helmholtz equation and eigenvalue problems, and
:doc:`../theory/filters-and-mehrstellen` derives it.
