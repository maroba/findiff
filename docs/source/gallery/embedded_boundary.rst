=================
A Curved Boundary
=================

.. image:: ../images/gallery/embedded_boundary.png
    :width: 760
    :align: center
    :alt: The solution in a flower-shaped domain and the convergence of two boundary treatments

The Poisson equation :math:`\nabla^2 u = f` in a flower with five petals,
on a square grid. The boundary passes between the grid points. The exact
solution is :math:`u = e^x \sin 2y + x y^2`, and its values on the boundary
are the boundary condition.

The simplest way is to set the boundary values at all grid points outside
the domain, so that the boundary becomes a staircase of grid points. The
boundary is then off by up to a grid spacing, and the error is of first
order. ``EmbeddedDomain`` instead finds the points where the grid lines cross
the boundary and uses them in the stencils of the grid points next to the
boundary, the method of Shortley and Weller:

.. literalinclude:: embedded_boundary.py
    :language: python
    :pyobject: embedded

The domain is given by a level set, negative inside the flower. The
boundary values come from the exact solution, as a function of the
coordinates.

**Left:** the solution on :math:`45 \times 45` points; only the points
inside the flower are unknowns. **Right:** the largest error. With the
staircase it falls from :math:`1.1 \cdot 10^{-1}` to
:math:`2.6 \cdot 10^{-2}` over four grids, irregularly and at most with the
first order, as the staircase changes from grid to grid. With
Shortley-Weller it falls from :math:`5.9 \cdot 10^{-4}` to
:math:`9.2 \cdot 10^{-6}`, with the second order, as on a rectangle, and is
smaller by more than three orders of magnitude on the finest grid.

The complete program, including the plot, is :download:`embedded_boundary.py
<embedded_boundary.py>`. The :doc:`guide <../guides/embedded-boundaries>`
explains how to use embedded boundaries, the :doc:`theory page
<../theory/embedded-boundaries>` why the method is of second order, and
:doc:`drum` uses it for the vibrations of a round drum.
