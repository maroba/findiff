======================
Flow Around a Cylinder
======================

.. image:: ../images/gallery/cylinder_flow.png
    :width: 760
    :align: center
    :alt: Streamlines around a cylinder, the speed on its surface and the convergence of the solution

A uniform stream flows around a cylinder of radius 1. Without viscosity,
the flow has a stream function :math:`\psi` that solves the Laplace
equation :math:`\nabla^2 \psi = 0`, with :math:`\psi = 0` on the cylinder,
which makes the surface a streamline, and with the undisturbed stream far
away. The exact solution is :math:`\psi = (r - 1/r)\sin\varphi`.

A rectangular grid does not fit a round body. A polar grid does: its first
grid line is the cylinder. The radii grow geometrically from 1 to 5, so that
the points crowd towards the cylinder, where the flow changes fastest.
``CurvilinearGrid`` only needs the coordinates of the grid points; it
computes the metric terms of the mapping itself:

.. literalinclude:: cylinder_flow.py
    :language: python
    :start-after: OUTER = 5.0
    :end-before: def error(

**Left:** every second grid line and the streamlines, the contour lines of
the computed :math:`\psi`. **Middle:** the speed on the cylinder,
:math:`|\nabla\psi|` from the derivatives ``grid.diff(0)`` and
``grid.diff(1)``, against the exact :math:`2|\sin\varphi|`: zero at the
stagnation points in front and behind, twice the speed of the stream at the
top and bottom. **Right:** the largest error of :math:`\psi` converges with
the second and the fourth order for ``acc=2`` and ``acc=4``; with
:math:`65 \times 130` points and ``acc=4`` it is :math:`2.5 \cdot 10^{-8}`.

The complete program, including the plot, is :download:`cylinder_flow.py
<cylinder_flow.py>`. :doc:`../guides/curvilinear-grids` explains curvilinear
grids and :doc:`../theory/curvilinear-grids` the metric terms and the
conservation form.
