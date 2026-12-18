=================
Slow Viscous Flow
=================

.. image:: ../images/gallery/stokes.png
    :width: 700
    :align: center
    :alt: Streamlines and pressure of Stokes flow in a lid-driven cavity, and the errors of a manufactured solution, which decrease with order 2

When a flow is so slow or so viscous that inertia does not matter, the
velocity :math:`(u, v)` and the pressure :math:`p` of an incompressible
fluid obey the Stokes equations

.. math::

   -\nu \nabla^2 u + \partial_x p = f_x, \qquad
   -\nu \nabla^2 v + \partial_y p = f_y, \qquad
   \partial_x u + \partial_y v = 0.

The third equation contains no pressure: the pressure is the Lagrange
multiplier that keeps the velocity free of divergence, and the system is a
saddle-point problem. On a grid where all three fields share the same
points, central differences let a pressure that alternates from point to
point pass unseen, and the solution shows a checkerboard. The
marker-and-cell (MAC) grid of Harlow and Welch (1965) avoids this: the
pressure lives at the centers of the cells, :math:`u` at the midpoints of
their vertical faces and :math:`v` at those of their horizontal faces. Each
derivative in the equations then maps one of these grids to another,
which are the derivatives with ``to="midpoints"`` and ``to="nodes"`` of
:class:`~findiff.Diff`. The system is one :class:`~findiff.BlockOperator`
with blocks of different shapes, see ``stokes`` in the program below.

The difference to the midpoints of :math:`u` and :math:`v` is the discrete
divergence of the cell, and the scheme enforces it exactly: the divergence
of the computed velocity vanishes in every cell up to rounding errors (red
squares, right).

**Ghost points.** A derivative to the nodes gives one value more than it
receives, so each field has one layer of ghost points around the unit
square, and all blocks of a row map to the same grid. The equations of
the ghost points are replaced by boundary conditions: :math:`u` vanishes on
the walls :math:`x = 0` and :math:`x = 1`, which are points of its grid. The
walls :math:`y = 0` and :math:`y = 1` lie halfway between a ghost point and
the first point inside, and the condition there fixes the value
:math:`u + \tfrac{h}{2} \partial_y u` at the wall instead.

**The pressure constant.** Only the gradient of the pressure enters the
equations, so the pressure is determined up to a constant and the linear
system is singular. ``PDE.solve(pin=(2, (1, 1), value))`` fixes the
pressure (field 2) in the first cell. The equation it replaces, the
divergence of that cell, follows from all the others, as the divergences
of all cells add up to the flow through the walls.

The left picture shows the lid-driven cavity: the top wall moves to the
right at unit speed and drags the fluid along. The pressure is high where
the flow meets the right wall and low where it leaves the left one, with
singularities at the corners of the lid. The stream function has its
minimum :math:`\psi = -0.100` at :math:`(0.5, 0.766)`, in agreement with
the value known for Stokes flow in the cavity (Shankar and Deshpande,
2000), and the dashed lines in the lower corners are the first of the
Moffatt eddies, which turn the other way and are far weaker.
The right picture shows the errors for an exact solution, a
manufactured one with matching forces: velocity and pressure converge
with order 2.

.. literalinclude:: stokes.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`stokes.py <stokes.py>`. :doc:`../guides/systems-of-pdes`
explains block operators, fields on staggered grids and ``pin``.
