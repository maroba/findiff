=================
A Plate Capacitor
=================

.. image:: ../images/gallery/capacitor.png
    :width: 640
    :align: center
    :alt: The potential and the field lines of a plate capacitor in a grounded box

Two plates at the potentials :math:`+\tfrac{1}{2}` and :math:`-\tfrac{1}{2}` sit
in a box with grounded walls. Between the conductors, the electric potential
:math:`\varphi` solves the Laplace equation :math:`\nabla^2\varphi = 0`. The
plates are not part of the boundary of the grid; they are grid points inside
it. *findiff* puts boundary conditions on any set of grid points, selected
with a boolean mask: ``bc[top] = 0.5``.

The electric field is :math:`\mathbf{E} = -\nabla\varphi`. Between the plates
it is almost uniform; at the edges it bulges out, and some field lines end on
the walls of the box. By Gauss's law, the charge of a plate is the flux of the
field out of a box around it, a line integral over the gradient computed by
*findiff*.

The ideal formula for a capacitor, which ignores the fringe field, gives
:math:`C = \varepsilon\,w/d = 4\,\varepsilon` per unit depth for plates of
width :math:`w = 2` at the distance :math:`d = 0.5`. The computed capacitance
is 5.71 ε, 43 % more. Part of this is the fringe field, part the grounded box:
in a box twice as large in each direction, the capacitance is 5.53 ε. The
sharp edges of the plates make the field singular there, so the result
converges slowly with the grid: 5.75 ε with twice the spacing, 5.68 ε with
half of it.

.. literalinclude:: capacitor.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`capacitor.py <capacitor.py>`. :doc:`../guides/solving-pdes`
explains boundary conditions on masks, and :doc:`field_lines` shows the field
of point charges.
