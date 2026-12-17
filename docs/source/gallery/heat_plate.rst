====================
Heat Flow in a Plate
====================

.. image:: ../images/gallery/heat_plate.png
    :width: 560
    :align: center
    :alt: The temperature in a plate with the lines of heat flow

The steady temperature in a plate solves the Laplace equation. Here the bottom
edge is held at 300 and the right edge at a temperature that falls from 300 to
100. The left and the top edge are insulated: no heat flows across them. That
is a Neumann condition, :math:`\partial u / \partial n = 0`, given to *findiff*
as a pair of a derivative and its value.

Heat flows from hot to cold, along minus the gradient of the temperature. The
lines in the picture follow this flux. They run parallel to the insulated
edges, enter through the hot bottom edge and leave through the cold upper part
of the right edge. The heat that enters equals the heat that leaves.

.. literalinclude:: heat_plate.py
    :language: python
    :end-before: def plot(

Where two edges meet, both conditions claim the corner point. The last
assignment wins, which is why the top edge is set with ``bc[1:-1, -1]``: the
corners keep their temperature. The complete program, including the plot, is
:download:`heat_plate.py <heat_plate.py>`. :doc:`../guides/boundary-conditions`
explains all kinds of boundary conditions.
