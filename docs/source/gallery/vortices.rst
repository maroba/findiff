==================
Vortices in a Flow
==================

.. image:: ../images/gallery/vortices.png
    :width: 640
    :align: center
    :alt: Streamlines of a flow with a row of alternating vortices, coloured by vorticity

The curl of a velocity field is the vorticity. It tells where the fluid
rotates and in which sense, which the streamlines alone do not show: red
vortices turn counterclockwise, blue ones clockwise. The flow in the picture
is a uniform stream with a row of alternating vortices, the pattern that
forms in the wake of an obstacle.

In two dimensions ``Curl`` returns the component of the curl that is
perpendicular to the plane. For this flow the exact vorticity is known, and
the computed one agrees with it to four digits. The divergence of the
velocity is zero up to an error of :math:`2 \cdot 10^{-5}`: the flow
neither creates nor destroys fluid.

.. literalinclude:: vortices.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`vortices.py <vortices.py>`. :doc:`../guides/vector-calculus` explains curl and divergence.
