===============================
Strain Around a Hole in a Plate
===============================

.. image:: ../images/gallery/strain.png
    :width: 600
    :align: center
    :alt: The largest principal strain around a hole in a plate under tension, with the principal directions

Methods like digital image correlation measure how a loaded part deforms: the
displacement :math:`\mathbf{u}` of every point. What matters for the material
is the strain, the symmetric part of the derivative of the displacement,

.. math::

   \varepsilon = \tfrac{1}{2}\left(\nabla\mathbf{u} + \nabla\mathbf{u}^T\right).

Here the displacement is that of a large plate with a circular hole, pulled
apart along the :math:`x`-axis (the Kirsch solution of elasticity). A polar
grid fits the hole: its first ring is the rim, where *findiff* uses one-sided
stencils, and the angle is a periodic axis. In polar coordinates the strain
has extra terms with the radius as a variable coefficient, written as they
stand in the formulas.

The color shows the largest principal strain, the lines its direction. Far
from the hole the plate is stretched along the axis, and the strain is one in
units of load over Young's modulus. Above and below the hole, the material
has to carry the load around it, and the strain at the rim rises to three,
the classical stress concentration factor of a hole. To the left and right of
the hole the rim is compressed along its circumference.

The exact strain follows from the stresses of the Kirsch solution and
Hooke's law. On a grid of 81 radii and 160 angles with ``acc=4``, the
computed strain is accurate to :math:`4 \cdot 10^{-4}`, including the rim;
doubling the points in both directions divides the error by about 12.

.. literalinclude:: strain.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`strain.py <strain.py>`. :doc:`polar` shows another operator in
polar coordinates, :doc:`../guides/grids` explains periodic axes and
:doc:`../theory/boundaries` the one-sided stencils at the rim.
