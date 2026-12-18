==================================
The Laplacian in Polar Coordinates
==================================

.. image:: ../images/gallery/polar.png
    :width: 640
    :align: center
    :alt: A vibration mode of a circular membrane and its Laplacian in polar coordinates

In polar coordinates the Laplacian is

.. math::

    \nabla^2 = \frac{\partial^2}{\partial r^2}
              + \frac{1}{r} \frac{\partial}{\partial r}
              + \frac{1}{r^2} \frac{\partial^2}{\partial \varphi^2}

Its coefficients depend on the radius. In *findiff* the coefficients are
arrays on the grid, and the operator is written down as it stands in the
formula. The angle is a periodic axis.

The operator is applied to a vibration mode of a circular membrane, a Bessel
function times :math:`\cos 3\varphi`. The mode is an eigenfunction of the
Laplacian, so the result must be the mode times :math:`-k^2`, and it is: the
two pictures differ only in the sign and the scale. The largest deviation is
:math:`3 \cdot 10^{-4}` for values up to 41.

.. literalinclude:: polar.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`polar.py <polar.py>`. :doc:`../guides/polar-coordinates` explains
:class:`~findiff.PolarGrid`, which provides the operators, also on a grid
through the origin.
