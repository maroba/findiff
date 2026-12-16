==========================
Newton's Law from an Orbit
==========================

.. image:: ../images/gallery/kepler.png
    :width: 640
    :align: center
    :alt: An elliptic orbit with acceleration arrows pointing to the sun, and the acceleration against the distance

Kepler described how the planets move; Newton found the force behind it by
differentiating twice. The example repeats that step numerically. The
positions of a planet on an ellipse of eccentricity 0.6 are given at 400
equidistant times of one revolution. The second derivative of the position
with respect to time is the acceleration.

The array of positions has the shape ``(2, 400)``: the two coordinates along
axis 0, the time along axis 1. The operator acts along the time axis and
differentiates both coordinates at once. Since the motion repeats after one
revolution, the time axis is periodic, and no one-sided stencils are needed
at the ends.

The result: the acceleration points to the sun everywhere, and its size
times the square of the distance is constant to seven digits. That is the
inverse square law. (In the plot the arrows grow with the square root of the
acceleration, so that the small ones far from the sun stay visible.)

.. literalinclude:: kepler.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`kepler.py <kepler.py>`. :doc:`../guides/periodic-bc` explains periodic axes.
