===============================
Short Waves and Compact Schemes
===============================

.. image:: ../images/gallery/short_waves.png
    :width: 640
    :align: center
    :alt: Relative error of the derivative of a wave against the number of grid points per wavelength

How well a scheme differentiates a wave depends on how many grid points
there are per wavelength. The example differentiates :math:`\sin kx` on a
periodic grid of 120 points for wave numbers from 4 to 40, that is from 30
down to 3 points per wavelength.

The explicit second order scheme needs about 25 points per wavelength for an
error of one percent. The explicit sixth order scheme and the compact sixth
order scheme use the same number of function values, but the compact one,
which also couples the derivatives at neighboring points, has a roughly ten
times smaller error. The spectral-like scheme gives up formal order to stay
accurate down to 3 points per wavelength, which matters when a simulation
has to carry waves of many lengths, as in turbulence or acoustics.

.. literalinclude:: short_waves.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`short_waves.py <short_waves.py>`. :doc:`../guides/compact-fd` explains compact schemes.
