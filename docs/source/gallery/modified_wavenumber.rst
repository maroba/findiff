=======================
The Modified Wavenumber
=======================

.. image:: ../images/gallery/modified_wavenumber.png
    :width: 640
    :align: center
    :alt: Modified wavenumber of explicit and compact schemes for the first derivative

Every grid function is a sum of waves :math:`e^{ikx}`, and the exact derivative
multiplies each wave by :math:`ik`. A finite difference scheme multiplies it by
:math:`i k_\text{eff}` instead. For a centered scheme with coefficients
:math:`c_j`,

.. math::

   k_\text{eff}\,h = \sum_j c_j \sin(j\,k h),

where :math:`h` is the grid spacing. The modified wavenumber
:math:`k_\text{eff}` depends only on the scheme and on :math:`kh`, which is
:math:`2\pi` divided by the number of grid points per wavelength. Where the
curve follows the diagonal, the derivative is exact; where it falls below, the
wave is differentiated too weakly. At :math:`kh = \pi`, two points per
wavelength, every centered scheme returns zero: the zigzag wave has no slope at
the grid points.

The legend lists how many points per wavelength each scheme needs for an error
below 1 %. The second order scheme needs about 25, the tenth order scheme 4.2.
The dispersion-optimized stencil of Tam and Webb (``optimized=7``) has seven
points like the sixth order scheme, but only fourth order; it spends its free
weight on the short waves and needs 4.1 points instead of 5.7. Its curve
overshoots the diagonal slightly, by at most 1 %.
The compact scheme of sixth order gets by with 4.0, and the spectral-like
compact scheme, which trades accuracy order for resolution, with 2.6, not far
from the limit of two.

The program computes the curves with
:func:`findiff.analysis.modified_wavenumber`, which works for any derivative:
explicit, compact, upwind (where the imaginary part describes the damping) or
on a staggered grid. :doc:`../guides/analysis` shows the other tools for the
analysis of schemes.

.. literalinclude:: modified_wavenumber.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`modified_wavenumber.py <modified_wavenumber.py>`. The same
behaviour, seen as the error of an actual derivative, is shown in
:doc:`short_waves`. :doc:`../theory/fourier-analysis` derives the modified
wavenumber, and :doc:`../guides/compact-fd` explains the compact schemes.
