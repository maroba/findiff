============================
The Derivative of Noisy Data
============================

.. image:: ../images/gallery/noisy_data.png
    :width: 700
    :align: center
    :alt: Error of the derivative of noisy data against the grid spacing, and the derivative with and without averaging

Measured data carry noise, and differentiating amplifies it. A finite
difference divides differences of the data by the grid spacing :math:`h`, so
noise of size :math:`\varepsilon` becomes an error of size
:math:`\varepsilon / h` in the first derivative. The truncation error, on the
other hand, falls like :math:`h^{\text{acc}}`. On a fine grid the noise wins,
on a coarse grid the truncation error, and the total error is smallest in
between.

Here a Gaussian pulse of height one carries noise with a standard deviation
of :math:`10^{-3}`. On the left, the error of the derivative is measured
for grids of 15 to 10000 points. With ``acc=2`` it is smallest at
:math:`h \approx 0.013`, about 0.07 for a derivative that reaches 8.6. A
higher accuracy order does not help: ``acc=4`` reaches the same error on a
coarser grid, ``acc=6`` only 0.17. On fine grids, higher orders are even
worse, because their coefficients are larger and add up more noise: the
noise is multiplied by 0.71, 0.95 and 1.08 for ``acc=2``, 4 and 6. At the
ends of the grid, one-sided stencils multiply it by 2.5, 5.6 and 12.6,
which is visible as the spike at :math:`x = 0` on the right.

The right side shows the derivative of one data set of 2001 points. Taken
directly, its error is 1.46. The remedy is to average the data over blocks
of 20 points first and to differentiate the 100 mean values: averaging
divides the noise by :math:`\sqrt{20}`, and the error drops to 0.031, 47 times
less. Averaging and differentiating on the coarser grid trades the
resolution, which noisy data do not have anyway, for accuracy.

.. literalinclude:: noisy_data.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`noisy_data.py <noisy_data.py>`. Without noise, the error falls
with the accuracy order until rounding errors take over, see
:doc:`convergence`. :doc:`../theory/finite-differences` derives the
coefficients and the truncation error.
