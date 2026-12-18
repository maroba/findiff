============================
The Derivative of Noisy Data
============================

.. image:: ../images/gallery/noisy_data.png
    :width: 700
    :align: center
    :alt: Error of the derivative of noisy data against the grid spacing, the derivative with and without averaging, the errors of smoothed derivatives, and a piecewise constant speed from noisy positions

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

Averaging and differentiating are better done in one step, at every point
(lower left). :class:`~findiff.SmoothDiff` fits a cubic polynomial to the
121 points around each point by least squares and differentiates it, the
filter of Savitzky and Golay. It is exact for cubic polynomials, like a
finite difference of order 4, but multiplies the noise only by 13,
instead of 1414 for the central difference of order 2 on the same grid
(:attr:`~findiff.SmoothDiff.noise_gain`): the noise of :math:`10^{-3}`
becomes 0.013 instead of 1.4. That is the whole error; the truncation
error of the window is smaller.
:func:`~findiff.tikhonov_derivative` looks for the derivative whose
integral fits the data best, with a penalty on its slope; with
:math:`\alpha = 10^{-8}`, its error is 0.012.

Both smooth the derivative: right for a smooth one, but it blurs
jumps (lower right). The positions of a vehicle that drives at four
constant speeds are measured 401 times with a noise of 0.02.
:class:`~findiff.SmoothDiff` on 11 points keeps some noise (error 0.16), and
Tikhonov's derivative rounds the jumps (0.18). The total variation
regularization of :func:`~findiff.tv_derivative` penalizes the sum of the
jumps of the derivative instead of its slope: a jump costs its height,
however steep it is. The derivative comes out piecewise constant, with
sharp jumps, and the error halves to 0.08; what is left sits at the jumps,
whose position is known only to a grid step.

.. literalinclude:: noisy_data.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`noisy_data.py <noisy_data.py>`. Without noise, the error falls
with the accuracy order until rounding errors take over, see
:doc:`convergence`. :doc:`../theory/finite-differences` derives the
coefficients and the truncation error, and
:doc:`../guides/noisy-data` explains the tools for noisy data.
