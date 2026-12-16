====================
Estimating the Error
====================

.. image:: ../images/gallery/error_estimate.png
    :width: 640
    :align: center
    :alt: The true and the estimated error of a derivative agree

For measured or simulated data there is no exact derivative to compare
with. ``estimate_error`` evaluates the derivative with the accuracy order
of the operator and with the next higher one. The difference of the two is
an estimate of the error of the first; the second result is returned as well.

The example differentiates :math:`\tanh(5x)`, which has a steep flank at
:math:`x = 0`, so that the exact error is known. The estimate follows the
true error over seven orders of magnitude: large at the flank, tiny where the
function is flat.

.. literalinclude:: error_estimate.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`error_estimate.py <error_estimate.py>`. :doc:`../guides/error-estimation` has the details.
