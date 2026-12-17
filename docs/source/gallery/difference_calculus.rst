==============================
Calculus of Finite Differences
==============================

.. image:: ../images/gallery/difference_calculus.png
    :width: 720
    :align: center
    :alt: Errors of four interpolation formulas, of Gregory's formula against Simpson's rule, and of the Euler-Maclaurin formula for a series

The classical calculus of finite differences rests on one identity, the
shift by a grid step as an exponential of the derivative,
:math:`E = e^{hD}`. Expanding functions of :math:`E` in powers of the
differences gives formulas for interpolation, integration and summation;
the three panels show one of each, computed with ``findiff.calculus``.

**Interpolation.** A table of :math:`e^x` with eleven points on
:math:`[0, 1]` is interpolated with the cubic formulas of Newton (forward
and backward) and Bessel, and with the quartic formula of Stirling. The
error vanishes at the table points and is largest between them. Inside the
table, Bessel's formula, which takes two points on either side, has the
smallest error of the cubics; near the ends, all formulas use the same four
points. Stirling's formula, one degree higher, is fourteen times more
accurate.

**Integration.** Gregory's formula is the trapezoidal rule with corrections
by the differences at both ends. With differences up to the order :math:`p`
it converges with the order :math:`p + 2`: the corrections of the orders 2,
4 and 6 turn the second-order trapezoidal rule into methods of the orders 4,
6 and 8. For :math:`\int_0^1 dx / (1 + x) = \ln 2` on 64 intervals, the
error falls from :math:`1.5 \cdot 10^{-5}` to :math:`1.2 \cdot 10^{-13}`.
Simpson's rule has the order 4 as well, but it changes every second weight,
whereas Gregory's formula only the weights near the ends.

**Summation.** The series :math:`\sum_k 1/k^2 = \pi^2/6` converges slowly:
summed up to :math:`N - 1 = 9`, the error is 0.1. The Euler-Maclaurin formula
estimates the rest of the sum, from :math:`N` to infinity, by an integral
and the derivatives of :math:`1/k^2` at :math:`N`. With three correction
terms, the error at :math:`N = 10` is :math:`3 \cdot 10^{-11}`. The formula
is asymptotic: more terms help only while the derivatives are small, which
is why it works better the later it starts.

.. literalinclude:: difference_calculus.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`difference_calculus.py <difference_calculus.py>`.
:doc:`../guides/difference-calculus` shows the functions, and
:doc:`../theory/difference-calculus` derives the formulas.
