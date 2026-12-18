=====================================
The Step Size of a Finite Difference
=====================================

.. image:: ../images/gallery/step_size.png
    :width: 720
    :align: center
    :alt: The error of the derivative of exp against the step for five methods, and the estimated against the actual error of derivative()

How large should the step be when a derivative of a function is computed
with a finite difference? The left panel shows the relative error of the
derivative of :math:`e^x` at :math:`x = 1` for steps from :math:`10^{-14}`
to 1. Towards large steps, the truncation error of the stencil grows like
:math:`h^p` for accuracy order :math:`p`: the straight lines on the right.
Towards small steps, the round-off error of the function values grows like
:math:`\varepsilon / h`, with the machine precision
:math:`\varepsilon \approx 2 \cdot 10^{-16}`: the noisy lines on the left,
the same for all stencils. The best step lies where the two meet, close to
:math:`\varepsilon^{1/(p+1)}`, and the best error is close to
:math:`\varepsilon^{p/(p+1)}`.

:func:`~findiff.derivative` picks this step by default (the dots): for the
central difference of order 2, the step :math:`6 \cdot 10^{-6}` gives the
error :math:`5 \cdot 10^{-12}`; order 4 reaches :math:`9 \cdot 10^{-14}` with
the step :math:`7 \cdot 10^{-4}`, and order 6 reaches
:math:`5 \cdot 10^{-15}` with :math:`6 \cdot 10^{-3}`. A higher order allows
a larger step and gets closer to the machine precision. The one-sided forward
difference loses a digit against the central one.

Two methods get past this limit. Ridders' extrapolation, with
``richardson=True``, computes the central difference for a sequence of
shrinking steps and extrapolates them to the step 0; it reaches
:math:`2 \cdot 10^{-15}` (dashed line). The complex step,
``method="complex"``, needs a function that accepts complex numbers, but
subtracts no two function values: the derivative is the imaginary part of
:math:`f(x + ih)/h`, and with :math:`h = 10^{-20}` it is exact to the last
digit (the grey dot at the bottom; the error 0 is drawn at
:math:`10^{-17}`).

Every result of :func:`~findiff.derivative` comes with an estimate of its
error. The right panel compares it with the actual error for six functions
at 19 points. With the default step, the estimate is never too small and
typically 2.4 times too large: it compares the derivatives with the steps
:math:`h` and :math:`2h` and adds the round-off error. Ridders' estimate is
more cautious on average, but it can be too small by a factor of up to 4
where the errors reach the level of rounding, around :math:`10^{-14}`.

.. literalinclude:: step_size.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`step_size.py <step_size.py>`.
:doc:`../guides/derivatives-of-functions` shows how to use
:func:`~findiff.derivative` and its relatives for gradients, Jacobians and
Hessians, and :doc:`../theory/derivatives-of-functions` explains the choice
of the step, Ridders' method and the complex step.
:doc:`noisy_data` shows the same competition between truncation and noise
for measured data on a grid.
