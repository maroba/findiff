===============================
The Numbers Behind the Stencils
===============================

.. image:: ../images/gallery/coefficients.png
    :width: 720
    :align: center
    :alt: Finite difference coefficients of the first four derivatives, and their limit

A finite difference approximates a derivative by a weighted sum of function
values. ``coefficients`` returns the weights. The four panels on the left show
the centered stencils of the first to the fourth derivative for the accuracy
orders 2 to 10. Odd derivatives have antisymmetric stencils, even ones
symmetric stencils. Higher orders reach farther out, with weights that shrink
quickly away from the center and alternate in sign.

The coefficients follow a pattern. For the first derivative with accuracy order
:math:`2m`, the weight of the neighbor at offset :math:`k` is

.. math::

   c_k = \frac{(-1)^{k+1}}{k}\;\frac{(m!)^2}{(m-k)!\,(m+k)!},

which the program reproduces to the last digit for all orders up to 40. As
:math:`m` grows, the second factor goes to one, and :math:`c_k` approaches
:math:`(-1)^{k+1}/k`: the panel on the right shows the first three weights for
orders up to 64. These limits are the weights of a scheme of infinite order on an
unbounded grid: the spectral derivative, which differentiates every wave the
grid can represent exactly. The approach is slow: at order 64 the first weight
is :math:`32/33 \approx 0.97`.

.. literalinclude:: coefficients.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`coefficients.py <coefficients.py>`.
:doc:`../guides/coefficients-and-stencils` shows how to get coefficients for any
set of offsets, and :doc:`../theory/finite-differences` how they are computed.
:doc:`modified_wavenumber` shows what the growing stencils gain.
