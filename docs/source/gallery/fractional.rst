======================
Fractional Derivatives
======================

.. image:: ../images/gallery/fractional.png
    :width: 720
    :align: center
    :alt: Errors of a fractional relaxation equation, its solutions for four orders, and fractional diffusion from a narrow peak

A derivative of order :math:`\alpha` between the integers remembers the
past: the Grünwald-Letnikov formula sums the backward differences of all
earlier grid points, with weights that fall off like
:math:`k^{-1-\alpha}`. ``FractionalDiff`` builds this sum and its versions
of higher order as an operator, which can be applied to arrays and used in
differential equations like any other operator of *findiff*.

**Accuracy.** The relaxation equation :math:`D^\alpha y = -y` with
:math:`y(0) = 1`, for the Caputo derivative, has the solution
:math:`E_\alpha(-t^\alpha)`, a Mittag-Leffler function; for
:math:`\alpha = 1/2` it is :math:`e^t \operatorname{erfc}(\sqrt t)`. The
solution starts like :math:`1 - c\sqrt t`, which is not smooth at
:math:`t = 0`. With the default starting weights, which make the formula
exact for polynomials, every accuracy order converges only like
:math:`\sqrt h` (gray). Starting weights for the powers
:math:`t^{k + j/2}` of the solution restore the orders 1, 2 and 3: on 400
time steps, the error with ``acc=3`` falls from :math:`1.5 \cdot 10^{-2}` to
:math:`2 \cdot 10^{-7}`.

**Memory.** For :math:`\alpha = 1`, the solution is :math:`e^{-t}`, a
straight line in the logarithmic plot. For smaller orders, it decays only
like :math:`t^{-\alpha} / \Gamma(1 - \alpha)`: at :math:`t = 20`, it is
:math:`2 \cdot 10^{-9}` for :math:`\alpha = 1` and 0.12 for
:math:`\alpha = 1/2`. Such slow relaxation is observed in viscoelastic
materials and in dielectrics.

**Diffusion.** The Riesz derivative, the fractional Laplacian
:math:`-(-\Delta)^{\alpha/2}`, describes particles that make long jumps.
From the same narrow peak, ordinary diffusion (:math:`\alpha = 2`) spreads a
Gaussian, whereas the fractional orders keep a sharper peak and have tails
that fall off like :math:`|x|^{-1-\alpha}`: at :math:`|x| = 1`, the
solution is five hundred times larger than with ordinary diffusion. The
shifted Grünwald formulas (``shifted=True``) keep the implicit time steps
stable; the unshifted formulas would make them blow up for
:math:`1 < \alpha < 2`. The boundary conditions :math:`u = 0` at
:math:`x = \pm 2` cut the tails off.

The complete program, including the plot, is
:download:`fractional.py <fractional.py>`.
:doc:`../guides/fractional-derivatives` shows how to use the operator, and
:doc:`../theory/fractional-derivatives` derives the formulas.
