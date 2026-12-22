======================
Fractional Derivatives
======================

Derivatives of non-integer order are as old as the calculus: Leibniz asked
in 1695 what the half derivative might be. The answer that numerical
methods build on came from Grünwald (1867) and Letnikov (1868): the
fractional derivative is the limit of a fractional *difference*, just as the
ordinary derivative is the limit of a difference quotient. This page derives
the formulas of ``FractionalDiff`` (:doc:`../guides/fractional-derivatives`)
from this idea, with the operator calculus of :doc:`difference-calculus`.

.. code:: python

    import numpy as np
    from scipy.special import gamma

    from findiff import FractionalDiff
    from findiff.fractional import fractional_weights


Definitions
-----------

Repeated integration from a *terminal* :math:`a` is a single integral, by
Cauchy's formula,

.. math::

    I^n f(x) = \frac{1}{(n-1)!} \int_a^x (x - s)^{n-1} f(s)\, ds,

and with :math:`\Gamma(n)` in place of :math:`(n-1)!`, the right-hand side
makes sense for every order :math:`\nu > 0`: this is the
**Riemann-Liouville integral** :math:`I^\nu`. A derivative of order
:math:`\alpha` with :math:`n - 1 < \alpha < n` is an integral of order
:math:`n - \alpha` and :math:`n` ordinary derivatives, in either order:

.. math::

    D^\alpha f = \frac{d^n}{dx^n} I^{n-\alpha} f
    \quad \text{(Riemann-Liouville)}, \qquad
    D_C^\alpha f = I^{n-\alpha} \frac{d^n f}{dx^n}
    \quad \text{(Caputo)}.

For powers of the distance from the terminal, both give

.. math::

    D^\alpha (x - a)^q = \frac{\Gamma(q + 1)}{\Gamma(q + 1 - \alpha)}
    (x - a)^{q - \alpha},

except that the Caputo derivative vanishes for the powers
:math:`q = 0, \dots, n - 1`, whose :math:`n`-th derivative is zero, while
the Riemann-Liouville derivative of a constant is
:math:`(x - a)^{-\alpha} / \Gamma(1 - \alpha)`. The two derivatives differ
by these terms of the Taylor polynomial at the terminal:

.. math::

    D_C^\alpha f = D^\alpha \Bigl( f - \sum_{k=0}^{n-1}
    \frac{f^{(k)}(a)}{k!} (x - a)^k \Bigr).

This is why initial value problems use the Caputo derivative: its initial
conditions are the values of :math:`f` and its ordinary derivatives at the
terminal. Both derivatives are not local: the derivative at :math:`x`
depends on :math:`f` on the whole interval :math:`[a, x]`, with a weight
that falls off like a power of the distance.

The **right-sided** derivatives integrate from the other end :math:`b` of
the interval, over :math:`[x, b]`, with the sign :math:`(-1)^n`. The
**Riesz derivative** is their symmetric combination,

.. math::

    \frac{\partial^\alpha}{\partial |x|^\alpha}
    = -\frac{D_\text{left}^\alpha + D_\text{right}^\alpha}
            {2 \cos(\pi\alpha / 2)},

which on the whole line multiplies the Fourier transform by
:math:`-|k|^\alpha`: it is the fractional Laplacian
:math:`-(-\Delta)^{\alpha/2}`, and the second derivative for
:math:`\alpha = 2`.


The Grünwald-Letnikov Formula
-----------------------------

The :math:`n`-th backward difference quotient
:math:`h^{-n} \nabla^n f` tends to :math:`f^{(n)}`. With the binomial
series, :math:`\nabla^\alpha = (1 - E^{-1})^\alpha` makes sense for every
:math:`\alpha`:

.. math::

    h^{-\alpha} \nabla^\alpha f(x) = h^{-\alpha} \sum_{k=0}^{\infty}
    \omega_k f(x - k h), \qquad
    \omega_k = (-1)^k \binom{\alpha}{k}
    = \Bigl(1 - \frac{\alpha + 1}{k}\Bigr) \omega_{k-1}.

For a function that vanishes before the terminal, the sum ends at
:math:`k = (x - a)/h`, and its limit for :math:`h \to 0` is the
Riemann-Liouville derivative. For negative :math:`\alpha`, it is the
Riemann-Liouville integral. The weights fall off like
:math:`k^{-1-\alpha} / \Gamma(-\alpha)`, which is the kernel of the integral
on the grid:

.. code:: python

    k = np.array([10, 100, 1000])
    print(fractional_weights(0.5, 1001)[k])
    print(k**-1.5 / gamma(-0.5))
    # [-9.27e-03 -2.832e-04 -8.924e-06]
    # [-8.92e-03 -2.821e-04 -8.921e-06]

The accuracy of the formula follows from its *symbol*. With
:math:`E = e^{hD}` and :math:`t = hD`,

.. math::

    (1 - e^{-t})^\alpha = t^\alpha \Bigl(1 - \frac{\alpha}{2} t
    + O(t^2)\Bigr),

so :math:`h^{-\alpha}\nabla^\alpha = D^\alpha - \frac{\alpha}{2} h
D^{\alpha+1} + O(h^2)`: the formula is of first order.


Higher Orders
-------------

Lubich (1986) replaced :math:`1 - \zeta` by the generating polynomial of
the backward differentiation formula of order :math:`p`,

.. math::

    \delta_p(\zeta) = \sum_{j=1}^{p} \frac{(1 - \zeta)^j}{j},
    \qquad \delta_p(e^{-t}) = t + O(t^{p+1}),

which is the series of :math:`-\ln \zeta = -\ln(1 - (1 - \zeta))`
truncated after :math:`p` terms. Then
:math:`\delta_p(e^{-t})^\alpha = t^\alpha (1 + O(t^p))`, and the weights
:math:`\omega_k`, the coefficients of the power series of
:math:`\delta_p(\zeta)^\alpha`, give a formula of order :math:`p`.
``fractional_weights(alpha, n, acc=p)`` computes them with J. C. P. Miller's
recurrence for the powers of a power series. For :math:`\alpha = 1`, they
are the coefficients of the backward differentiation formula itself.

The order holds for functions that vanish at the terminal with enough
derivatives, so that their continuation by zero is smooth. Any other
function has a jump at the terminal, and the error is of first order,
whatever :math:`p`:

.. code:: python

    for exponents in ([], None):
        errors = []
        for n in (81, 161, 321):
            x = np.linspace(0, 1, n)
            d = FractionalDiff(0, 0.5, h=x[1], acc=2, exponents=exponents)
            exact = sum(x[-1] ** (j - 0.5) / gamma(j + 0.5) for j in range(60))
            errors.append(abs(d(np.exp(x))[-1] - exact))
        print(np.log2(np.array(errors[:-1]) / errors[1:]))
    # [1.03 1.01]  without starting weights
    # [1.99 1.99]  with starting weights


Starting Weights
----------------

Lubich's remedy is a correction near the terminal. At each grid point
:math:`x_n = a + n h`, the formula gets a few more terms,

.. math::

    D^\alpha f(x_n) \approx h^{-\alpha} \Bigl( \sum_{k=0}^{n} \omega_k
    f(x_{n-k}) + \sum_{j=0}^{s-1} w_{n,j} f(x_j) \Bigr),

with *starting weights* :math:`w_{n,j}` chosen such that the formula is
exact for the powers :math:`(x - a)^q` of a set of exponents
:math:`q_0, \dots, q_{s-1}`: for each :math:`n`, a linear system with the
matrix :math:`(j^{q_m})`. A smooth function is its Taylor polynomial plus a
remainder that vanishes at the terminal with many derivatives; if the
formula is exact for the polynomial, only the remainder is approximated,
and for that the order :math:`p` holds. ``FractionalDiff`` takes the
integers below :math:`p + \lceil\alpha\rceil` by default. The extra
:math:`\lceil\alpha\rceil` keep the order :math:`p` at the first grid points
as well, where the error of a formula exact up to degree :math:`s - 1` is
:math:`O(h^{s - \alpha})`.

The right-hand side of this system is the difference between the derivative
of the power, :math:`\Gamma(q + 1) / \Gamma(q + 1 - \alpha)\, n^{q - \alpha}`,
and the sum :math:`\sum_k \omega_k (n - k)^q`. Both grow like
:math:`n^{q - \alpha}`, while their difference stays small: with floating
point numbers, none of its digits is left beyond a few hundred points, and
the recurrence for the weights :math:`\omega_k` loses digits as well.
``FractionalDiff`` therefore computes the weights, the sums and the
derivatives of the powers as integers in units of :math:`2^{-b}`, with as
many bits :math:`b` as the number of points needs, and rounds only the
difference. For integer exponents, the sums cost no multiplications:
:math:`n^q` is a combination of the binomial coefficients
:math:`\binom{n}{j}`, and the sum of the weights with :math:`\binom{n -
k}{j}` is the :math:`(j + 1)`-fold partial sum of the weights. For other
exponents, the sums are the digits of a product of two long integers.

The **Caputo** derivative needs no separate formula: its starting weights
make the formula exact for the Caputo derivatives of the powers, which are
zero for the integers below :math:`\lceil\alpha\rceil`. The Taylor
polynomial at the terminal is then removed without computing a derivative.

Solutions of fractional differential equations are often not smooth at the
terminal: the solution of :math:`D_C^\alpha y = -y` is the Mittag-Leffler
function :math:`E_\alpha(-t^\alpha) = \sum_j (-t^\alpha)^j /
\Gamma(j\alpha + 1)`, a series in powers :math:`t^{j\alpha}`. For such
functions, the exponents :math:`k + j\alpha` restore the order (the
``exponents`` argument). The price is the condition of the system for the
starting weights, which grows quickly with the number of exponents and when
they are close to each other; ``FractionalDiff`` refuses systems with a
condition number above :math:`10^{12}`.


Shifted Formulas and Stability
------------------------------

For space-fractional diffusion, :math:`u_t = D^\alpha u` with
:math:`1 < \alpha < 2`, the Grünwald-Letnikov formula fails. Its matrix has
the diagonal :math:`\omega_0 = 1`, positive, and the method of lines gives a
system with eigenvalues of positive real part: implicit time steps grow
without bound. Meerschaert and Tadjeran (2004) shifted the sum by one grid
point,

.. math::

    D^\alpha f(x) \approx h^{-\alpha} \sum_{k=0}^{n+1} \omega_k
    f(x - (k - 1) h),

which is still of first order, since its symbol is
:math:`e^{t}(1 - e^{-t})^\alpha = t^\alpha(1 + (1 - \frac{\alpha}{2}) t +
O(t^2))`. Now the diagonal is :math:`\omega_1 = -\alpha`. For
:math:`1 < \alpha < 2`, all other weights are positive, and since
:math:`\sum_k \omega_k = (1 - 1)^\alpha = 0`, they add up to less than
:math:`\alpha`. The matrix is diagonally dominant with a negative diagonal,
and by Gershgorin's theorem all its eigenvalues have negative real part,
also for the Riesz derivative, the sum of the left and right matrices. The
row of a point in the middle of a grid of eleven points shows this:

.. code:: python

    d = FractionalDiff(0, 1.5, h=1, shifted=True)
    print(d.matrix(11).toarray()[5, 3:8])
    # [ 0.0625  0.375  -1.5  1.  0. ]

The shift by :math:`p` grid points changes the term of first order to
:math:`(p - \alpha/2) t`. Tian, Zhou and Deng (2015) combined the shifts 1
and 0 with the weights :math:`\alpha/2` and :math:`1 - \alpha/2`, which
cancel it: the weighted and shifted Grünwald difference, of second order and
with a symmetric, negative definite matrix for the Riesz derivative
(``shifted=True, acc=2``). Both shifted formulas reach one grid point beyond
:math:`x`, and at the last grid point, beyond the grid; they assume that the
function vanishes there and at the terminal, as with homogeneous Dirichlet
conditions.


Cost
----

Every grid point depends on all points between it and the terminal, so the
matrix along an axis is a full triangle, and full for the Riesz derivative.
Applying it to an array with :math:`n` points along the axis takes
:math:`O(n^2)` operations for each line. The weights depend only on
:math:`k`, so the convolution could be done by the fast Fourier transform in
:math:`O(n \log n)`, and implicit time steps of time-fractional equations by
the fast convolution methods of Lubich and Schädle; ``FractionalDiff``
keeps to the plain matrices, which suffice for some thousand points.

The books of Oldham and Spanier, Podlubny and Diethelm cover the theory and
the numerical methods; :doc:`references` lists them with the papers of Lubich, of
Meerschaert and Tadjeran, and of Tian, Zhou and Deng.
