========================
Derivatives of Functions
========================

When a function can be evaluated anywhere, the step of a finite difference
is free, and choosing it well becomes the main question: a large step
suffers from the truncation error of the stencil, a small one from the
round-off error of the function values. This page explains how
:func:`~findiff.derivative` chooses the step, how it estimates the error,
and the two refinements that get past the limit: Ridders' extrapolation and
the complex step. For the usage, see :doc:`../guides/derivatives-of-functions`;
the picture is in the gallery example :doc:`../gallery/step_size`.


Truncation Against Round-Off
----------------------------

A stencil of accuracy order :math:`p` for the :math:`n`-th derivative,

.. math::

    D_h f(x) = \frac{1}{h^n} \sum_k w_k\, f(x + k h),

has the truncation error :math:`C\, h^p f^{(n+p)}(x)`, by
:doc:`finite-differences`. But the computer does not know :math:`f(x + kh)`
exactly: each value carries a relative round-off error of about the machine
precision :math:`\varepsilon \approx 2.2 \cdot 10^{-16}`, and the stencil
divides these errors by :math:`h^n`. The total error is about

.. math::

    E(h) \approx |C|\, h^p\, |f^{(n+p)}| + \frac{\varepsilon}{h^n} \sum_k |w_k|\, |f(x + kh)|.

The first term falls with :math:`h`, the second grows. Their sum is
smallest where both are of the same size, at

.. math::

    h_\ast \sim \varepsilon^{1/(p+n)}, \qquad E(h_\ast) \sim \varepsilon^{p/(p+n)},

if the derivatives of :math:`f` are of the size of :math:`f` itself. For the
central difference of the first derivative, :math:`p = 2` gives the step
:math:`h_\ast \approx 6 \cdot 10^{-6}` and an error of about
:math:`4 \cdot 10^{-11}`: two thirds of the digits survive. A higher order
allows a larger step and keeps more digits, :math:`p = 6` about six
sevenths of them. A higher derivative loses more: for :math:`n = 2` and
:math:`p = 2`, only half of the digits are left.

:func:`~findiff.derivative` takes :math:`h = \varepsilon^{1/(p+n)}
\max(|x|, 1)`. The factor :math:`\max(|x|, 1)` keeps the step relative to
the point, since a step smaller than :math:`\varepsilon |x|` would not
change :math:`x` at all. The steps of the gallery example confirm the
scaling:

.. code-block:: python

    import numpy as np
    from findiff import derivative

    for h in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
        result = derivative(np.exp, 1.0, step=h)
        print(f"{h:.0e}  {abs(result.value - np.e) / np.e:.1e}")

.. code-block:: text

    1e-02  1.7e-05
    1e-04  1.7e-09
    1e-06  2.2e-11
    1e-08  4.5e-09
    1e-10  3.3e-07

The error falls like :math:`h^2` down to :math:`h \approx 10^{-6}`, then
grows like :math:`1/h`. The default step, :math:`6.1 \cdot 10^{-6}`, gives
the relative error :math:`8.4 \cdot 10^{-12}`.

The points :math:`x + kh` must be floating point numbers. If
:math:`x + kh` were rounded, the function would be evaluated next to the
points of the stencil, which matters as soon as the step is small against
:math:`|x|`. The step is therefore rounded to a multiple of the distance
between the floating point numbers at the stencil, so that all its points
are exact.

The model assumes that :math:`f` is computed to full precision. A function
that is itself the result of an iteration or a numerical integration, with
a relative error :math:`\delta \gg \varepsilon`, needs :math:`\delta` in
place of :math:`\varepsilon`, and a larger step: give it with ``step``.


Estimating the Error
--------------------

With the default step, :func:`~findiff.derivative` evaluates the stencil
twice, with the steps :math:`h` and :math:`2h`. Their truncation errors are
:math:`C h^p f^{(n+p)}` and :math:`2^p` times that, so

.. math::

    D_{2h} f - D_h f \approx (2^p - 1)\, C\, h^p f^{(n+p)},

and :math:`|D_{2h} f - D_h f| / (2^p - 1)` estimates the truncation error
of :math:`D_h f`; this is the idea of Richardson extrapolation, used for the
estimate only. To it, the estimate adds the round-off term
:math:`\varepsilon \sum_k |w_k| |f(x+kh)| / h^n` from the computed values.
A function may also round its argument before it uses it: :math:`\cos 3x`
computes :math:`3x` with a relative error :math:`\varepsilon`, and its
value responds with its slope, by :math:`\varepsilon |x| |f'(x)|`. Far from
the origin, this is more than the round-off of the value itself. The
estimate therefore adds :math:`\varepsilon |x| |f'| \sum_k |w_k| / h^n`,
with the slope taken from the values of the stencil.
The sum is an estimate, not a bound, but it is rarely too small: in the
gallery example, it was never below the actual error, and typically 4
times above it.

.. code-block:: python

    result = derivative(np.exp, 1.0)
    print(f"{abs(result.value - np.e):.1e}  {result.error:.1e}")

.. code-block:: text

    2.3e-11  2.1e-10


Ridders' Method
---------------

Richardson extrapolation removes the leading error term by combining two
steps. Ridders (1982) repeats it for a whole sequence of steps,

.. math::

    h_i = h_0 / c^i, \qquad i = 0, 1, 2, \ldots,

with :math:`c = 1.4` and the start :math:`h_0 = 0.1 \max(|x|, 1)`, in the
scheme of Neville: :math:`T_{i,0} = D_{h_i} f`, and

.. math::

    T_{i,j} = \frac{c^{q_j}\, T_{i,j-1} - T_{i-1,j-1}}{c^{q_j} - 1}

removes the error term :math:`h^{q_j}`. The expansion of a central stencil
holds only even powers, :math:`q_j = p, p + 2, p + 4, \ldots`, that of a
one-sided stencil all of them, :math:`q_j = p, p + 1, \ldots`. Each new
step adds a row to the tableau; each entry estimates its error by its
distance from its two neighbours, :math:`T_{i,j-1}` and :math:`T_{i-1,j-1}`.
The entry with the smallest estimate is the result.

The early steps are large, so their values carry little round-off, and the
extrapolation removes their large truncation error. As the steps shrink,
the round-off grows until the extrapolation stops improving: the method
stops when the newest entry on the diagonal differs from the one before by
more than twice the best error so far, and after 12 steps at the latest.
Its error estimate is bounded below by ten times the round-off of the
values, since the extrapolation amplifies it. A start step for which the
function is not finite, for example the logarithm near 0, is halved until
the values are finite.

.. code-block:: python

    result = derivative(np.exp, 1.0, richardson=True)
    print(f"{abs(result.value - np.e):.1e}  {result.error:.1e}")

.. code-block:: text

    7.5e-15  4.6e-13

The result is close to the machine precision, at a cost of up to 12
stencils instead of 2. *Numerical Recipes* (Press et al., Section 5.7)
presents the method as the routine ``dfridr``.


Checking the Scale
------------------

The start :math:`h_0 = 0.1 \max(|x|, 1)` presumes that the function is
smooth over a tenth of the distance to the origin. For :math:`\sin x` at
:math:`x = 250` it is not: the first step is 25, four periods of the sine.
The central difference is :math:`\cos x \, \sin h / h`, which oscillates
with :math:`h` and tends to 0 for large steps, so the entries of the
tableau have nothing to do with the derivative, but they agree with each
other, and the error estimate is small. Nothing in the tableau tells.

The plain difference does, since its step is smaller by four orders of
magnitude. :func:`~findiff.derivative` therefore computes the stencil of
order 2 for the steps :math:`h_\ast = \varepsilon^{1/(2+n)} \max(|x|, 1)`
and :math:`\sqrt 2\, h_\ast`, which gives a second value of the derivative
with its truncation error :math:`\tau` and its round-off :math:`\rho`, as
above, and accepts the extrapolation if the two values differ by less than
:math:`10\, (\tau + \rho)`. This check costs 2 stencils.

If the function varies on the scale :math:`L` instead of
:math:`s = \max(|x|, 1)`, the plain step is too large for it by the factor
:math:`s / L`, and

.. math::

    \frac{\tau}{\rho} \approx \left( \frac{s}{L} \right)^{2+n}.

Where :math:`\tau > 10^{(2+n)/2} \rho`, the scale of the function is
shorter than :math:`s` by more than half a decade, and the plain
difference is repeated for the scales :math:`s/10, s/100, \ldots`, at most
9 times, down to the scale for which :math:`\tau` has fallen like
:math:`h^2` from the scale before and no longer exceeds this limit. This
is the scale of the function, to half a decade, and the plain value there
is as accurate as a plain difference can be. Where it contradicts the
extrapolation, Ridders' method starts again with
:math:`h_0 = 0.1\, s / 10^k` for this scale, and for the following ones
if the plain value contradicts again, as long as :math:`h_0` is larger
than the plain step. This also finds a kink or a singularity that is
closer to :math:`x` than the first steps. Where no start agrees with the
plain value, the first extrapolation is returned with an error estimate
that is not smaller than the distance between the two.

.. code-block:: python

    for x in [1.0, 250.0, 1e4, 1e6]:
        result = derivative(np.sin, x, richardson=True)
        print(f"{x:9.1f}  {abs(result.value - np.cos(x)):.1e}  {result.error:.1e}")

.. code-block:: text

          1.0  4.9e-15  1.2e-13
        250.0  1.7e-15  5.7e-13
      10000.0  3.1e-13  1.1e-10
    1000000.0  5.7e-12  1.1e-08

Without the check, the errors of the last three lines are 0.26, 0.96 and
0.94, with estimates between :math:`4 \cdot 10^{-6}` and 0.02. The cost
grows by 2 stencils for each decade between :math:`s` and :math:`L`, and
by the second extrapolation.

The two steps of the plain difference have the ratio :math:`\sqrt 2` and
not 2: if the step is a multiple of the period of a periodic function, so
is the double step, both differences vanish, and the function would pass
for a constant.

The check has limits:

- It reaches down to the scale :math:`10^{-9} \max(|x|, 1)`; below, the
  steps are too close to the distance between floating point numbers.
- A feature that no point of any stencil touches stays invisible:
  :math:`e^{-(x - c)^2}` with :math:`c = 10^7` vanishes in floating point
  numbers at all points that the steps reach from :math:`x = c + 0.3`, and
  the result is 0 with the error estimate 0.
- For a function with noise above the machine precision, :math:`\tau` grows
  towards small steps instead of falling, no scale fits, and the result is
  the extrapolation with the large steps, as it should be; but the search
  costs 18 stencils. A ``step`` avoids it: with a given step, the
  extrapolation starts there and is not checked.
- The plain method, without ``richardson=True``, does not search: its
  step is too large for a function that varies on a much shorter scale
  than :math:`\max(|x|, 1)`, the more so the higher the order.


The Complex Step
----------------

For a function that is analytic and accepts complex arguments, the Taylor
series in an imaginary step :math:`ih` reads

.. math::

    f(x + ih) = f(x) + ih\, f'(x) - \frac{h^2}{2} f''(x) - \frac{i h^3}{6} f'''(x) + \ldots,

so that for real :math:`x` and real :math:`f`

.. math::

    f'(x) = \frac{\operatorname{Im} f(x + ih)}{h} + \frac{h^2}{6} f'''(x) + \ldots

(Squire and Trefethen, 1998). No two function values are subtracted, so
there is no cancellation, and the step can be as small as
:math:`h = 10^{-20}`, which makes the truncation error vanish below the
round-off: the result is exact to the last digit. With
``method="complex"``, :func:`~findiff.derivative` uses this formula.

.. code-block:: python

    print(derivative(np.exp, 1.0, method="complex").value == np.e)

.. code-block:: text

    True

The function must be complex-analytic as written in code: operations like
``abs``, comparisons of the argument, or a conversion to ``float`` break the
imaginary part. ``np.abs`` returns the modulus of a complex number, which
has no imaginary part, and the derivative of :math:`|x|` at 0.5 comes out
as 0 instead of 1:

.. code-block:: python

    print(derivative(np.abs, 0.5, method="complex").value)

.. code-block:: text

    0.0

Lyness and Moler (1967) generalized the idea to derivatives of any order,
by Cauchy's integral formula on a circle in the complex plane;
:func:`~findiff.derivative` uses the complex step for the first derivative
only.


Several Variables
-----------------

:func:`~findiff.functions.gradient` and :func:`~findiff.functions.jacobian`
apply the stencil along one variable at a time, each with a step relative
to that variable, and return one error estimate per entry. A central
stencil of order :math:`p` for the first derivative has :math:`p` points
away from the centre, so a gradient in :math:`m` variables costs
:math:`p\, m` evaluations, twice that for the error estimate.

:func:`~findiff.functions.hessian` uses the central stencil of the second
derivative on the diagonal and, for the mixed derivatives, the product of
two stencils of the first derivative,

.. math::

    \frac{\partial^2 f}{\partial x_i \partial x_j} \approx \frac{1}{h_i h_j}
    \sum_{k, l} w_k\, w_l\, f(x + k h_i e_i + l h_j e_j),

which has the same order :math:`p` and :math:`p^2` points. The step follows
the rule above with :math:`n = 2`. The result is symmetric by construction.
