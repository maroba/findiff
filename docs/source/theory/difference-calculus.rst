==============================
Calculus of Finite Differences
==============================

Before finite differences served to solve differential equations on
computers, they were a calculus of their own: the tool to interpolate,
integrate and sum tables of values, developed by Newton, Stirling, Gregory,
Euler and Boole. Its central idea is to calculate with operators as with
numbers. This page derives the formulas that ``findiff.calculus`` provides
(:doc:`../guides/difference-calculus`), and shows that the stencils of
*findiff* are truncated power series of operators.

.. code:: python

    from findiff import calculus


Operators
---------

On a grid with spacing :math:`h`, the **shift** :math:`E f(x) = f(x + h)`
and the **differences**

.. math::

    \Delta = E - 1, \qquad
    \nabla = 1 - E^{-1}, \qquad
    \delta = E^{1/2} - E^{-1/2}

act on functions; the **average** :math:`\mu = \frac12(E^{1/2} + E^{-1/2})`
belongs to them. All of them are polynomials in :math:`E^{\pm 1/2}`, so they
commute, and any identity between functions of a number :math:`E` holds for
the operators as well. Taylor's theorem,

.. math::

    E f(x) = f(x + h) = \sum_{k=0}^\infty \frac{h^k}{k!} f^{(k)}(x)
    = e^{hD} f(x),

ties them to the derivative :math:`D`, for analytic functions. Therefore
every operator is a function of :math:`t = hD`:

.. math::

    \Delta = e^t - 1, \quad
    \nabla = 1 - e^{-t}, \quad
    \delta = 2 \sinh\frac{t}{2}, \quad
    \mu = \cosh\frac{t}{2}.

Inverting gives the derivative in terms of the differences,

.. math::

    hD = \ln(1 + \Delta) = -\ln(1 - \nabla)
    = 2 \operatorname{arsinh}\frac{\delta}{2},

and expanding these in power series gives all classical difference formulas
at once. ``calculus.operator_series`` does the expansions with *SymPy*.


Difference Formulas from Series
-------------------------------

The series

.. math::

    hD = \Delta - \frac{\Delta^2}{2} + \frac{\Delta^3}{3} - \frac{\Delta^4}{4}
    + \ldots

truncated after :math:`p` terms is the forward formula of accuracy order
:math:`p`: the first omitted term, :math:`(-1)^p \Delta^{p+1} / (p + 1)`, is
:math:`(-1)^p (hD)^{p+1} / (p + 1) + O(h^{p+2})`, which gives the leading
error term :math:`(-1)^p h^p f^{(p+1)} / (p + 1)` of the derivative. Writing
:math:`\Delta^k = (E - 1)^k` with the binomial theorem gives the weights:

.. code:: python

    calculus.stencil(calculus.operator_series("D", "Delta", order=3))
    # {0: -11/6, 1: 3, 2: -3/2, 3: 1/3}

The same weights come from the Taylor system that *findiff* solves
(:doc:`finite-differences`): both describe the unique formula that is exact
for polynomials up to the degree :math:`p`. For a higher derivative, the
series of :math:`(hD)^m = \ln(1 + \Delta)^m` starts with :math:`\Delta^m`.

Central formulas come from the series in :math:`\delta`. Since
:math:`\delta` is odd in :math:`t`, the series of even powers of :math:`hD`
contain only even powers of :math:`\delta`, which reach only grid points:

.. math::

    (hD)^2 = \delta^2 - \frac{\delta^4}{12} + \frac{\delta^6}{90}
    - \frac{\delta^8}{560} + \ldots

Two, three and four terms give the central second derivatives of the orders
4, 6 and 8: each term of :math:`\delta^{2j}` raises the order by two, which
is why central formulas gain two orders per pair of points. Odd powers of
:math:`hD` contain odd powers of :math:`\delta`, which reach the midpoints
between the grid points: they are the formulas of :doc:`staggered grids
<staggered-grids>`, :math:`hD = \delta - \delta^3/24 + 3\delta^5/640 - \ldots`
For the first derivative at a grid point, the factor :math:`\mu` averages
two midpoints, with :math:`\mu = \sqrt{1 + \delta^2/4}`:

.. math::

    hD = \mu\left(\delta - \frac{\delta^3}{6} + \frac{\delta^5}{30}
    - \frac{\delta^7}{140} + \ldots\right).

The error constants of the central formulas, :math:`1/12` for the second
derivative and :math:`1/6` for the first, are the second coefficients of
these series.


Interpolation
-------------

The shift by a fraction :math:`s` of a step is :math:`E^s`, and its series
in the differences are the classical interpolation formulas. With the
binomial series,

.. math::

    f(x_0 + s h) = (1 + \Delta)^s f_0
    = \sum_{k=0}^{\infty} \binom{s}{k} \Delta^k f_0,

**Newton's forward formula** (Gregory-Newton), and with
:math:`E^s = (1 - \nabla)^{-s}`,

.. math::

    f(x_0 + s h) = \sum_{k=0}^{\infty} \binom{s + k - 1}{k} \nabla^k f_0,

**Newton's backward formula**. Truncated after the degree :math:`m`, each is
the polynomial through :math:`m + 1` points: :math:`x_0, \ldots, x_m` for
the forward formula, :math:`x_{-m}, \ldots, x_0` for the backward one. The
error of the forward formula is

.. math::

    \binom{s}{m+1} h^{m+1} f^{(m+1)}(\xi),

with some :math:`\xi` between the points. The binomial coefficient is
smallest when :math:`s` lies in the middle of the points, which is the
reason for the central formulas: **Stirling's formula** with the points
:math:`x_{-r}, \ldots, x_r` around :math:`x_0` (even degree :math:`2r`),

.. math::

    f_s = f_0 + s\,\mu\delta f_0 + \frac{s^2}{2!}\delta^2 f_0
    + \frac{s(s^2 - 1)}{3!}\mu\delta^3 f_0
    + \frac{s^2(s^2 - 1)}{4!}\delta^4 f_0 + \ldots,

and **Bessel's formula** with the points :math:`x_{-r}, \ldots, x_{r+1}`
around the midpoint :math:`x_{1/2}` (odd degree :math:`2r + 1`),

.. math::

    f_s = \mu f_{1/2} + \left(s - \tfrac12\right)\delta f_{1/2}
    + \frac{s(s-1)}{2!}\mu\delta^2 f_{1/2}
    + \frac{(s - \frac12) s (s-1)}{3!}\delta^3 f_{1/2} + \ldots

Through the same points, all formulas give the same polynomial, so they
differ only in which points they take. ``DifferenceInterpolation`` takes
for each point the nearest table points that its formula uses, and moves
them inside the table near the ends. The degree should stay low: the
polynomial through many equidistant points oscillates near the ends (the
phenomenon of Runge), however smooth the function.


Integration: Gregory's Formula
------------------------------

The integral over one step is an operator as well:

.. math::

    \int_{x}^{x+h} f(\xi)\,d\xi = \frac{E - 1}{D} f(x)
    = h \frac{\Delta}{\ln(1 + \Delta)} f(x).

The function :math:`x / \ln(1 + x) = 1 + \frac{x}{2} - \frac{x^2}{12}
+ \frac{x^3}{24} - \frac{19 x^4}{720} + \ldots` has the **Gregory
coefficients**. Summing over the steps from :math:`x_0` to :math:`x_N`, the
differences telescope, and only the ends remain. Using backward differences
at the right end, so that no points outside are needed, gives **Gregory's
formula**:

.. math::

    \int_{x_0}^{x_N} f\,dx = h\Bigl[\tfrac12 f_0 + f_1 + \ldots + f_{N-1}
    + \tfrac12 f_N
    - \tfrac{1}{12}\left(\nabla f_N - \Delta f_0\right)
    - \tfrac{1}{24}\left(\nabla^2 f_N + \Delta^2 f_0\right)
    - \tfrac{19}{720}\left(\nabla^3 f_N - \Delta^3 f_0\right)
    - \ldots\Bigr].

It is the trapezoidal rule with corrections at the ends. With the
differences up to the order :math:`p`, the accuracy order is :math:`p + 2`;
the formula is exact for polynomials of the degree :math:`p`, and of the
degree :math:`p + 1` for even :math:`p`, by the symmetry of the two ends.
The weights in the interior stay one, unlike those of Newton-Cotes formulas
of high order, and they stay positive up to :math:`p = 7`; from :math:`p = 8`
on, some of the weights near the ends are negative, and noise in the data
is amplified.

.. code:: python

    calculus.gregory_weights(10, order=2) * 12
    # 4.5, 14, 11.5, 12, 12, 12, 12, 11.5, 14, 4.5


Sums: Euler-Maclaurin
---------------------

The indefinite sum :math:`\Delta^{-1}` inverts the forward difference, as
the integral inverts the derivative: :math:`F = \Delta^{-1} f` means
:math:`F(k + 1) - F(k) = f(k)`, so that
:math:`\sum_{k=a}^{b-1} f(k) = F(b) - F(a)`. For polynomials it is a
polynomial of one degree more; for :math:`2^k` it is :math:`2^k` itself, as
:math:`e^x` for the integral. In terms of the derivative (with :math:`h = 1`),

.. math::

    \Delta^{-1} = \frac{1}{e^{D} - 1}
    = D^{-1} - \frac12 + \sum_{j=1}^\infty \frac{B_{2j}}{(2j)!} D^{2j - 1},

with the Bernoulli numbers :math:`B_2 = 1/6`, :math:`B_4 = -1/30`,
:math:`B_6 = 1/42`, :math:`\ldots` Applied between the limits, this is the
**Euler-Maclaurin formula**

.. math::

    \sum_{k=a}^{b} f(k) = \int_a^b f\,dx + \frac{f(a) + f(b)}{2}
    + \sum_{j=1}^{J} \frac{B_{2j}}{(2j)!}
    \left(f^{(2j-1)}(b) - f^{(2j-1)}(a)\right) + R_J.

For polynomials, the series ends, and the formula is exact. Otherwise it is
asymptotic: the Bernoulli numbers grow like :math:`(2j)!/(2\pi)^{2j}`, so
the series diverges, but its first terms are very accurate if the
derivatives of :math:`f` are small at the limits. Read from right to left,
the formula gives the error of the trapezoidal rule: for periodic functions
over a period, all correction terms vanish, which is why the trapezoidal
rule is so accurate for them.


Difference Equations
--------------------

A linear difference equation with constant coefficients,
:math:`P(E)\,y = 0`, has the solutions :math:`y_k = z^k` for every root
:math:`z` of the **characteristic polynomial** :math:`P(z)`, and their
combinations (with :math:`k^j z^k` for a root of multiplicity
:math:`j + 1`). A finite difference scheme is such an equation, and its
roots tell how it behaves:

- A root with :math:`|z| > 1` grows exponentially: the scheme is unstable,
  unless the exact solution grows as well. This is how von Neumann's
  stability analysis and the stability of multistep methods are argued.
- A root :math:`z = e^{i\theta}` on the unit circle gives an oscillation with
  the frequency :math:`\theta / h`, which may differ from the exact one.

For the oscillator :math:`u'' + u = 0` with the central second difference,
:math:`(\delta^2 + h^2)\,u = 0`, the characteristic polynomial
:math:`z^2 - (2 - h^2) z + 1` has the roots :math:`e^{\pm i\theta}` with
:math:`\cos\theta = 1 - h^2/2`, so that

.. math::

    \theta = h + \frac{h^3}{24} + O(h^5):

the discrete oscillator is a little too fast, by a phase error of
:math:`h^3/24` per step. The same analysis for waves on a grid gives the
numerical dispersion of :doc:`fourier-analysis`. ``solve_recurrence``
solves such equations with *SymPy*, also with a right-hand side.

The classical books on the subject are those of Boole, Milne-Thomson and
Jordan; :doc:`references` lists them, together with modern accounts.
