==============================
Calculus of Finite Differences
==============================

.. versionadded:: 0.16.4

Long before computers, finite differences were a calculus of their own, used
to interpolate tables of logarithms, to integrate tabulated data and to sum
series. Its operators are the shift :math:`E`, the forward, backward and
central differences :math:`\Delta`, :math:`\nabla` and :math:`\delta`, and
the average :math:`\mu`:

.. math::

    E f(x) = f(x + h), \quad \Delta = E - 1, \quad \nabla = 1 - E^{-1},

    \delta = E^{1/2} - E^{-1/2}, \quad
    \mu = \tfrac12 \left(E^{1/2} + E^{-1/2}\right).

Taylor's theorem connects them with the derivative: :math:`E = e^{hD}`. The
module ``findiff.calculus`` works with these operators, symbolically with
*SymPy*, and numerically on arrays:

.. code:: python

    import numpy as np
    from sympy import Rational, symbols

    from findiff import calculus

:doc:`../theory/difference-calculus` derives the formulas on this page.


Operators as Series
-------------------

``operator_series`` expresses an operator by a power series in another one.
Operators are strings or *SymPy* expressions in ``D``, ``E``, ``Delta``,
``Nabla``, ``delta`` and ``mu``, where ``D`` stands for :math:`hD`, the
derivative times the grid spacing. The derivative by forward differences is
:math:`hD = \ln(1 + \Delta)`:

.. code:: python

    calculus.operator_series("D", "Delta", order=4)
    # Delta - Delta**2/2 + Delta**3/3 - Delta**4/4

and the second derivative by central differences is
:math:`(hD)^2 = (2 \operatorname{arsinh}(\delta/2))^2`:

.. code:: python

    calculus.operator_series("D**2", "delta", order=6)
    # delta**2 - delta**4/12 + delta**6/90

Each truncated series is a finite difference formula. ``stencil`` writes it
out as weights of the values at the grid points, by their offsets:

.. code:: python

    calculus.stencil(calculus.operator_series("D", "Delta", order=3))
    # {0: -11/6, 1: 3, 2: -3/2, 3: 1/3}

    calculus.stencil(calculus.operator_series("D**2", "delta", order=4))
    # {-2: -1/12, -1: 4/3, 0: -5/2, 1: 4/3, 2: -1/12}

These are the forward stencil of the first derivative with four points and
the central stencil of the second derivative of fourth order, the same as
``coefficients(deriv=1, offsets=[0, 1, 2, 3])`` and
``coefficients(deriv=2, acc=4)`` give. Divide the weights by :math:`h^m` for
the :math:`m`-th derivative. Odd powers of :math:`\delta` reach halfway
between the grid points, as on :doc:`staggered grids <staggered-grids>`:

.. code:: python

    calculus.stencil("delta**3")
    # {-3/2: -1, -1/2: 3, 1/2: -3, 3/2: 1}


Interpolating Tables
--------------------

``DifferenceInterpolation`` interpolates values at equidistant points with
the classical formulas: Newton's forward and backward formulas, and the
central formulas of Stirling (even degrees) and Bessel (odd degrees). Each
point is interpolated by the polynomial through the nearest table points:

.. code:: python

    x = np.linspace(0, 1, 11)
    table = np.sin(x)
    f = calculus.DifferenceInterpolation(table, x0=0, h=0.1, formula="stirling")
    f(0.537) - np.sin(0.537)  # -9e-8, degree 4

    f = calculus.DifferenceInterpolation(table, x0=0, h=0.1, formula="bessel", degree=3)
    f(0.537) - np.sin(0.537)  # -1.1e-6

The formulas differ in the points they use. Newton's forward formula takes
the point below and the ones after it, the backward formula the point above
and the ones before it, and the central formulas the points around the
given one; near the ends of the table, all of them take the nearest points
inside. The differences are in ``f.table``: ``f.table[k]`` holds
:math:`\Delta^k y`. Arrays with more than one axis are interpolated along
the first axis.


Integrating Tables: Gregory's Formula
-------------------------------------

The trapezoidal rule integrates equidistant values to second order.
Gregory's formula adds corrections with the differences at both ends, up to
the order ``order``, and has the accuracy order ``order + 2``:

.. code:: python

    x = np.linspace(0, 1, 21)
    y = np.exp(x)
    h = x[1] - x[0]

    calculus.gregory(y, h, order=0) - (np.e - 1)  # 3.6e-4, the trapezoidal rule
    calculus.gregory(y, h, order=4) - (np.e - 1)  # 3.1e-10
    calculus.gregory(y, h, order=6) - (np.e - 1)  # 4.5e-13

Unlike Newton-Cotes formulas of high order, it changes only the weights of
the first and the last ``order`` points; ``gregory_weights(n, order)`` returns
them. It works along any axis of an array (``axis=-1`` by default).


Sums
----

The forward difference has an inverse, the indefinite sum: a function
:math:`F` with :math:`\Delta F = f`, as :math:`\int` inverts :math:`D`:

.. code:: python

    k, n = symbols("k n", positive=True)

    calculus.indefinite_sum(k**2, k)
    # k*(2*k**2 - 3*k + 1)/6, so that sum(j**2 for j < k) is this

The Euler-Maclaurin formula connects sums with integrals. It is exact for
polynomials, and an asymptotic series for other functions; for the
harmonic numbers:

.. code:: python

    calculus.euler_maclaurin(1 / k, k, 1, n, terms=1)
    # log(n) + 7/12 + 1/(2*n) - 1/(12*n**2)

The constant :math:`7/12` is not Euler's :math:`\gamma = 0.5772\ldots`
of the exact harmonic numbers: the series is asymptotic, and its error comes
from the first, large terms. Summed directly up to :math:`k = 9` and with the
formula from :math:`k = 10` on (with ``terms=3``), the harmonic numbers come out
to ten digits.


Difference Equations
--------------------

``solve_recurrence`` solves linear difference equations with constant
coefficients, written with the same operators. The Fibonacci numbers solve
:math:`(E^2 - E - 1)\,y = 0`:

.. code:: python

    fibonacci = calculus.solve_recurrence("E**2 - E - 1", initial={0: 0, 1: 1})
    [fibonacci.subs("k", i).simplify() for i in range(8)]
    # [0, 1, 1, 2, 3, 5, 8, 13]

A scheme for a differential equation is a difference equation, and its
exact solution shows how the scheme behaves. The oscillator
:math:`u'' + u = 0` with central differences becomes
:math:`(\delta^2 + h^2) u = 0`:

.. code:: python

    u = calculus.solve_recurrence(
        "delta**2 + 1/100", initial={0: 1, 1: Rational(199, 200)}
    )
    u  # a combination of the powers of the roots (199 ± i sqrt(399)) / 200

The roots :math:`e^{\pm i\theta}` have :math:`\cos\theta = 1 - h^2/2`: the
discrete oscillator has the frequency :math:`\theta / h`, a little more than
1, which is the dispersion error of the scheme (see
:doc:`../theory/fourier-analysis`). A right-hand side is passed as ``rhs``,
and backward differences work as well:

.. code:: python

    calculus.solve_recurrence("Nabla", k, rhs=k, initial={0: 0})
    # k*(k + 1)/2

The gallery example :doc:`../gallery/difference_calculus` shows the
interpolation formulas, Gregory's formula and the Euler-Maclaurin formula at
work, and :doc:`symbolic-schemes` derives schemes on symbolic grids.
