====================================
Fourier Analysis and Compact Schemes
====================================

The accuracy order says how fast the error falls when the grid gets finer.
It does not say how well a scheme does on a given grid. Fourier analysis
answers that question: it measures how accurately a scheme differentiates
waves of each wavelength. It also explains numerical dispersion and why
compact schemes are so accurate.

.. code:: python

    import numpy as np
    from findiff import Diff, coefficients


The Modified Wavenumber
-----------------------

The derivative of a wave :math:`e^{ikx}` is :math:`ik\, e^{ikx}`. A centered
finite difference of the first derivative on a periodic grid also returns the
wave times a factor:

.. math::

    \frac{1}{h} \sum_j c_j\, e^{ik(x + jh)}
    = \frac{i}{h} \Big( \sum_{j > 0} 2 c_j \sin(jkh) \Big)\, e^{ikx}
    = i\, k'\, e^{ikx},

because the weights are antisymmetric. The scheme behaves as if the wave had
the *modified wavenumber*

.. math::

    k' h = \sum_{j > 0} 2 c_j \sin(jkh)

instead of :math:`k`. For ``acc=2``, :math:`k'h = \sin(kh)`; for ``acc=4``,
:math:`k'h = (8 \sin kh - \sin 2kh) / 6`. The product :math:`kh` is
:math:`2\pi` divided by the number of grid points per wavelength. For long
waves, :math:`k' \approx k`; the deviation starts at the power
:math:`(kh)^{p+1}`, which is the accuracy order again. For the shortest wave
on the grid, two points per wavelength, :math:`kh = \pi` and :math:`k' = 0`:
every centered scheme sees no slope at all.

The modified wavenumbers are the eigenvalues of the circulant matrix of the
operator (:doc:`boundaries`), so they describe the scheme exactly on a
periodic grid. For the second derivative, the symmetric weights give
:math:`-(k'h)^2 = \sum_j c_j \cos(jkh)`, e.g.
:math:`(k'h)^2 = 4 \sin^2(kh/2)` for ``acc=2``.

**Points per wavelength.** A useful measure of a scheme is how many grid
points per wavelength it needs for a given error. For a relative error of 1 %
in the first derivative:

.. list-table:: Points per wavelength for 1 % error in the first derivative
    :header-rows: 1

    * - scheme
      - points per wavelength
    * - ``acc=2``
      - 25.6
    * - ``acc=4``
      - 8.3
    * - ``acc=6``
      - 5.7
    * - ``acc=8``
      - 4.7
    * - ``acc=10``
      - 4.2
    * - compact, tridiagonal, ``acc=6``
      - 4.0
    * - compact, spectral-like
      - 2.6

Going from second to fourth order saves a factor of three in each direction,
27 in three dimensions. Beyond that, the gains shrink.

The accuracy order is not the only way to use the points of a stencil.
*Dispersion-relation-preserving* stencils (Tam and Webb, 1993) keep a lower
order and choose the remaining weights such that :math:`k'h` stays close to
:math:`kh` up to a given wavenumber, in the least squares sense. The seven-point
stencil of fourth order with :math:`kh \le \pi/2` needs 4.1 points per
wavelength for 1 % error, where the standard seven-point stencil of sixth
order needs 5.7 (``Diff(..., optimized=7, acc=4)``, see
:doc:`../guides/coefficients-and-stencils`).
:doc:`../gallery/modified_wavenumber` shows the curves, and
:doc:`../gallery/short_waves` the error for a concrete function.


Numerical Dispersion
--------------------

In the advection equation :math:`u_t + c\,u_x = 0`, every wave travels with
the speed :math:`c`. With a finite difference for :math:`u_x`, a wave with
wavenumber :math:`k` travels with :math:`c\, k'/k` instead, slower the
shorter it is. A pulse, which consists of many wavelengths, falls apart: its
short waves lag behind and appear as wiggles behind the pulse. This
*numerical dispersion* is the typical error of centered schemes in wave
problems, and Fourier analysis predicts it exactly.
:doc:`../gallery/dispersion` shows it for several schemes.

Upwind schemes are not symmetric, and their modified wavenumber is complex:
for the first derivative, the imaginary part of :math:`k'` makes a wave decay
as it travels. This *numerical dissipation* damps the short waves that a
centered scheme would let wander off with the wrong speed. The functions in
``findiff.analysis`` (:doc:`../guides/analysis`) compute the symbol and the
modified wavenumber of any operator with constant coefficients, the leading
term of its truncation error and its modified equation (Vichnevetsky and
Bowles, 1982; Warming and Hyett, 1974).


Compact Schemes
---------------

Explicit schemes reach higher orders only with wider stencils. Compact
(implicit) schemes couple the derivatives at neighboring points as well:

.. math::

    \sum_{l} \alpha_l\, f'_{k+l} = \frac{1}{h} \sum_j c_j\, f_{k+j}.

The classic example by Lele (1992) is

.. math::

    \frac{1}{3} f'_{k-1} + f'_k + \frac{1}{3} f'_{k+1}
    = \frac{14}{9}\, \frac{f_{k+1} - f_{k-1}}{2h}
    + \frac{1}{9}\, \frac{f_{k+2} - f_{k-2}}{4h},

of sixth order with a five-point right-hand side, where an explicit scheme
needs seven points. The weights follow from Taylor expansions of both sides,
as in :doc:`finite-differences`, with the moments of the left-hand side added
to the conditions. Its modified wavenumber is

.. math::

    k'h = \frac{\frac{14}{9} \sin kh + \frac{1}{18} \sin 2kh}{1 + \frac{2}{3} \cos kh}.

The denominator is what makes compact schemes accurate for short waves: it
lifts the curve towards the exact one where explicit schemes bend down
early. *findiff* computes exactly this:

.. code:: python

    n = 32
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    f = np.sin(6 * x)

    # at x = 0 the exact derivative is 6; the scheme returns k' instead
    d_dx = Diff(0, h, periodic=True, compact=3, acc=6)
    d_dx(f)[0] * h      # 1.1763, the modified wavenumber k'h

    kh = 6 * h
    (14 / 9 * np.sin(kh) + np.sin(2 * kh) / 18) / (1 + 2 / 3 * np.cos(kh))   # 1.1763

**Applying a compact scheme** means solving a linear system with the banded
matrix of the left-hand side for the derivatives at all points of a line. The
matrix is the same for all lines, so *findiff* factorizes it once with a
sparse LU decomposition and reuses the factors. The cost per point is still
proportional to the bandwidth.

**At the boundary**, *findiff* uses one-sided compact schemes of lower order
(Visbal and Gaitonde, 2002), so that the boundary does not spoil the
interior.

**On staggered grids** the right-hand side takes the values halfway
between the points of the left-hand side. The Taylor conditions are the same,
with half-integer offsets, and the tridiagonal scheme of sixth order has
:math:`\alpha = 9/62` (Lele, 1992, section 4.1):

.. math::

    \alpha f'_{k-1} + f'_k + \alpha f'_{k+1}
    = a\, \frac{f_{k+1/2} - f_{k-1/2}}{h} + b\, \frac{f_{k+3/2} - f_{k-3/2}}{3h},
    \qquad a = \frac{63}{62},\ b = \frac{17}{62}.

Its modified wavenumber,

.. math::

    k'h = \frac{2a \sin\frac{kh}{2} + \frac{2b}{3} \sin\frac{3kh}{2}}{1 + 2\alpha \cos kh},

does not vanish at :math:`kh = \pi`, where it is
:math:`(2a - \tfrac{2b}{3}) / (1 - 2\alpha) \approx 2.61`: the staggered
schemes differentiate the shortest wave on the grid, which every centered
scheme on the points themselves maps to zero (see
:doc:`../gallery/staggered_compact`). The same conditions with
``deriv=0`` give the compact interpolation to the midpoints, with
:math:`\alpha = 3/10` at sixth order.

**Spectral-like schemes** do not use all free weights for a high order.
Following Lele, *findiff* imposes only the order ``acc`` and chooses the
remaining weights such that the modified wavenumber stays close to the exact
one up to a wavenumber as large as possible
(``Diff(..., compact=5, acc=4, spectral=True)``). The result resolves waves
with as few as about 2.6 points per wavelength, at the price of a lower
formal order. :doc:`../guides/compact-fd` explains the options.
