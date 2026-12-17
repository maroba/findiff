==========================
Finite Difference Formulas
==========================

A finite difference formula approximates a derivative of a function by a
weighted sum of its values at neighboring grid points. This page derives the
weights for any derivative and any set of points, and the error of the
result.

.. code:: python

    import numpy as np
    from findiff import Diff, coefficients


Functions on a Grid
-------------------

On an equidistant grid, the continuous variable :math:`x` is replaced by the
grid points

.. math::

    x_i = x_0 + i\,h, \qquad i = 0, 1, \ldots, N-1,

with the grid spacing :math:`h`, and a function by its values
:math:`f_i = f(x_i)`:

.. figure:: ../images/func_on_grid.png
    :align: center
    :alt: A function sampled on an equidistant grid

In several dimensions, each axis has its own grid, and the values carry one
index per axis, :math:`f_{ijk} = f(x_i, y_j, z_k)`.


The Taylor Ansatz
-----------------

The :math:`n`-th derivative at the grid point :math:`x_k` is approximated by
a linear combination of values at the points :math:`x_{k+j}`, where the
*offsets* :math:`j` run over a set :math:`A` of integers:

.. math::

    f^{(n)}(x_k) \approx \frac{1}{h^n} \sum_{j \in A} c_j\, f_{k+j}.

The set of offsets is the *stencil*. A symmetric stencil, here with the
offsets :math:`-1, 0, 1`, is used in the interior of the grid:

.. figure:: ../images/stencil_1d_center.png
    :align: center
    :alt: A centered stencil with three points

At the boundary, there are no points on one side, and a one-sided stencil
like this forward stencil with the offsets :math:`0, 1, 2, 3` is used instead:

.. figure:: ../images/stencil_1d_forward.png
    :align: center
    :alt: A forward stencil with four points

To find the weights :math:`c_j`, insert the Taylor expansion of :math:`f`
around :math:`x_k`,

.. math::

    f_{k+j} = \sum_{\alpha=0}^{\infty} \frac{(j h)^\alpha}{\alpha!}\, f^{(\alpha)}(x_k),

into the sum:

.. math::

    \frac{1}{h^n} \sum_{j \in A} c_j\, f_{k+j}
    = \sum_{\alpha=0}^{\infty} \underbrace{\Big(\sum_{j \in A} c_j\, j^\alpha\Big)}_{m_\alpha}
      \frac{h^{\alpha - n}}{\alpha!}\, f^{(\alpha)}(x_k).

The sum is the :math:`n`-th derivative if the *moments* :math:`m_\alpha` of
the weights vanish, except :math:`m_n = n!`. A stencil with :math:`M` points
has :math:`M` weights, enough to satisfy the conditions for
:math:`\alpha = 0, \ldots, M-1`:

.. math::

    \sum_{j \in A} c_j\, j^\alpha = n!\;\delta_{\alpha n},
    \qquad \alpha = 0, 1, \ldots, M-1.

The matrix of this linear system, with the entries :math:`j^\alpha`, is a
Vandermonde matrix. It is invertible whenever the offsets are distinct, so
there is exactly one formula for every derivative and every set of at least
:math:`n + 1` points.

For the second derivative on the offsets :math:`-1, 0, 1`, the system and its
solution are

.. math::

    \begin{pmatrix} 1 & 1 & 1 \\ -1 & 0 & 1 \\ 1 & 0 & 1 \end{pmatrix}
    \begin{pmatrix} c_{-1} \\ c_0 \\ c_1 \end{pmatrix}
    = \begin{pmatrix} 0 \\ 0 \\ 2 \end{pmatrix},
    \qquad
    f''(x_k) \approx \frac{f_{k-1} - 2 f_k + f_{k+1}}{h^2}.

``coefficients`` solves the system, for the centered and the one-sided
stencils of a given accuracy order or for any offsets:

.. code:: python

    coefficients(deriv=2, acc=2)["center"]
    # weights 1, -2, 1 at the offsets -1, 0, 1, accuracy order 2

    coefficients(deriv=2, acc=2)["forward"]
    # weights 2, -5, 4, -1 at the offsets 0, 1, 2, 3, accuracy order 2

**How findiff computes the weights.** The Vandermonde matrix is notoriously
ill-conditioned: for wide one-sided stencils its condition number exceeds
:math:`10^{16}` from about 13 points on, and Gaussian elimination in floating
point loses all digits. *findiff* therefore solves the system in exact
rational arithmetic, with the algorithm of Björck and Pereyra for Vandermonde
systems, and rounds only the result. With ``symbolic=True``, the weights are
returned as exact fractions.


Accuracy Order and Error
------------------------

The first moment that does not vanish determines the error. If
:math:`m_\alpha = 0` for all :math:`\alpha < n + p` except :math:`\alpha = n`,
but :math:`m_{n+p} \neq 0`, then

.. math::

    \frac{1}{h^n} \sum_{j \in A} c_j\, f_{k+j} - f^{(n)}(x_k)
    = \underbrace{\frac{m_{n+p}}{(n+p)!}}_{C}\; h^p\, f^{(n+p)}(x_k)
      + \mathcal{O}(h^{p+1}).

The exponent :math:`p` is the *accuracy order*: halving the grid spacing
divides the error by :math:`2^p`. The number :math:`C` is the *error
constant* of the stencil. For the three-point second derivative, the
moments are :math:`m_3 = 0` and :math:`m_4 = 2`, so

.. math::

    \frac{f_{k-1} - 2 f_k + f_{k+1}}{h^2} - f''(x_k)
    = \frac{h^2}{12}\, f^{(4)}(x_k) + \mathcal{O}(h^4).

This is easy to check:

.. code:: python

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    f = np.sin(3 * x)

    error = (Diff(0, h) ** 2)(f) - (-9 * f)
    error[50] / (h**2 / 12 * 81 * np.sin(3 * x[50]))     # 1.0000

**Why centered stencils gain an order.** :math:`M` points can fix the
moments up to :math:`\alpha = M - 1`, which in general leaves the order
:math:`p = M - n`. For a centered stencil, the weights of an even derivative
are symmetric and those of an odd derivative antisymmetric, so every second
moment vanishes by symmetry. The first moment that survives is then one
order higher. The three-point second derivative is of order 2, not 1, and a
centered stencil needs one point less than a one-sided one of the same order.
*findiff* uses

.. math::

    M_\text{center} = 2 \left\lfloor \frac{n+1}{2} \right\rfloor - 1 + p

points for a centered stencil of the :math:`n`-th derivative with accuracy
order :math:`p`, and one more for a one-sided stencil if :math:`n` is even.
Only even accuracy orders are offered, because the centered stencils only
reach those.

**One-sided stencils are less accurate.** Their accuracy order is the same,
but their error constants are much larger:

.. list-table:: Error constant of the one-sided stencil divided by that of the centered one
    :header-rows: 1

    * - accuracy order
      - 2
      - 4
      - 6
      - 8
    * - first derivative
      - 2
      - 6
      - 20
      - 70
    * - second derivative
      - 11
      - 68.5
      - 363
      - 1782

For the second derivative, the forward stencil above has
:math:`m_4 = -22`, so its error is :math:`-\tfrac{11}{12} h^2 f^{(4)}`,
eleven times that of the centered stencil. :doc:`boundaries` discusses what
this means at the edges of a grid, and :doc:`../gallery/error_along_grid`
shows it.


Higher Orders
-------------

With growing accuracy order, the stencils get wider and the weights converge.
For the first derivative, the centered weights approach

.. math::

    c_{\pm j} \to \pm \frac{(-1)^{j+1}}{j},

the weights of an "infinitely accurate" formula, which is the spectral
derivative on a periodic grid. The weights fall off only slowly with the
distance, so a derivative of high order depends on values far away.
:doc:`../gallery/coefficients` shows the weights for derivatives up to the
fourth order, and :doc:`fourier-analysis` what the order buys for waves.

The accuracy order describes how fast the error falls as :math:`h \to 0`, not
how small it is on a given grid. Two effects limit it in practice:

- The error constant contains the derivative :math:`f^{(n+p)}`, which grows
  fast with :math:`p` for functions with short wavelengths. A high order only
  pays off if the function is resolved well; see :doc:`fourier-analysis`.
- Rounding errors and noise in the data are multiplied by the weights and
  divided by :math:`h^n`. They grow as the grid gets finer, and they grow with
  the accuracy order, because the weights get larger. See
  :doc:`../gallery/convergence` and :doc:`../gallery/noisy_data`.
