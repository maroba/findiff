=================
Non-Uniform Grids
=================

On a non-uniform grid, the spacing varies from point to point. The Taylor
ansatz of :doc:`finite-differences` still works, but the formulas change from
point to point, and they need more points to keep the accuracy order.

.. code:: python

    import numpy as np
    from findiff import Diff


Local Formulas
--------------

With the actual distances :math:`x_{k+j} - x_k` in place of :math:`j h`, the
Taylor expansion

.. math::

    f_{k+j} = \sum_{\alpha=0}^{\infty} \frac{(x_{k+j} - x_k)^\alpha}{\alpha!}\, f^{(\alpha)}(x_k)

leads to the linear system

.. math::

    \sum_{j \in A} c_{k,j}\, (x_{k+j} - x_k)^\alpha = n!\;\delta_{\alpha n},
    \qquad \alpha = 0, 1, \ldots, M-1,

for the weights of the :math:`n`-th derivative at the point :math:`x_k`,
:math:`f^{(n)}(x_k) \approx \sum_j c_{k,j} f_{k+j}`. The distances differ
from point to point, so every point has weights of its own. *findiff*
computes them when an array of coordinates is passed to ``Diff``: it groups
the points by the shape of their stencil and solves all systems of a group at
once.


Why More Points Are Needed
--------------------------

On a uniform grid, a centered stencil gains one order by symmetry
(:doc:`finite-differences`). On a non-uniform grid there is no symmetry, and
:math:`M` points give only the order :math:`M - n`. The classic three-point
formula for the second derivative,

.. math::

    f''(x_k) \approx \frac{2}{h_- + h_+}
    \left( \frac{f_{k+1} - f_k}{h_+} - \frac{f_k - f_{k-1}}{h_-} \right),
    \qquad h_\pm = |x_{k\pm 1} - x_k|,

is therefore only of first order. On a smoothly stretched grid, the spacing
of neighbors differs by :math:`\mathcal{O}(h^2)`, the first-order error terms
nearly cancel, and the formula still behaves like one of second order. On a
grid with irregular spacing, it does not:

.. list-table:: Observed order of the second derivative of sin(3x), interior points
    :header-rows: 1

    * - grid
      - three-point formula
      - *findiff*, ``acc=2``
    * - smoothly stretched
      - 2
      - 3 to 4
    * - randomly perturbed
      - 1
      - about 3

*findiff* therefore sizes the centered stencils on non-uniform grids like the
one-sided ones, with enough points to reach the order ``acc`` without
symmetry. The second derivative with ``acc=2`` uses five points in the
interior and four at the boundary, so the order 2 holds on any grid, even an
irregular one. In the interior it is usually even higher.

**Near the boundary**, the points too close to it for a centered stencil use
the stencil points closest to the boundary, including the boundary point.
This keeps the second derivative stable in time-dependent problems for
``acc=2`` and ``acc=4``, also on grids strongly clustered at the boundary,
such as Chebyshev grids; see :doc:`boundaries` for why stability depends on
the boundary stencils.


Smooth Grids
------------

A non-uniform grid can be thought of as a map :math:`x = x(s)` from a
uniform grid in :math:`s`. By the chain rule,

.. math::

    \frac{df}{dx} = \frac{1}{x'(s)}\, \frac{df}{ds},

and the error of a finite difference in :math:`x` behaves like the error of
one in :math:`s`. As long as the map is smooth, the accuracy order is that of
the uniform grid, with the *local* spacing in the role of :math:`h`: the
error is small where the grid is dense. This is why a grid that is dense where
the function changes quickly gains so much accuracy; see
:doc:`../gallery/boundary_layer` and :doc:`../gallery/hydrogen`.

Abrupt jumps in the spacing do not break the order of *findiff*'s formulas,
but they make the error constants larger. A smooth map from a uniform grid,
such as ``x = np.sinh(a * s)``, is the safe way to build a non-uniform grid.

Periodic Non-Uniform Grids
--------------------------

On a periodic axis with :math:`N` points :math:`x_0 < \dots < x_{N-1}` and
the period :math:`L`, the neighbors of a point near the end of the grid are
the first points shifted by :math:`L`: :math:`x_{N+k} = x_k + L`. Each point
takes the ``deriv + acc`` points around it, with these shifted positions,
and computes the weights from their actual distances as on any non-uniform
grid. There is no boundary, so all points get the accuracy order ``acc``.

The same remarks about smoothness apply across the end of the period: the
grid should be the image of a uniform periodic grid under a mapping
:math:`x(\xi)` with :math:`x(\xi + N) = x(\xi) + L`, such as
:math:`x = \xi - a \sin\xi` on :math:`[-\pi, \pi)`. See
:doc:`../gallery/periodic_peak`.

**Matrices** of operators on non-uniform grids are not symmetric, even with
``acc=2``. For eigenvalue problems, use ``eigs`` instead of ``eigsh``; see
:doc:`boundary-value-problems`.
