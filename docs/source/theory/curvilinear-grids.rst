=================
Curvilinear Grids
=================

A curvilinear grid is the image of a uniform grid under a smooth mapping.
Each grid point has *computational* coordinates
:math:`\xi = (\xi_1, \dots, \xi_n)`, equally spaced along the axes of the
arrays, and *physical* coordinates :math:`x(\xi)`. Finite differences are
taken in :math:`\xi`, where the grid is uniform; the chain rule turns them
into derivatives in :math:`x`. This page explains how, and why the form of
the equations matters.

Metric Terms
------------

The Jacobian matrix of the mapping,

.. math::

    A_{ij} = \frac{\partial x_i}{\partial \xi_j},

has the determinant :math:`J = \det A`, the volume of a grid cell divided by
the volume of a computational cell. Its inverse holds the *metric terms*
:math:`\partial \xi_j / \partial x_i`, and the chain rule gives

.. math::
    :label: chain-rule

    \frac{\partial f}{\partial x_i}
    = \sum_j \frac{\partial \xi_j}{\partial x_i}
      \frac{\partial f}{\partial \xi_j}.

*findiff* computes :math:`A` from the coordinate arrays with the same finite
differences as the derivatives, inverts it at every point and applies
:eq:`chain-rule`. The mapping does not have to be known as a formula; the
coordinates of the grid points are enough. The mapping must be invertible
(:math:`J \ne 0`, so grid lines do not cross) and smooth: like on a
non-uniform grid (see :doc:`non-uniform-grids`), the error then behaves
like the error on the uniform grid in :math:`\xi`, with the local size of
the cells in the role of :math:`h`, and the accuracy order is ``acc``
(for the Laplacian next to a boundary, see below).

For a polar grid :math:`x = r\cos\varphi`, :math:`y = r\sin\varphi` with
spacings :math:`\Delta r, \Delta\varphi`, the determinant is
:math:`J = r\,\Delta r\,\Delta\varphi`, the area of the cell.

Conservation Form
-----------------

The metric terms satisfy the *metric identities*

.. math::
    :label: metric-identities

    \sum_j \frac{\partial}{\partial \xi_j}
    \Big( J \frac{\partial \xi_j}{\partial x_i} \Big) = 0
    \qquad \text{for each } i.

With them, the chain rule can be written as a divergence in the
computational coordinates,

.. math::

    \frac{\partial f}{\partial x_i}
    = \frac{1}{J} \sum_j \frac{\partial}{\partial \xi_j}
      \Big( J \frac{\partial \xi_j}{\partial x_i} f \Big),

the *conservation form*. Both forms are the same for exact derivatives,
but not for finite differences. In conservation form, the sum of
:math:`J\, \nabla\cdot F` over the grid is a telescoping sum of fluxes
through the boundary, as for the exact divergence theorem, so the discrete
operator conserves what the equation conserves. *findiff* writes the
divergence and the Laplacian in this form:

.. math::

    \nabla\cdot F = \frac{1}{J} \sum_j \frac{\partial}{\partial \xi_j}
    \Big( J \sum_i \frac{\partial \xi_j}{\partial x_i} F_i \Big),
    \qquad
    \nabla^2 u = \frac{1}{J} \sum_{j,k} \frac{\partial}{\partial \xi_j}
    \Big( J g^{jk} \frac{\partial u}{\partial \xi_k} \Big),

with :math:`g^{jk} = \sum_i (\partial\xi_j/\partial x_i)(\partial\xi_k/\partial x_i)`.
In the Laplacian, the terms with :math:`j = k` are differenced from the
grid points to the midpoints between them and back, as on a
:doc:`staggered grid <staggered-grids>`: with ``acc=2`` this gives the
three-point stencil :math:`\big(a_{i+1/2}(u_{i+1} - u_i) - a_{i-1/2}(u_i -
u_{i-1})\big)/h^2` along each axis, without the odd-even decoupling of two
first derivatives in a row. On a rectangular grid, the result is the
standard 5-point Laplacian.

The coefficients :math:`J g^{jk}` stand inside the outer derivative, which
divides a change of their error from one grid point to the next by the
spacing. The error of metric terms of the order ``acc`` changes in this way
next to a boundary, where one-sided stencils take over from the centered
ones, and the Laplacian would lose an order there. It therefore takes these
coefficients from differences of the order ``acc + 2`` (on grids with enough
points for them), and with ``acc=2`` it is of second order at all grid
points. From ``acc=4`` on, the derivatives to the first midpoints have
one-sided stencils, too, and the Laplacian is one order less accurate on the
``acc - 1`` grid lines next to a boundary that is not periodic, like
:class:`~findiff.DivGrad` on a rectangular grid. The solution of a boundary
value problem keeps the order ``acc``.

Free-Stream Preservation
------------------------

Do the discrete metric terms satisfy :eq:`metric-identities`? If not, the
divergence of a constant field is not zero: a uniform flow, the simplest
solution of the equations of fluid dynamics, is disturbed by the grid
alone. In 2D, :math:`J\,\partial\xi/\partial x` is the adjugate of
:math:`A`, for example :math:`J\,\partial\xi_1/\partial x_1 = \partial x_2 /
\partial\xi_2`, and :eq:`metric-identities` reads

.. math::

    \delta_1 \delta_2 x_2 - \delta_2 \delta_1 x_2 = 0,

where :math:`\delta_j` is the finite difference along axis *j*. Differences
along different axes commute, so this holds exactly: on any 2D grid,
``grid.divergence`` of a constant field is zero up to round-off. In 3D, the
adjugate consists of products of two derivatives, and the discrete product
rule does not hold exactly; the identities are then only satisfied up to the
truncation error, :math:`O(h^{acc})`. Special forms of the metric terms
(Thomas and Lombard 1979) restore them exactly in 3D.

Periodic Axes
-------------

A computational axis can be periodic, like the angle of a polar grid. The
physical coordinates are then periodic functions along it, and the
derivatives in :math:`\xi` wrap around as on any periodic grid. A grid that
is periodic in a *physical* coordinate, such as a channel that repeats in
:math:`x`, has coordinates that grow by the period at each wrap.
``CurvilinearGrid`` does not handle such grids; in one dimension, they are
:doc:`periodic non-uniform grids <non-uniform-grids>`, for which
:class:`~findiff.Diff` takes the ``period``.
