====================
Where the Error Sits
====================

.. image:: ../images/gallery/error_along_grid.png
    :width: 720
    :align: center
    :alt: The relative error of a derivative at every grid point for four accuracy orders

The first derivative of :math:`e^x` is computed on 41 points in
:math:`[0, 2]`. All derivatives of :math:`e^x` are :math:`e^x`, so the
relative error of each stencil is the same everywhere, and the panels show
which stencil is used where.

Inside the grid, the stencils are centered. Near the boundary there are no
neighbors on one side. By default, *findiff* uses one-sided stencils of the
same accuracy order there (left panel). They keep the order, but their error
constants are larger: the error at the boundary points is 2, 7, 23 and 85
times larger than inside for ``acc=2``, 4, 6 and 8. The higher the order, the
more points are affected: one-sided stencils are used at :math:`acc/2` points
at each end.

With ``boundary="centered"`` (right panel), the points next to the boundary
use the widest centered stencil that fits instead: the second point a
stencil of second order, the third one of fourth order, and so on. Only the
boundary point itself keeps its one-sided stencil. The second point has the
error of ``acc=2``, :math:`4 \cdot 10^{-4}`, whatever the accuracy order, but
these stencils keep time-dependent problems stable, see
:doc:`boundary_stability`.

.. literalinclude:: error_along_grid.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`error_along_grid.py <error_along_grid.py>`.
:doc:`stencils` shows the stencils at an edge and in a corner and
:doc:`../theory/boundaries` explains the error constants.
