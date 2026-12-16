===============
Accuracy Orders
===============

.. image:: ../images/gallery/convergence.png
    :width: 700
    :align: center
    :alt: The error of the first and the second derivative against the grid spacing for four accuracy orders and for numpy.gradient

Every derivative operator has an accuracy order ``acc``. It says how the
error depends on the grid spacing :math:`h`: it is proportional to
:math:`h^{acc}`. With ``acc=2``, the default, a grid twice as fine gives a
quarter of the error; with ``acc=8`` it gives 1/256 of it.

The example computes the first and the second derivative of
:math:`e^{\sin x}` on grids from 17 to 1025 points and takes the largest
error on the whole grid, the boundary included. In the double logarithmic
plots each accuracy order is a straight line whose slope is the order. On
the finest grids the high orders stop improving: there the rounding errors
of the floating point numbers, amplified by the division by :math:`h` or
:math:`h^2`, are larger than the error of the scheme.

The accuracy order is given when the operator is applied (or when it is
defined), so one operator serves all orders.


Compared with ``numpy.gradient``
================================

``numpy.gradient`` is the tool at hand for a first derivative. The black
lines show what it does on the same grids.

For the **first derivative**, ``numpy.gradient`` with ``edge_order=2`` is
the same scheme as *findiff* with ``acc=2``: the two results agree to all
digits, and the dashed line lies on the blue one. With its default,
``edge_order=1``, the two points at the ends of the grid are only first
order accurate, and they set the largest error: on the finest grid it is
0.003 instead of 0.00003.

For the **second derivative**, ``numpy.gradient`` has to be applied twice.
That differentiates the error of the first step, which is not smooth at the
boundary, and costs an order there: with ``edge_order=2`` the largest error
falls only linearly with the grid spacing, and with the default it does not
fall at all. *findiff* builds the second derivative as one stencil and keeps
its order up to the boundary. On the finest grid the errors are 0.6
(``numpy.gradient``), 0.015 (with ``edge_order=2``) and 0.00002 (*findiff*
with ``acc=2``).

In the interior of the grid ``numpy.gradient`` is second order accurate in
all these cases. If only a first derivative with second order accuracy is
needed, it is enough; see :doc:`../comparison`.

.. literalinclude:: convergence.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`convergence.py <convergence.py>`. :doc:`../guides/basic-derivatives` explains accuracy orders.
