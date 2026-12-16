===============
Accuracy Orders
===============

.. image:: ../images/gallery/convergence.png
    :width: 640
    :align: center
    :alt: The error of a second derivative against the grid spacing for four accuracy orders

Every derivative operator has an accuracy order ``acc``. It says how the
error depends on the grid spacing :math:`h`: it is proportional to
:math:`h^{acc}`. With ``acc=2``, the default, a grid twice as fine gives a
quarter of the error; with ``acc=8`` it gives 1/256 of it.

The example computes the second derivative of :math:`e^{\sin x}` on grids
from 17 to 1025 points and takes the largest error on the whole grid, the
boundary included. In the double logarithmic plot each accuracy order is a
straight line whose slope is the order. On the finest grids the high orders
stop improving at about :math:`10^{-9}`: there the rounding errors of the
floating point numbers, amplified by the division by :math:`h^2`, are larger
than the error of the scheme.

The accuracy order is given when the operator is applied (or when it is
defined), so one operator serves all orders.

.. literalinclude:: convergence.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`convergence.py <convergence.py>`. :doc:`../guides/basic-derivatives` explains accuracy orders.
