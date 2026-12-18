======================
Peaks, Pits and Passes
======================

.. image:: ../images/gallery/critical_points.png
    :width: 640
    :align: center
    :alt: Contour map of a landscape with markers on its summits, hollows and passes

A landscape is given as heights on a grid. Its critical points are the
points where the gradient vanishes. The second derivatives decide what they
are: if the determinant of the Hessian matrix is negative, the point is a
pass (a saddle); otherwise it is a hollow or a summit, depending on the sign
of the curvature.

The example takes the gradient and the Hessian, the matrix of the second
derivatives, from the grid values with ``Gradient`` and ``Hessian``. Candidates are the grid points where the slope is smaller than
at all neighbors. One step of Newton's method with the Hessian moves each
candidate from the grid point to the critical point between the grid points
and discards the candidates that are no critical points.

The landscape here has three summits, three hollows and three passes. The
highest summit has the height 8.106 and the deepest hollow −6.551, which
are the known values for this function.

.. literalinclude:: critical_points.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`critical_points.py <critical_points.py>`. :doc:`../guides/vector-calculus` explains the gradient operator.
