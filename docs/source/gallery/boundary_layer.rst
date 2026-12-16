======================================
A Boundary Layer on a Non-Uniform Grid
======================================

.. image:: ../images/gallery/boundary_layer.png
    :width: 640
    :align: center
    :alt: Derivative of a boundary layer profile on a uniform and on a clustered grid

The profile :math:`1 - e^{-x/0.01}` rises within a layer of thickness 0.01
at the wall :math:`x = 0` and is flat everywhere else, as the velocity of a
fluid does near a wall. A uniform grid of 41 points on :math:`[0, 1]` has
less than one point inside the layer, and the derivative at the wall comes
out as 71 instead of 100.

A grid with the same number of points that crowd towards the wall resolves
the layer. *findiff* takes the coordinates of the grid points instead of a
spacing and computes the finite difference coefficients for every point from
the actual distances to its neighbors. The largest error of the derivative
drops from 29 to 0.008.

.. literalinclude:: boundary_layer.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`boundary_layer.py <boundary_layer.py>`. :doc:`../guides/non-uniform-grids` explains non-uniform grids.
