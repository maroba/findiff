========================
Stencils at the Boundary
========================

.. image:: ../images/gallery/stencils.png
    :width: 640
    :align: center
    :alt: The stencils of the Laplacian in the interior, at an edge and in a corner of the grid

A finite difference operator combines the values at a few neighboring grid
points. The pattern of these points with their weights is the stencil. In
the interior of the grid the Laplacian uses the well-known five point star.

At an edge of the grid there are no neighbors on one side, and in a corner
on two sides. Leaving these points out or lowering the accuracy there would
spoil the result on the whole grid, so *findiff* switches to one-sided
stencils of the same accuracy order. ``stencil()`` returns the stencils of
an operator for all positions on the grid, which is how the picture was
made. The ring marks the grid point at which the derivative is taken.

At the edge the point itself has the weight zero: the second derivative
along the edge contributes −2 and the one-sided second derivative across
the edge +2.

.. literalinclude:: stencils.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`stencils.py <stencils.py>`. :doc:`../api/stencils` documents stencils, also those you design yourself.
