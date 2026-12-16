=====================
Operators as Matrices
=====================

.. image:: ../images/gallery/matrices.png
    :width: 640
    :align: center
    :alt: The matrices of second derivatives and Laplacians as coloured patterns

On a grid, a linear differential operator is a matrix that acts on the
vector of grid values. ``matrix()`` returns it as a SciPy sparse matrix, the
starting point for solving equations, for eigenvalue problems or for your
own time stepping.

The pictures show the nonzero entries, red for positive and blue for
negative ones. In one dimension the second derivative is a band. Its first
and last rows are different, because they hold the one-sided stencils at the
boundary; on a periodic grid these rows wrap around instead, and with a
higher accuracy order the band gets wider. In two dimensions the neighbors
along the second axis are far away in the vector of grid values, which gives
the side bands.

.. literalinclude:: matrices.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`matrices.py <matrices.py>`. :doc:`../guides/matrix-representation` explains matrix representations.
