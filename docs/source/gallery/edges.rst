=================
Edges in an Image
=================

.. image:: ../images/gallery/edges.png
    :width: 640
    :align: center
    :alt: An image, the size of its gradient and its Laplacian

An image is an array of brightness values, and its edges are the places
where the brightness changes fast. The size of the gradient is large on the
edges and close to zero elsewhere, whatever the direction of the edge. The
Laplacian is positive on the dark side of an edge and negative on the bright
side; the edge is where it changes its sign.

The grid spacing is one pixel. The background gets brighter from left to
right at a constant rate. That is no edge: it leaves no trace in the
Laplacian and almost none in the gradient.

.. literalinclude:: edges.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`edges.py <edges.py>`. :doc:`../guides/vector-calculus` explains gradient and Laplacian.
