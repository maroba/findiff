==========================
The Curvature of a Surface
==========================

.. image:: ../images/gallery/curvature.png
    :width: 640
    :align: center
    :alt: An egg carton surface coloured by its Gaussian curvature

The Gaussian curvature of a surface :math:`z = f(x, y)` is

.. math::

    K = \frac{f_{xx} f_{yy} - f_{xy}^2}{\left(1 + f_x^2 + f_y^2\right)^2}

It is positive where the surface is curved like a ball, on hills and in
hollows, and negative where it is curved like a saddle. The mean curvature
is a similar expression. Both need all first and second partial
derivatives, including the mixed one, which is the product of the two first
derivative operators.

The surface in the picture is :math:`\sin x \sin y`. For a spherical cap of
radius 2 the same function returns :math:`K = 1/4` everywhere with an error
below :math:`2 \cdot 10^{-5}`.

.. literalinclude:: curvature.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`curvature.py <curvature.py>`. :doc:`../guides/basic-derivatives` explains higher and mixed derivatives.
