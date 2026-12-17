===============
Getting Started
===============

This page takes about ten minutes. It shows how to define derivatives, how
to apply them to arrays and how to control their accuracy. The
:doc:`../guides/index` goes into the details of every topic.


Installation
============

.. code-block:: shell

    pip install --upgrade findiff

*findiff* needs NumPy, SciPy and SymPy. For GPU support, install JAX or
CuPy as well; see :doc:`../guides/gpu-backends`.


A First Derivative
==================

Sample a function on a grid:

.. code-block:: python

    import numpy as np

    x = np.linspace(-np.pi, np.pi, 31)
    dx = x[1] - x[0]
    f = np.sin(x)

The derivative :math:`\partial/\partial x` along axis 0 of the array, with
the grid spacing ``dx``, is

.. code-block:: python

    from findiff import Diff

    d_dx = Diff(0, dx)

``d_dx`` is an operator. Apply it to the array like a function:

.. code-block:: python

    df_dx = d_dx(f)

The result has the same shape as ``f``. It is the cosine, also at the two
ends of the grid, where *findiff* uses one-sided formulas:

.. image:: ../scripts/get_started_plot_1.png
    :width: 520
    :align: center
    :alt: The sine on a grid and its derivative computed with findiff


Higher and Mixed Derivatives
============================

Higher derivatives are powers, mixed derivatives are products:

.. code-block:: python

    d2_dx2 = Diff(0, dx) ** 2  # second derivative

For a two-dimensional array, axis 1 is the second coordinate:

.. code-block:: python

    x = y = np.linspace(0, 1, 50)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(X) * np.cos(Y)

    d_dx = Diff(0, dx)
    d_dy = Diff(1, dy)

    d2f_dxdy = (d_dx * d_dy)(f)  # the mixed derivative

``indexing="ij"`` makes axis 0 the :math:`x` axis and axis 1 the :math:`y`
axis. This works the same way for arrays with any number of dimensions.


General Operators
=================

Operators combine with ``+``, ``-``, ``*`` and with numbers or arrays as
coefficients, the way you write the math. The Laplacian, a linear
combination with constant coefficients:

.. code-block:: python

    laplacian = d_dx**2 + d_dy**2
    laplace_f = laplacian(f)

An operator with coefficients that vary over the grid,
:math:`x\,\partial^2/\partial x^2 + y^2\,\partial/\partial y`:

.. code-block:: python

    operator = X * d_dx**2 + Y**2 * d_dy
    result = operator(f)

Products of operators are applied one after the other:
:math:`(\partial_x - \partial_y)(\partial_x + \partial_y) = \partial_x^2 - \partial_y^2`
is

.. code-block:: python

    product = (d_dx - d_dy) * (d_dx + d_dy)


Accuracy
========

The default accuracy order is 2: the error falls with the square of the grid
spacing. Ask for any even order with ``acc``, when you define the operator
or when you apply it:

.. code-block:: python

    d_dx = Diff(0, dx, acc=4)
    df_dx = d_dx(f)

    df_dx = Diff(0, dx)(f, acc=6)

The accuracy order holds on the whole grid, at the boundary as well. The
gallery example :doc:`../gallery/convergence` shows how fast the error falls
for each order, compared with ``numpy.gradient``.


Other Grids
===========

For a **non-uniform** grid, pass the coordinates instead of the spacing:

.. code-block:: python

    x = np.cumsum(np.linspace(0.01, 0.1, 40))  # points that get farther apart
    d_dx = Diff(0, x)
    df_dx = d_dx(np.sin(x))

For a **periodic** axis, say so. The last grid point is then a neighbor of
the first one, so leave out the end point of the period:

.. code-block:: python

    x = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    d_dx = Diff(0, x[1] - x[0], periodic=True)
    df_dx = d_dx(np.sin(x))

:doc:`../guides/grids` has more on both.


Vector Calculus
===============

Gradient, divergence, curl and Laplacian are ready-made. They take the grid
spacings of all axes:

.. code-block:: python

    from findiff import Gradient, Laplacian

    x = y = z = np.linspace(0, 1, 30)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    f = np.sin(X) * np.cos(Y) * Z

    grad_f = Gradient(h=[h, h, h])(f)  # shape (3, 30, 30, 30)
    laplace_f = Laplacian(h=[h, h, h])(f)


Where to Go Next
================

- The :doc:`../gallery` has complete programs with pictures, from
  derivatives of measured data to vibrating drums.
- The :doc:`../guides/index` explains every topic: grids, accuracy, compact
  schemes, error estimates, coefficients and stencils, matrices, GPUs and
  differential equations.
- :doc:`../comparison` says when *findiff* is the right tool and when
  another one serves you better.
- The :doc:`../api/index` lists all classes and functions.
