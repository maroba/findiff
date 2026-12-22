=================
Basic Derivatives
=================

*findiff* works in any number of dimensions. Here we demonstrate the basics
with 1D and 3D examples on uniform (equidistant) grids.

Setup
-----

.. code:: python

    import numpy as np
    from findiff import Diff, coefficients


Simple 1D Case
--------------

Suppose we want to compute the second derivative of
:math:`f(x) = \sin(x)` and :math:`g(x) = \cos(x)`:

.. math::

   \frac{d^2f}{dx^2} = -\sin(x) \quad \mbox{and}\quad \frac{d^2g}{dx^2} = -\cos(x)

.. code:: python

    x = np.linspace(0, 10, 100)
    dx = x[1] - x[0]
    f = np.sin(x)
    g = np.cos(x)

Construct the differential operator :math:`\frac{d^2}{dx^2}`:

.. code:: python

    d2_dx2 = Diff(0, dx) ** 2

Apply it:

.. code:: python

    result_f = d2_dx2(f)
    result_g = d2_dx2(g)

That's it! The result arrays have the same shape as the input and contain
the values of the second derivatives.


Finite Difference Coefficients
------------------------------

By default ``Diff`` uses second order accuracy. You can inspect the
finite difference coefficients:

.. code:: python

    coefficients(deriv=2, acc=2)

.. code:: python

    {'center': {'coefficients': [1.0, -2.0, 1.0],
                'offsets': array([-1,  0,  1]),
                'accuracy': 2},
     'forward': {'coefficients': [2.0, -5.0, 4.0, -1.0],
                 'offsets': array([0, 1, 2, 3]),
                 'accuracy': 2},
     'backward': {'coefficients': [-1.0, 4.0, -5.0, 2.0],
                  'offsets': array([-3, -2, -1,  0]),
                  'accuracy': 2}}

Higher accuracy orders are easy:

.. code:: python

    coefficients(deriv=2, acc=10)
    d2_dx2 = Diff(0, dx, acc=10) ** 2

The accuracy order can also be given for a single call. The operator itself
keeps its accuracy order:

.. code:: python

    d_dx = Diff(0, dx)
    d_dx(f, acc=6)    # this call uses accuracy order 6
    d_dx(f)           # accuracy order 2, as before

To change the accuracy order of an operator permanently, use
``set_accuracy``. It changes the operator object itself, so every expression
that contains this object changes with it:

.. code:: python

    laplace_like = d_dx**2 + 2 * d_dx
    d_dx.set_accuracy(4)    # laplace_like now uses accuracy order 4, too


Input Arrays and Axes
---------------------

Operators accept anything that NumPy can convert to an array, for example
nested lists:

.. code:: python

    Diff(0, 0.5)([0.0, 1.0, 4.0, 9.0])    # array([ 0.,  4.,  8., 12.])

Single precision input (``float32``, ``complex64``) gives a single precision
result; integers and double precision give double precision.

Axes can be counted from the end like in NumPy. ``Diff(-1, dx)`` is the
derivative along the last axis of whatever array it is applied to:

.. code:: python

    d_last = Diff(-1, dx)
    d_last(np.sin(x))                      # along axis 0 of a 1D array
    d_last(np.sin(x)[None, :] * np.ones((5, 1)))    # along axis 1 of a 2D array


Simple 3D Case
--------------

Differentiate :math:`f(x, y, z) = \sin(x) \cos(y) \sin(z)`:

.. code:: python

    x, y, z = [np.linspace(0, 10, 100)] * 3
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    f = np.sin(X) * np.cos(Y) * np.sin(Z)

Partial derivatives:

.. code:: python

    d_dx = Diff(0, dx)
    d_dz = Diff(2, dz)

Mixed partial derivative :math:`\frac{\partial^2 f}{\partial x \partial y}`:

.. code:: python

    d2_dxdy = Diff(0, dx) * Diff(1, dy)
    result = d2_dxdy(f)


General Linear Differential Operators
--------------------------------------

``Diff`` objects can be added and multiplied by numbers or arrays:

.. code:: python

    # Constant coefficients
    linear_op = Diff(0, dx)**2 + 2 * Diff(0, dx) * Diff(1, dy) + Diff(1, dy)**2

    # Variable coefficients
    linear_op = X * Diff(0, dx) + Y**2 * Diff(1, dy)

    result = linear_op(f)

Operators can also be negated, divided by numbers or arrays, and raised to
non-negative integer powers:

.. code:: python

    d_dx = Diff(0, dx)
    d_dy = Diff(1, dy)

    minus_d_dx = -d_dx                     # negation
    half_d_dx = d_dx / 2                   # division by a number ...
    scaled = (d_dx + d_dy) / (1 + X**2)    # ... or by an array
    identity = d_dx ** 0                   # the identity operator

A power of a single ``Diff`` is one higher derivative: ``Diff(0, dx)**2``
uses the stencils of the second derivative, and so does the product
``Diff(0, dx) * Diff(0, dx)`` of operators with the same settings. A power
of a sum applies the whole operator repeatedly instead, so
``(d_dx + d_dy)**2`` evaluates ``d_dx + d_dy`` twice. This is a valid
approximation, but less accurate than the expanded form, in particular
near the boundary:

.. code:: python

    # preferred over (d_dx + d_dy)**2
    op = d_dx**2 + 2 * d_dx * d_dy + d_dy**2


Grids That Are Too Small
------------------------

The stencils need a minimum number of grid points along the axis of the
derivative, which grows with the order of the derivative and the accuracy
order. If an array is too small, a ``GridSizeError`` is raised. It is a
``ValueError`` as well as an ``IndexError``:

.. code:: python

    from findiff import GridSizeError

    try:
        Diff(0, 0.1, acc=6)(np.arange(4.0))
    except GridSizeError as err:
        print(err)
