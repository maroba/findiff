==========================
Coefficients and Stencils
==========================

A finite difference approximates a derivative by a weighted sum of function
values at neighboring grid points. The weights are the finite difference
*coefficients*, the pattern of grid points with their weights is the
*stencil*. *findiff* computes both for you whenever you apply an operator,
and it gives you access to them, for instance to write your own solver in a
compiled language or to check a scheme from a paper.

.. code:: python

    import numpy as np
    from findiff import Diff, Stencil, coefficients


Finite Difference Coefficients
==============================

``coefficients`` returns the coefficients for a derivative of any order and
an accuracy order on a uniform grid with spacing one. For the second
derivative with second order accuracy:

.. code:: python

    coefficients(deriv=2, acc=2)

There are three schemes: ``center`` for the interior of the grid and
``forward`` and ``backward`` for the points near the two ends, where there
are no neighbors on one side. Each scheme has the ``offsets`` of the grid
points from the point where the derivative is taken, the ``coefficients``
at these points and the ``accuracy`` order:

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

For a grid with spacing :math:`h`, divide the coefficients by
:math:`h^2` (in general by :math:`h` to the power of the derivative order).

With ``symbolic=True`` the coefficients are exact fractions:

.. code:: python

    coefficients(deriv=2, acc=4, symbolic=True)["center"]

.. code:: python

    {'coefficients': [-1/12, 4/3, -5/2, 4/3, -1/12],
     'offsets': [-2, -1, 0, 1, 2],
     'accuracy': 4}

Instead of an accuracy order you can choose the grid points yourself. The
accuracy order of the resulting scheme is then computed:

.. code:: python

    coefficients(deriv=2, offsets=[-2, 1, 0, 2, 3, 4, 7], symbolic=True)

.. code:: python

    {'coefficients': [187/1620, -122/27, 9/7, 103/20, -13/5, 31/54, -19/2835],
     'offsets': [-2, 1, 0, 2, 3, 4, 7],
     'accuracy': 5}

Interpolation Weights
---------------------

.. versionadded:: 0.17.0

With ``deriv=0``, the weights interpolate the function itself at the point
of the offset 0 from the grid points at the given offsets. Half-integer
offsets give the value at a midpoint, as on a staggered grid:

.. code:: python

    coefficients(deriv=0, offsets=[-1.5, -0.5, 0.5, 1.5], symbolic=True)

.. code:: python

    {'coefficients': [-1/16, 9/16, 9/16, -1/16],
     'offsets': [-3/2, -1/2, 1/2, 3/2],
     'accuracy': 4}

The accuracy order is the number of points: the weights are exact for
polynomials of degree up to three here, and the error falls like
:math:`h^4`. Interpolation needs the offsets; an accuracy order alone, or
offsets that contain 0, where the value needs no stencil, raise a
``ValueError``.

Dispersion-Optimized Stencils
-----------------------------

.. versionadded:: 0.17.0

The standard stencils use all their points for the highest accuracy order.
Tam and Webb (1993) proposed to keep a lower order and to spend the remaining
weights on the short waves instead: they minimize the error of the modified
wavenumber (see :doc:`analysis`) for wavenumbers :math:`kh` up to
``max_wavenumber``, :math:`\pi/2` by default.
``findiff.coefs.optimized_coefficients`` computes such weights for any
derivative and offsets:

.. code:: python

    from findiff.coefs import optimized_coefficients

    result = optimized_coefficients(1, offsets=[-3, -2, -1, 0, 1, 2, 3], acc=4)
    result["coefficients"][4:]   # [0.79926643, -0.18941314, 0.02651995]
    result["accuracy"]           # 4

The weights at the negative offsets are the same with opposite sign. These are
the weights of Tam and Webb. ``Diff(..., optimized=7, acc=4)``
uses them in the interior of the grid (and the usual one-sided stencils of
order 4 near a non-periodic boundary):

.. code:: python

    d_dx = Diff(0, dx, periodic=True, optimized=7, acc=4)

With a relative error of 1 % in the modified wavenumber, the optimized
seven-point stencil resolves waves down to 4.1 points per wavelength, the
standard seven-point stencil of order 6 only down to 5.7
(:func:`findiff.analysis.resolving_efficiency`). For smooth functions on fine
grids, where the accuracy order counts, the standard stencil is more
accurate; optimized stencils pay off for waves that are resolved by few
points, as in acoustics. The gallery example
:doc:`../gallery/modified_wavenumber` compares them with the other schemes.


The Stencils of an Operator
===========================

Every operator has a ``stencil`` method that returns its stencils for a
grid of a given shape. Take the two-dimensional Laplacian:

.. code:: python

    x = y = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = X**3 + Y**3

    laplacian = Diff(0, h) ** 2 + Diff(1, h) ** 2
    stencils = laplacian.stencil(f.shape)

In the interior of the grid the stencil is the five point star:

.. image:: ../images/laplace2d.png
    :width: 400
    :align: center

Near the boundary *findiff* switches to one-sided stencils of the same
accuracy order, for example in a corner:

.. image:: ../images/stencil_laplace2d_corner.png
    :width: 400
    :align: center

``stencils.data`` holds the stencils for all positions on the grid. The keys
say where a grid point lies along each axis: ``"L"`` at the lower end,
``"C"`` in the interior, ``"H"`` at the higher end. ``stencils.data[("C", "C")]``
is the stencil of the interior, ``stencils.data[("L", "L")]`` the one of the
corner at the origin. The values include the grid spacing:

.. code:: python

    stencils.data[("C", "C")]

.. code:: python

    {(-1, 0): 10000.0, (0, -1): 10000.0, (0, 0): -40000.0, (0, 1): 10000.0, (1, 0): 10000.0}

A stencil set can also be evaluated at a single grid point:

.. code:: python

    stencils.apply(f, (100, 100))  # the corner: 12, the Laplacian of x**3 + y**3

The gallery example :doc:`../gallery/stencils` draws the stencils in the
interior, at an edge and in a corner. For operators on a staggered grid, the
offsets of the stencils are half-integers (see
:doc:`staggered-grids`). Compact schemes have no stencils, since each of their
derivatives couples all points along the axis; ``matrix()`` gives their
matrix instead.


Stencils of Your Own
====================

The ``Stencil`` class computes the coefficients for grid points that you
choose, in any number of dimensions. You describe the operator by a
dictionary of partial derivatives. Each key is a tuple with the order of the
derivative along each axis, each value is the factor in front of the
derivative. So ``{(2, 0): 1, (0, 2): 1}`` is the Laplacian in two
dimensions, :math:`\partial^2/\partial x^2 + \partial^2/\partial y^2`, and
``{(2, 1, 1): 4}`` would be :math:`4\,\partial^4/\partial x^2 \partial y \partial z`.

The usual five point stencil of the Laplacian:

.. code:: python

    offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(1, 1))

    stencil.values    # {(0, 0): -4.0, (1, 0): 1.0, (-1, 0): 1.0, (0, 1): 1.0, (0, -1): 1.0}
    stencil.accuracy  # 2

The same operator from the diagonal neighbors only:

.. image:: ../images/laplace2d-x.png
    :width: 400
    :align: center

.. code:: python

    offsets = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=(1, 1))

    stencil.values    # {(0, 0): -2.0, (1, 1): 0.5, (-1, -1): 0.5, (1, -1): 0.5, (-1, 1): 0.5}

A mixed derivative :math:`\partial^2/\partial x \partial y` on the nine
points of a square; the coefficients that vanish are left out:

.. code:: python

    from itertools import product

    offsets = list(product([-1, 0, 1], repeat=2))
    stencil = Stencil(offsets, {(1, 1): 1}, spacings=(1, 1))

    stencil.values    # {(-1, -1): 0.25, (-1, 1): -0.25, (1, -1): -0.25, (1, 1): 0.25}

With more points the accuracy order rises. Nine points on a line give a
second derivative of eighth order:

.. code:: python

    stencil = Stencil(list(range(-4, 5)), {(2,): 1}, spacings=(1,))

    stencil.accuracy  # 8

To apply a stencil, pass the grid spacing and call it with exactly one of
``at`` (a single grid point) and ``on`` (several points, given as one slice
per axis or as a boolean mask):

.. code:: python

    offsets = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    stencil = Stencil(offsets, {(2, 0): 1, (0, 2): 1}, spacings=h)

    stencil(f, at=(50, 50))    # 6, the Laplacian of x**3 + y**3 at (0.5, 0.5)

    # all interior points
    laplace_f = stencil(f, on=(slice(1, -1), slice(1, -1)))

    # the same with a boolean mask
    mask = np.zeros(f.shape, dtype=bool)
    mask[1:-1, 1:-1] = True
    laplace_f = stencil(f, on=mask)

With ``on``, the result has the shape of ``f`` and is zero at the points
that were not selected. A stencil that reaches outside of the grid raises an
``IndexError``.

The API reference of :doc:`../api/stencils` and :doc:`../api/coefs` has all
options.
