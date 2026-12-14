===============
Vector Calculus
===============

*findiff* implements the standard vector calculus operations

.. math::

   \nabla\;, \quad \nabla \cdot\;, \quad \nabla^2\;, \quad \nabla \times

via the convenience classes ``Gradient``, ``Divergence``, ``Laplacian`` and
``Curl``, respectively.

Setup
-----

.. code:: python

    import numpy as np
    from findiff import Gradient, Divergence, Laplacian, Curl

    x, y, z = [np.linspace(0, 10, 100)] * 3
    dx, dy, dz = [c[1] - c[0] for c in (x, y, z)]
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    f = np.sin(X) * np.cos(Y) * np.sin(Z)


Gradient
--------

The gradient of a scalar field yields a vector field:

.. code:: python

    grad = Gradient(h=[dx, dy, dz])
    grad_f = grad(f)
    grad_f.shape  # (3, 100, 100, 100)


Laplacian
---------

The Laplacian of a scalar field yields a scalar field:

.. code:: python

    laplace = Laplacian(h=[dx, dy, dz])
    laplace_f = laplace(f)
    laplace_f.shape  # (100, 100, 100)

For non-uniform grids, pass coordinate arrays instead:

.. code:: python

    laplace = Laplacian(coords=[x, y, z])
    laplace_f = laplace(f)

A ``Laplacian`` is a differential operator like the sum of second derivatives
it stands for. It can be combined with other operators, converted to a matrix
and used as the left-hand side of a PDE:

.. code:: python

    from findiff import Diff, Identity

    helmholtz = Laplacian(h=[dx, dy, dz]) + 4 * Identity()
    helmholtz_f = helmholtz(f)

    Laplacian(h=[0.1, 0.1]).matrix((10, 10))    # sparse matrix


Divergence
----------

Define a vector field and compute its divergence:

.. code:: python

    g = np.array([f, 2*f, 3*f])  # shape: (3, 100, 100, 100)

    div = Divergence(h=[dx, dy, dz])
    div_g = div(g)
    div_g.shape  # (100, 100, 100)


Curl
----

The curl of a vector field yields another vector field:

.. code:: python

    curl = Curl(h=[dx, dy, dz])
    curl_g = curl(g)
    curl_g.shape  # (3, 100, 100, 100)

.. note::
   The curl is defined in two and three dimensions. In 2D it maps a vector
   field with two components to a scalar field, the z-component of the
   curl. Any other number of dimensions raises a ``ValueError``.


Accuracy Order and Periodic Grids
---------------------------------

All four operators accept the accuracy order ``acc``:

.. code:: python

    grad = Gradient(h=[dx, dy, dz], acc=4)
    laplace = Laplacian(h=[dx, dy, dz], acc=4)

All four operators pass any further keyword argument on to the underlying
``Diff`` operators, for example ``periodic=True`` for periodic grids:

.. code:: python

    xp = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    hp = xp[1] - xp[0]

    grad = Gradient(h=[hp, hp, hp], periodic=True)
    div = Divergence(h=[hp, hp, hp], periodic=True, acc=4)
    laplace = Laplacian(h=[hp, hp, hp], periodic=True)
