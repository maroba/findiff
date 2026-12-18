===============
Vector Calculus
===============

*findiff* implements the standard vector calculus operations

.. math::

   \nabla\;, \quad \nabla \cdot\;, \quad \nabla^2\;, \quad \nabla \times

via the convenience classes ``Gradient``, ``Divergence``, ``Laplacian`` and
``Curl``, respectively. For second derivatives and vector fields, there are
also ``Hessian``, ``Jacobian``, ``VectorLaplacian``,
``DirectionalDerivative`` and ``Biharmonic``.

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


Hessian and Jacobian
--------------------

The Hessian of a scalar field is the matrix of its second derivatives,
:math:`H_{ij} = \partial_i \partial_j f`, with the shape ``(N, N, ...)``:

.. code:: python

    from findiff import Hessian, Jacobian

    x = y = np.linspace(0, 1, 81)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(X) * np.exp(Y)

    H = Hessian(h=[h, h], acc=4)(f)
    H.shape  # (2, 2, 81, 81)
    np.abs(H[0, 1] - np.cos(X) * np.exp(Y)).max()  # 2.6e-08

The diagonal uses the second derivatives, the other entries two first
derivatives one after the other, and ``H[0, 1]`` and ``H[1, 0]`` are the
same array. At each grid point, the eigenvalues of the Hessian tell minima,
maxima and saddle points apart; :doc:`../gallery/critical_points` uses them.

The Jacobian of a vector field :math:`\mathbf{v}` with any number of
components is :math:`J_{ij} = \partial_j v_i`, of shape ``(M, N, ...)``. Each
row is the gradient of one component:

.. code:: python

    J = Jacobian(h=[h, h], acc=4)([X * Y, X**2 - Y**2, X])
    J.shape  # (3, 2, 81, 81)


Divergence of a Tensor Field
----------------------------

``Divergence`` also takes a tensor field :math:`T_{ij}` of shape
``(M, N, ...)`` and returns the vector field :math:`\sum_j \partial_j T_{ij}`,
the form in the equations of motion of continua, :math:`\nabla \cdot
\sigma` for a stress tensor :math:`\sigma`:

.. code:: python

    sigma = np.array([[X**2, X * Y], [X * Y, Y**2]])
    Divergence(h=[h, h])(sigma)  # [3 X, 3 Y], shape (2, 81, 81)

So the divergence of the Jacobian of a vector field is its vector Laplacian.


Vector Laplacian
----------------

``VectorLaplacian`` applies the Laplacian to each Cartesian component of a
vector field, which is :math:`\nabla (\nabla \cdot \mathbf{v}) - \nabla
\times \nabla \times \mathbf{v}`. Its ``matrix(shape)`` is block diagonal,
one Laplacian per component, for the flattened field:

.. code:: python

    from findiff import VectorLaplacian

    v = np.array([X**2 * Y, X * Y**3])
    VectorLaplacian(h=[h, h])(v)  # [2 Y, 6 X Y]
    VectorLaplacian(h=[h, h]).matrix(X.shape).shape  # (13122, 13122)


Directional Derivative
----------------------

``DirectionalDerivative(direction, h=...)`` is :math:`\mathbf{n} \cdot
\nabla`. The direction has one component per axis, a number or an array,
and is scaled to unit length unless ``normalize=False``:

.. code:: python

    from findiff import DirectionalDerivative

    d = DirectionalDerivative([1, 1], h=[h, h], acc=4)
    d(f)  # (f_x + f_y) / sqrt(2)

    radial = DirectionalDerivative([X, Y], h=[h, h], normalize=False)
    radial(f)  # x f_x + y f_y

Like the ``Laplacian``, it is an operator: it has a ``matrix``, combines
with other operators and goes into a ``PDE``, for instance as a Neumann
condition along an oblique direction.


Biharmonic Operator
-------------------

``Biharmonic`` is :math:`\nabla^4 = \nabla^2 \nabla^2`, which appears in the
bending of plates, :math:`\nabla^4 w = q / D`, and in the Stokes flow in
terms of a stream function. It uses the fourth derivative along each axis
and the mixed derivatives :math:`2 \partial_i^2 \partial_j^2`:

.. code:: python

    from findiff import Biharmonic, BoundaryConditions, PDE

    B = Biharmonic(h=[h, h], acc=4)
    B(X**2 * Y**2)  # 8 everywhere

The plate equation needs two boundary conditions on each side. For a
simply supported plate, :math:`w = 0` and :math:`\nabla^2 w = 0` on the
boundary, it splits into two Poisson problems, :math:`\nabla^2 m = q / D`
and :math:`\nabla^2 w = m`, both with zero boundary values. For a square
plate of side 1 under a uniform load:

.. code:: python

    from findiff import Laplacian

    bc = BoundaryConditions(X.shape)
    bc[0, :] = bc[-1, :] = bc[:, 0] = bc[:, -1] = 0
    laplace = Laplacian(h=[h, h], acc=4)

    load = np.ones_like(X)  # q / D
    m = PDE(laplace, load, bc).solve()
    w = PDE(laplace, m, bc).solve()
    w[40, 40]  # 0.0040624, the classical value is 0.00406 q a^4 / D

``B(w)`` then gives back the load in the interior, to 3%.


Accuracy Order and Periodic Grids
---------------------------------

All these operators accept the accuracy order ``acc``:

.. code:: python

    grad = Gradient(h=[dx, dy, dz], acc=4)
    laplace = Laplacian(h=[dx, dy, dz], acc=4)

All of them pass any further keyword argument on to the underlying
``Diff`` operators, for example ``periodic=True`` for periodic grids:

.. code:: python

    xp = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    hp = xp[1] - xp[0]

    grad = Gradient(h=[hp, hp, hp], periodic=True)
    div = Divergence(h=[hp, hp, hp], periodic=True, acc=4)
    laplace = Laplacian(h=[hp, hp, hp], periodic=True)
