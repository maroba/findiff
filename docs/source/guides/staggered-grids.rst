===============
Staggered Grids
===============

On a staggered grid, different quantities live on different points: some on
the grid points, others halfway between them. Fluid solvers put the pressure
on the grid points and the velocity between them (the MAC grid), and Maxwell
solvers do the same with the electric and the magnetic field (the Yee grid).
A derivative then takes values from one set of points to the other.

.. code:: python

    import numpy as np
    from findiff import Diff, Interpolation

The Points of a Staggered Grid
------------------------------

Along an axis, the grid you give to ``Diff`` (the spacing or the
coordinates) defines the *nodes*. The *midpoints* lie halfway between
neighboring nodes. Along a non-periodic axis with :math:`N` nodes there are
:math:`N - 1` midpoints; along a periodic axis there are :math:`N`, the last
one between the last node and the first node of the next period.

The argument ``to`` says where the derivative is wanted.
``to="midpoints"`` takes values on the nodes and returns the derivative at the
midpoints, ``to="nodes"`` takes values on the midpoints and returns the
derivative at the nodes:

.. code:: python

    x = np.linspace(0, 1, 101)  # the nodes
    dx = x[1] - x[0]
    x_mid = x[:-1] + dx / 2  # the midpoints

    d_dx = Diff(0, dx, to="midpoints")
    df = d_dx(np.sin(x))  # 100 values, at x_mid
    print(np.abs(df - np.cos(x_mid)).max())  # 4.2e-06

    d_dx_back = Diff(0, dx, to="nodes")
    df = d_dx_back(np.sin(x_mid))  # 101 values, at x
    print(np.abs(df - np.cos(x)).max())  # 9.6e-05

With ``acc=2`` the derivative at a midpoint is the familiar
:math:`(f_{i+1} - f_i)/h`, which is of second order there. Higher accuracy
orders use wider stencils, which are centered about the midpoint in the
interior and one-sided near a boundary. Returning to the nodes, the
derivative at the first and the last node, which lie outside the midpoints,
is extrapolated, which makes it less accurate there.

Interpolation
-------------

``Interpolation`` moves values between nodes and midpoints, with the same
stencils as the derivatives. It is the zeroth derivative, so ``d_dx ** 0``
gives the same operator:

.. code:: python

    to_mid = Interpolation(0, dx, acc=4)
    print(np.abs(to_mid(np.sin(x)) - np.sin(x_mid)).max())  # 3.3e-10

    to_nodes = Interpolation(0, dx, to="nodes")
    print(to_nodes(np.sin(x_mid)).shape)  # (101,)

On an equidistant grid the spacing does not matter for the interpolation, so
it can be left out: ``Interpolation(0, acc=4)``.

Operators and Matrices
----------------------

Staggered derivatives combine like any other operator. A product applies
them one after the other, so the derivative to the midpoints and back gives
a second derivative on the nodes:

.. code:: python

    laplace_1d = Diff(0, dx, to="nodes") * Diff(0, dx, to="midpoints")
    u = laplace_1d(np.sin(x))
    print(np.abs(u + np.sin(x))[1:-1].max())  # 7.0e-06

In the interior it is the usual three-point stencil
:math:`(f_{i-1} - 2 f_i + f_{i+1})/h^2`. In several dimensions, each
derivative changes only the number of points along its own axis. The method
``output_shape`` tells the shape of the result, and the matrix of a staggered
operator is rectangular:

.. code:: python

    X, Y = np.meshgrid(x, x, indexing="ij")
    d_dy = Diff(1, dx, to="midpoints")
    mixed = d_dx * d_dy
    print(mixed.output_shape(X.shape))  # (100, 100)
    print(mixed.matrix(X.shape).shape)  # (10000, 10201)

Boundary value, eigenvalue and time-dependent problems need operators that
keep the shape, such as ``laplace_1d`` above; for others they raise an error.
A sum of operators must return arrays of the same shape.

Non-Uniform and Periodic Grids
------------------------------

On a non-uniform grid, pass the coordinates of the nodes. The midpoints are
then halfway between neighboring nodes, ``(x[:-1] + x[1:]) / 2``:

.. code:: python

    x = np.linspace(0, 1, 101) ** 2
    x_mid = (x[:-1] + x[1:]) / 2
    d_dx = Diff(0, x, to="midpoints", acc=4)
    print(np.abs(d_dx(np.sin(x)) - np.cos(x_mid)).max())  # 3.2e-09

As on uniform grids, a stencil that is symmetric about the point where the
derivative is taken uses fewer points: the two-point stencil
:math:`(f_{i+1} - f_i)/(x_{i+1} - x_i)` is of second order at the midpoint of a
non-uniform grid, too. Other stencils use one point more, to reach the
accuracy order.

On a periodic axis, ``periodic=True``, the midpoints wrap around:

.. code:: python

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    dx = x[1] - x[0]
    d_dx = Diff(0, dx, periodic=True, to="midpoints", acc=4)
    print(np.abs(d_dx(np.sin(x)) - np.cos(x + dx / 2)).max())  # 4.3e-07

Vector Calculus on Staggered Grids
----------------------------------

Gradient, divergence and curl are built from the staggered derivatives
directly. On a two-dimensional MAC grid with a potential :math:`p` on the
nodes, the components of its gradient live at the midpoints in :math:`x` and
in :math:`y`; the divergence of such a vector field returns to the nodes:

.. code:: python

    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    to_mid = [Diff(axis, h, to="midpoints") for axis in (0, 1)]
    to_nodes = [Diff(axis, h, to="nodes") for axis in (0, 1)]

    p = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u, v = to_mid[0](p), to_mid[1](p)  # shapes (40, 41) and (41, 40)
    divergence = to_nodes[0](u) + to_nodes[1](v)  # shape (41, 41)

The discrete operators keep identities of their continuous counterparts
exactly, independent of the accuracy order. Derivatives along different axes
commute, so the curl of a gradient and the divergence of a curl vanish to
rounding errors. On periodic grids, ``to="nodes"`` is the negative transpose
of ``to="midpoints"``, the discrete form of integration by parts, so the
Laplacian ``to_nodes * to_mid`` is symmetric and negative semidefinite, and
only constants are in its null space. The gallery examples
:doc:`../gallery/projection` and :doc:`../gallery/yee_cavity` use these
properties, and :doc:`../theory/staggered-grids` explains why staggered
derivatives are more accurate than derivatives on the nodes.

Stencils
--------

.. versionadded:: 0.17.0

``stencil()`` gives the stencils of a staggered operator, too. Their offsets
are counted from the point of the result, so along the staggered axis they are
half-integers:

.. code:: python

    x = np.linspace(0, 1, 101)
    dx = x[1] - x[0]

    stencils = Diff(0, dx, to="midpoints", acc=4).stencil(x.shape)
    stencils.data[("C",)]

.. code:: python

    {(-1.5,): 4.1666..., (-0.5,): -112.5, (0.5,): 112.5, (1.5,): -4.1666...}

which is :math:`(f_{i-1} - 27 f_i + 27 f_{i+1} - f_{i+2}) / (24 h)` at the
midpoint between the nodes :math:`i` and :math:`i + 1`.
``stencils.apply_all(f)`` returns the derivative at all midpoints, and
``stencils.apply(f, i)`` the one at midpoint ``i``.

Limitations
-----------

``boundary="centered"`` is not available for staggered operators.
