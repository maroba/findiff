=================
Curvilinear Grids
=================

Many domains are not rectangles: an annulus, a channel with a bump, the
space around a wing. A *curvilinear* grid fits such a domain. It is a
uniform grid of indices, mapped to the physical domain by a smooth mapping,
so that its grid lines follow the boundaries. ``CurvilinearGrid`` takes the
physical coordinates of the grid points and gives derivatives with respect
to them.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, CurvilinearGrid, PDE

Setting Up a Grid
-----------------

Pass one array of physical coordinates for each dimension, all of the shape
of the grid. A polar grid of the annulus :math:`1 \le r \le 2`, periodic in
the angle:

.. code:: python

    r = np.linspace(1, 2, 41)
    phi = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    R, Phi = np.meshgrid(r, phi, indexing="ij")

    grid = CurvilinearGrid(
        [R * np.cos(Phi), R * np.sin(Phi)], acc=4, periodic=[False, True]
    )
    X, Y = grid.coords

Along the periodic axis, the coordinates must be periodic functions, as
:math:`\cos\varphi` and :math:`\sin\varphi` are here. The grid only needs the
coordinates: the derivatives of the mapping, the *metric terms*, are
computed from them with finite differences of the order ``acc``. This also
works when the mapping is only known numerically, for example from a grid
generator.

Derivatives
-----------

``grid.diff(i)`` is the derivative with respect to the physical coordinate
*i*, an operator like ``Diff``:

.. code:: python

    f = X**2 * Y
    d_dx = grid.diff(0)
    np.abs(d_dx(f) - 2 * X * Y).max()  # 2.7e-04

``grid.laplacian()`` is the Laplacian, and ``grid.gradient(f)`` and
``grid.divergence([F_x, F_y])`` apply the gradient and the divergence to
arrays:

.. code:: python

    np.abs(grid.laplacian()(f) - 2 * Y).max()  # 1.2e-04
    div = grid.divergence([X, Y])              # 2, up to round-off

The Laplacian and the divergence are written in *conservation form* (see
:doc:`../theory/curvilinear-grids`). For the Laplacian with ``acc=2``, this
gives a stencil of the nine points around each grid point, like the
standard Laplacian on a rectangle with mixed derivatives.

Solving Equations
-----------------

The operators work with :class:`~findiff.PDE` and
:class:`~findiff.TimeDependentPDE` as usual. The boundaries are the first
and last points along each non-periodic axis: here the inner and the outer
circle.

.. code:: python

    u = X**2 * Y + np.exp(0.5 * X) * np.cos(Y)  # the exact solution
    source = 2 * Y - 0.75 * np.exp(0.5 * X) * np.cos(Y)

    bc = BoundaryConditions(grid.shape)
    bc[0, :] = u[0, :]    # r = 1
    bc[-1, :] = u[-1, :]  # r = 2

    solution = PDE(grid.laplacian(), source, bc).solve()
    np.abs(solution - u).max()  # 1.4e-05

Boundary conditions with a derivative are combinations of ``grid.diff``.
The derivative along the radius on the inner circle, for example, is

.. code:: python

    d_dr = (X / R) * grid.diff(0) + (Y / R) * grid.diff(1)
    bc[0, :] = (d_dr, 0.0)

The attributes ``grid.jacobian`` (the area of a grid cell, relative to the
cell of the index grid), ``grid.jacobian_matrix`` and ``grid.metric`` hold
the geometry, for example to integrate over the domain:
``np.sum(f * grid.jacobian)`` is the integral of *f* with the rectangle rule.

The gallery example :doc:`../gallery/cylinder_flow` computes the flow around
a cylinder on a polar grid with points crowded towards the cylinder. For
polar coordinates written out by hand, see :doc:`polar-coordinates`.
