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

    np.abs(grid.laplacian()(f) - 2 * Y).max()  # 1.3e-04
    div = grid.divergence([X, Y])              # 2, up to round-off
    curl = grid.curl([-Y, X])                  # 2, a rotation

``grid.curl`` takes the Cartesian components of a field and returns the
scalar :math:`\partial_x F_y - \partial_y F_x` in 2D and the three
components of the curl in 3D. From ``acc=4`` on, the Laplacian is one order
less accurate on the ``acc - 1`` grid lines next to a boundary that is not
periodic; solutions of boundary value problems keep the order ``acc`` (see
:doc:`../theory/curvilinear-grids`).

.. versionadded:: 0.17.0

    ``CurvilinearGrid.curl``.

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
    np.abs(solution - u).max()  # 1.5e-05

Boundary conditions with a derivative are combinations of ``grid.diff``.
The derivative along the radius on the inner circle, for example, is

.. code:: python

    d_dr = (X / R) * grid.diff(0) + (Y / R) * grid.diff(1)
    bc[0, :] = (d_dr, 0.0)

The attributes ``grid.jacobian`` (the area of a grid cell, relative to the
cell of the index grid), ``grid.jacobian_matrix`` and ``grid.metric`` hold
the geometry, for example to integrate over the domain:
``np.sum(f * grid.jacobian)`` is the integral of *f* with the rectangle rule.

Grids From Their Boundaries
---------------------------

When the domain is given by its four sides,
:func:`findiff.grids.transfinite` fills it with a grid: it blends the four
boundary curves linearly into the interior (transfinite interpolation, a
Coons patch). Each curve is an array of points, and opposite curves need the
same number of points. A channel with a bump on its floor:

.. code:: python

    from findiff.grids import transfinite

    s = np.linspace(0, 2, 81)
    t = np.linspace(0, 1, 41)
    bump = 0.2 * np.exp(-(((s - 1) / 0.2) ** 2))
    X, Y = transfinite(
        np.stack([0 * t, t], axis=1),       # left side, x = 0
        np.stack([2 + 0 * t, t], axis=1),   # right side, x = 2
        np.stack([s, bump], axis=1),        # the floor
        np.stack([s, 1 + 0 * s], axis=1),   # the ceiling
    )
    channel = CurvilinearGrid([X, Y], acc=4)
    np.abs(channel.laplacian()(X**2 - Y**2)).max()  # 3.7e-03, exact: 0

The points keep the distribution of the boundary curves, so a curve with
points crowded somewhere, for example from
:func:`~findiff.grids.tanh_stretched`, gives grid lines crowded there.

.. versionadded:: 0.17.0

The gallery example :doc:`../gallery/cylinder_flow` computes the flow around
a cylinder on a polar grid with points crowded towards the cylinder. For
polar, cylindrical and spherical coordinates, where the formulas of the
operators are known, see :doc:`polar-coordinates`.
