=====
Grids
=====

*findiff* works on three kinds of grids: uniform, non-uniform and periodic,
and periodic grids can be non-uniform, too. The
grid is part of the definition of an operator: give ``Diff`` the spacing, the
coordinates or ``periodic=True``. Everything else, applying the operator, its
matrix, its stencils and the solvers for differential equations, is the same
for all of them. Each axis can have a grid of its own kind.

.. code:: python

    import numpy as np
    from findiff import Diff, Laplacian


Uniform Grids
-------------

On a uniform grid, the points are equally spaced, and ``Diff`` takes the
spacing:

.. code:: python

    x = np.linspace(0, 10, 101)
    dx = x[1] - x[0]

    d_dx = Diff(0, dx)
    df_dx = d_dx(np.sin(x))

Away from the boundary, *findiff* uses centered stencils. Points too close to
the boundary for a centered stencil get one-sided stencils of the same accuracy
order, so the accuracy holds for the whole array. For time-dependent problems
with a high accuracy order, ``Diff(0, dx, acc=6, boundary="centered")`` uses
narrower centered stencils at the boundary instead, which are less accurate but
stable; see :doc:`time-dependent-pdes`.


Non-Uniform Grids
-----------------

A function that changes quickly in one region and slowly elsewhere needs many
grid points in one place only. For a non-uniform grid, pass the array of
coordinates instead of the spacing.

As an example, take :math:`f(x) = x\,e^{-x^2}` on :math:`[0, 10]`, which
varies only for :math:`x < 3`:

.. code:: python

    def f(x):
        return x * np.exp(-x**2)

    def df_dx(x):
        return (1 - 2 * x**2) * np.exp(-x**2)

On a uniform grid with 20 points, the error of the derivative is 0.19:

.. code:: python

    x = np.linspace(0, 10, 20)
    d_dx = Diff(0, x[1] - x[0])
    np.abs(d_dx(f(x)) - df_dx(x)).max()    # 0.19

With the same number of points crowded towards :math:`x = 0`, it is four times
smaller, and forty times smaller with ``acc=4``:

.. code:: python

    s = np.linspace(0, 1, 20)
    x = 10 * np.sinh(3 * s) / np.sinh(3)   # dense near 0, sparse near 10

    d_dx = Diff(0, x)                       # coordinates instead of a spacing
    np.abs(d_dx(f(x)) - df_dx(x)).max()    # 0.046

    d_dx = Diff(0, x, acc=4)
    np.abs(d_dx(f(x)) - df_dx(x)).max()    # 0.0043

On a grid with more than one axis, give the coordinates for each non-uniform
axis and the spacing for each uniform one. The operators of vector calculus
take a list of coordinate arrays:

.. code:: python

    y = np.linspace(0, 1, 30)
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = f(X) * np.sin(np.pi * Y)

    d2g_dxdy = (Diff(0, x) * Diff(1, dy))(g)
    laplace_g = Laplacian(coords=[x, y])(g)

The :doc:`boundary layer <../gallery/boundary_layer>` in the gallery shows how
much a non-uniform grid gains for a function with a thin layer.

``boundary="centered"`` works on non-uniform grids as well: the points next
to the boundary get the widest stencil with as many points on either side.
For the second derivative, the eigenvalues of the matrix then stay real and
negative for any accuracy order, while the one-sided stencils of orders 6
and above give complex ones:

.. code:: python

    x = np.linspace(0, 1, 41) ** 1.3
    for boundary in ("one-sided", "centered"):
        D2 = Diff(0, x, acc=6, boundary=boundary) ** 2
        inner = D2.matrix(x.shape).toarray()[1:-1, 1:-1]   # Dirichlet conditions
        np.abs(np.linalg.eigvals(inner).imag).max()        # 1.8e3, then 0

.. versionchanged:: 0.17.0

    ``boundary="centered"`` on non-uniform grids.

.. versionchanged:: 0.16

    Points too close to the boundary for a centered stencil use the stencil
    points closest to the boundary, including the boundary point itself.
    Besides being accurate, this keeps the discrete second derivative stable in
    time-dependent problems (diffusion and wave equations) for ``acc=2`` and
    ``acc=4``, also on grids that are strongly clustered at the boundary, such
    as Chebyshev grids. See :doc:`time-dependent-pdes` for stability with
    higher accuracy orders.


Generating Non-Uniform Grids
----------------------------

:mod:`findiff.grids` creates the coordinates of common non-uniform grids,
from `start` to `stop` with `num` points, both ends included:

- :func:`~findiff.grids.tanh_stretched` clusters the points at both ends,
  or with ``cluster="start"`` or ``"end"`` at one of them; ``strength``
  sets how much;
- :func:`~findiff.grids.geometric` makes each spacing ``ratio`` times the
  one before, the usual grid for a boundary layer;
- :func:`~findiff.grids.chebyshev_nodes` gives the Chebyshev points
  :math:`\tfrac{a+b}{2} - \tfrac{b-a}{2} \cos(\pi k / (n-1))`, which
  cluster quadratically at both ends.

For the function above, with 20 points again:

.. code:: python

    from findiff.grids import chebyshev_nodes, geometric, tanh_stretched

    for x in (
        tanh_stretched(0, 10, 20, strength=3, cluster="start"),
        geometric(0, 10, 20, ratio=1.15),
        chebyshev_nodes(0, 10, 20),
    ):
        d_dx = Diff(0, x, acc=4)
        print(np.abs(d_dx(f(x)) - df_dx(x)).max())  # 0.022, 0.0055, 0.037

The grids whose spacing changes smoothly keep the accuracy order of the
derivatives. Chebyshev points spend half of their points near the far end,
where the function does not need them; they suit functions that vary near
both ends. :func:`~findiff.grids.transfinite` builds two-dimensional
curvilinear grids from their boundary curves, see :doc:`curvilinear-grids`.

.. versionadded:: 0.17.0


Periodic Grids
--------------

.. versionadded:: 0.12

On a periodic axis, the last grid point is the neighbor of the first, so there
is no boundary and every point gets a centered stencil. Pass
``periodic=True``:

.. code:: python

    x = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    dx = x[1] - x[0]
    f = np.sin(x)

    d_dx = Diff(0, dx, periodic=True)
    np.abs(d_dx(f) - np.cos(x)).max()      # 2.6e-03

    d_dx = Diff(0, dx, periodic=True, acc=6)
    np.abs(d_dx(f) - np.cos(x)).max()      # 2.8e-08

.. important::

    The grid must not contain the end of the period: ``x = 2π`` is the same
    point as ``x = 0``. Hence ``endpoint=False`` in ``np.linspace``. With the
    end point included, the first point is counted twice, and the error of the
    example above is 0.5 instead of 0.003.

Periodicity is set per axis, so a grid can be periodic along one axis and
bounded along another. Higher derivatives and combinations work as usual:

.. code:: python

    x = y = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(X) * np.cos(Y)

    d_dx = Diff(0, dx, periodic=True)
    d_dy = Diff(1, dy, periodic=True)
    laplace_f = (d_dx**2 + d_dy**2)(f)

    # the same with the shortcut
    laplace_f = Laplacian(h=[dx, dy], periodic=True)(f)


Periodic Non-Uniform Grids
--------------------------

A periodic function with a sharp feature, such as a peak, needs many points
in one place along a periodic axis, too. Give the coordinates and the
``period``, the length after which the grid repeats:

.. code:: python

    def peak(x):
        return np.exp(10 * (np.cos(x) - 1))

    def peak_derivative(x):
        return -10 * np.sin(x) * peak(x)

    xi = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    x = xi - 0.5 * np.sin(xi)  # dense near x = 0

    d_dx = Diff(0, x, period=2 * np.pi, acc=4)
    np.abs(d_dx(peak(x)) - peak_derivative(x)).max()      # 4.5e-03

    x_uniform = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    d_dx = Diff(0, x_uniform[1] - x_uniform[0], periodic=True, acc=4)
    np.abs(d_dx(peak(x_uniform)) - peak_derivative(x_uniform)).max()  # 3.1e-02

The coordinates must be increasing, and as on uniform periodic grids, the end
of the period is not part of the grid: here the grid runs from :math:`-\pi`
to just below :math:`\pi`, and the period is :math:`2\pi`. Each point uses
the ``acc + 1`` (first derivative) or ``acc + 2`` (second derivative)
neighbors around it, wrapping around at the ends. Upwind stencils, staggered
grids, the vector operators and the solvers work on these axes as well; only
compact schemes do not. With :meth:`~findiff.Diff.set_grid`, write
``{0: {"coords": x, "period": 2 * np.pi}}``.

Grids whose lines are curved, such as polar grids or grids that follow the
shape of a body, are the topic of :doc:`curvilinear-grids`.

The matrix of a periodic operator is circulant: the stencil wraps around, so
the first and the last rows have entries in the opposite corners.

.. code:: python

    matrix = Diff(0, dx, periodic=True).matrix(x.shape)

A periodic axis can only be uniform; non-uniform periodic axes raise
``NotImplementedError``. In a boundary value problem, a periodic axis needs no
boundary conditions; see :doc:`solving-pdes`. The
:doc:`orbit of a planet <../gallery/kepler>` in the gallery is an example of a
periodic axis.
