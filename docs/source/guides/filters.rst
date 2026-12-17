=======
Filters
=======

Central differences and compact schemes do not damp any wave. That is good
for accuracy, but the shortest waves on the grid, which these schemes
resolve badly, travel at the wrong speed and are never removed. In nonlinear
problems they can grow until the solution blows up. A *filter* removes them:
it leaves the well-resolved waves as they are and damps the short ones.
*findiff* has the compact filters of Lele and of Gaitonde and Visbal.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, Filter, TimeDependentPDE

Filtering an Array
------------------

``Filter(axis, acc, alpha)`` filters along one axis. ``acc`` is the order
of the filter, an even number: polynomials of degree below ``acc`` pass
unchanged, and smooth functions change by :math:`O(h^{acc})`. ``alpha``,
between -0.5 and 0.5, sets how sharp the filter is: the closer to 0.5, the
fewer waves it touches.

.. code:: python

    x = np.linspace(0, 1, 64, endpoint=False)
    f = np.sin(2 * np.pi * x)
    noise = 0.05 * (-1.0) ** np.arange(64)  # the shortest wave on the grid

    filt = Filter(0, acc=8, alpha=0.45, periodic=True)
    print(np.abs(filt(f + noise) - f).max())  # 1.8e-12

How much of each wave survives is the *transfer function*
:math:`T(\omega)` of the filter, where :math:`\omega = k h` is the
wavenumber times the grid spacing, from 0 (constant) to :math:`\pi` (sign
change from point to point):

.. code:: python

    omega = np.array([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    print(filt.transfer_function(omega))
    # [1.     0.99997  0.99375  0.854  0.]

Waves with at least eight points per wavelength (:math:`\omega \le \pi/4`)
are kept to five digits; the shortest wave is removed completely. The
picture in the gallery example :doc:`../gallery/filtering` compares the
transfer functions for several orders and values of ``alpha``.

With ``alpha=0``, the filter is explicit: a weighted average of the
neighbors. With ``alpha`` different from 0, it solves a tridiagonal system
along the axis, like a compact derivative, which makes it sharper for the
same number of points.

Near a non-periodic boundary, the filter uses centered formulas of lower
order that still fit into the grid, and it leaves the boundary points
themselves as they are. On arrays with several axes, use one filter for
each axis. The filter works on the grid points as they are, so it does not
need the grid spacing and works on non-uniform grids, too.

A filter is a linear operator like a derivative: it combines with other
operators (``filt * d_dx`` filters the derivative) and has a matrix, which
couples all points on a grid line like the matrix of a compact derivative.

Filtering in Time Stepping
--------------------------

The usual way to use a filter is after each time step. Pass it to
:meth:`~findiff.TimeDependentPDE.solve` with ``filter=``. Here, the Burgers
equation :math:`u_t + u u_x = \nu u_{xx}` with a small viscosity and
compact derivatives of sixth order: the front that forms is too steep for
128 points, and without the filter, the solution blows up:

.. code:: python

    n = 128
    x = np.linspace(0, 1, n, endpoint=False)
    d_dx = Diff(0, x[1] - x[0], periodic=True, acc=6, compact=3)

    def rhs(u):
        return -u * d_dx(u) + 0.002 * d_dx(d_dx(u))

    t = np.linspace(0, 0.5, 321)
    u0 = 0.5 + np.sin(2 * np.pi * x)
    pde = TimeDependentPDE(rhs, u0, BoundaryConditions((n,)), t)

    u = pde.solve("rk4")  # RuntimeWarning: the solution contains values that are not finite
    u = pde.solve("rk4", filter=Filter(0, acc=8, alpha=0.45, periodic=True))
    # stable, and within 0.034 of a solution on 1024 points

For several axes, pass a function that applies one filter per axis, such as
``filter=lambda u: fx(fy(u))``. Dirichlet boundary values are restored
after filtering. For problems of second order in time, the velocity is
filtered as well.

Filtering is no cure for every instability: it removes short waves, which
is what nonlinear terms and centered differences produce. For shocks, the
:doc:`WENO scheme <upwind-and-weno>` is the better choice; for stability of
linear problems, the right time step or an implicit method.

The theory behind the filters is on the page :doc:`../theory/filters-and-mehrstellen`.
