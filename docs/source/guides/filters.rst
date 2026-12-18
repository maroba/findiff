=======
Filters
=======

Central differences and compact schemes do not damp any wave. That is good
for accuracy, but the shortest waves on the grid, which these schemes
resolve badly, travel at the wrong speed and are never removed. In nonlinear
problems they can grow until the solution blows up. A *filter* removes them:
it leaves the well-resolved waves as they are and damps the short ones.
*findiff* has the compact filters of Lele and of Gaitonde and Visbal, the
explicit filters of Shapiro and of Bogey and Bailly, and the artificial
dissipation of Kreiss and Oliger, which damps the short waves within the
equation.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, Filter, TimeDependentPDE

Filtering an Array
------------------

``Filter(axis, acc, alpha)`` filters along one axis with a compact
filter. ``acc`` is the order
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

Explicit Filters
----------------

Two explicit filters, which need no linear system, are available with
``kind``:

- ``kind="shapiro"``, the filter of Shapiro (1970) of order ``acc`` on
  ``acc + 1`` points, with the transfer function
  :math:`1 - \sin^{acc}(\omega/2)`. It is the compact filter with
  ``alpha=0``;
- ``kind="bogey-bailly"``, the optimized selective filter of Bogey and
  Bailly (2004) on 11 points. It is of second order, but it keeps waves
  with more than about four points per wavelength nearly as they are and
  removes shorter ones, with a sharper cutoff than the Shapiro filter on the
  same points.

.. code:: python

    omega = np.array([np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    for filt in (
        Filter(0, acc=8, kind="shapiro"),
        Filter(0, kind="bogey-bailly"),
        Filter(0, acc=8, alpha=0.45),
    ):
        print(filt.transfer_function(omega).round(4))
    # [1.     0.9995 0.9375 0.4692 0.    ]  Shapiro, 9 points
    # [0.9999 0.9999 0.995  0.6448 0.    ]  Bogey and Bailly, 11 points
    # [1.     1.     0.9938 0.854  0.    ]  compact, alpha=0.45

Explicit filters are usually applied with a ``strength`` :math:`\sigma`
below 1, as :math:`\hat f = f - \sigma D f`, where :math:`D f` is what
the full filter removes. With ``strength=0.2``, the filter takes away a
fifth of the shortest wave in each step:

.. code:: python

    weak = Filter(0, kind="bogey-bailly", strength=0.2, periodic=True)
    print(weak.transfer_function(omega).round(3))  # [1. 1. 0.999 0.929 0.8]

Near a non-periodic boundary, both use Shapiro filters of lower order. The
matrix of an explicit filter is banded.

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

Artificial Dissipation
----------------------

Instead of filtering the solution after each step, you can add a damping
term to the equation itself: :math:`u_t = L u + Q u`. ``Dissipation(axis,
h, order, strength)`` is the artificial dissipation of Kreiss and Oliger
(1973), :math:`Q = \sigma (-1)^{p+1} h^{2p-1} (D_+ D_-)^p / 4^p` for
``order=2p``. Its symbol :math:`-\sigma \sin^{2p}(\theta/2) / h` is never
positive: it damps the shortest wave at the rate :math:`\sigma / h` and long
waves hardly at all, and it vanishes on polynomials of degree below
``order``. It keeps the order of a scheme of accuracy order below
``order``; with central differences of order ``acc``, ``order=acc + 2`` is
the usual choice.

.. code:: python

    from findiff import Dissipation
    from findiff.analysis import symbol

    n = 100
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    damping = Dissipation(0, h=h, order=6, strength=0.5, periodic=True)
    print(symbol(damping, omega).real * h)
    # [-2.8e-05 -1.6e-03 -6.2e-02 -3.1e-01 -5.0e-01]

``Dissipation`` is an operator like a derivative, so it is simply added to
the right-hand side. Here, a box is carried once around a periodic domain
by central differences of fourth order. The wiggles that central schemes
make at a jump become smaller with the dissipation, and the area under the
box stays the same:

.. code:: python

    u0 = np.where(np.abs(x - 0.5) < 0.1, 1.0, 0.0)
    t = np.linspace(0, 1, 501)
    advection = -1 * Diff(0, h, acc=4, periodic=True)

    plain = TimeDependentPDE(advection, u0, None, t).solve("rk4")
    damping = Dissipation(0, h=h, order=6, strength=1.0, periodic=True)
    damped = TimeDependentPDE(advection + damping, u0, None, t).solve("rk4")
    print(plain.min(), damped.min())  # -0.29 -0.16

Near a non-periodic boundary, the dissipation needs no special formulas:
it is built as :math:`-\sigma / (4^p h)\, \Delta_p^T \Delta_p` from the
undivided differences :math:`\Delta_p` of order :math:`p`, so its matrix is
symmetric and negative semidefinite on any number of points, and it never
makes a scheme unstable (Mattsson, Svärd and Nordström 2004). With explicit
time stepping, a large :math:`\sigma \Delta t / h` limits the time step;
:func:`~findiff.analysis.stable_time_step` gives the limit for the combined
operator.

Filtering is no cure for every instability: it removes short waves, which
is what nonlinear terms and centered differences produce. For shocks, the
:doc:`WENO scheme <upwind-and-weno>` is the better choice; for stability of
linear problems, the right time step or an implicit method.

The theory behind the filters is on the page :doc:`../theory/filters-and-mehrstellen`.
