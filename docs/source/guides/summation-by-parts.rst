==================
Summation by Parts
==================

Central differences of high order need one-sided stencils at the ends of
the grid. For boundary value problems that is fine, but in time-dependent
problems these stencils, together with boundary values set at the boundary
points, can make the solution grow without bound: advection with an inflow
boundary is unstable from ``acc=4`` on (see
:doc:`../gallery/sbp_advection`). *Summation-by-parts* (SBP) operators
have boundary stencils that mimic integration by parts, and the boundary
conditions enter as penalty terms, the *simultaneous approximation terms*
(SAT). Together, they are stable for any order, by the same energy
argument as the differential equation.

.. code:: python

    import numpy as np
    from findiff import PDE, SBP, BoundaryConditions, TimeDependentPDE

SBP Operators
-------------

``SBP`` holds the operators along one axis of a grid with uniform spacing:

.. code:: python

    x = np.linspace(0, 1, 101)
    sbp = SBP(len(x), h=x[1] - x[0], acc=4)
    d_dx = sbp.diff()  # first derivative
    d2_dx2 = sbp.diff(2)  # second derivative

They are operators like ``Diff``: they apply to arrays, have matrices and
combine with numbers, arrays and other operators. ``acc`` is the order in
the interior, 2, 4 or 6; at the boundary, the stencils are of order
``acc // 2``. The grid needs at least 5, 13 or 19 points along the axis.

The *norm* of the operators, ``sbp.norm``, holds the weights of a
quadrature rule of order ``acc``; ``sbp.integrate`` uses them:

.. code:: python

    sbp.integrate(np.sin(np.pi * x))  # 0.63661977582, exact 2/pi = 0.63661977237

Boundary Conditions as Penalties
--------------------------------

A penalty adds a term at the boundary that pulls the solution towards the
boundary condition. It has two parts: an operator, which acts on the
solution, and the terms with the boundary values, ``sat.source(t)``. Add
the first to the operator of the equation and pass the second as the
source of ``TimeDependentPDE``, without other boundary conditions
(``None``).

For advection :math:`u_t + a u_x = 0`, ``sbp.inflow`` sets the value where
the flow enters, at the left end for :math:`a > 0`, at the right end for
:math:`a < 0`. With the exact solution :math:`\sin 2\pi(x - t)`:

.. code:: python

    sat = sbp.inflow("left", lambda t: -np.sin(2 * np.pi * t), speed=1)
    t = np.linspace(0, 1, 501)
    u0 = np.sin(2 * np.pi * x)
    pde = TimeDependentPDE(-sbp.diff() + sat, u0, None, t, source=sat.source)
    u = pde.solve(method="rk4")
    np.abs(u - np.sin(2 * np.pi * (x - 1))).max()  # 7.4e-05

The boundary value is a number, an array or a callable of the time. The
outflow end needs no condition.

For diffusion :math:`u_t = \varepsilon u_{xx}`, ``sbp.dirichlet`` sets the
value and ``sbp.neumann`` the derivative :math:`u_x`. Their
``coefficient`` is the diffusion coefficient :math:`\varepsilon`. Penalties
of the same grid add up to one, with both sources. A rod with the
temperature 1 at its left end and an insulated right end:

.. code:: python

    sat = sbp.dirichlet("left", 1.0, coefficient=0.1) + sbp.neumann(
        "right", 0.0, coefficient=0.1
    )
    t = np.linspace(0, 2, 201)
    pde = TimeDependentPDE(
        0.1 * sbp.diff(2) + sat, np.zeros_like(x), None, t, source=sat.source
    )
    u = pde.solve(method="crank-nicolson")

At :math:`t = 2`, the temperature at the right end is :math:`0.2277`; the
largest error is :math:`2.2 \cdot 10^{-5}`.

Waves
-----

With Dirichlet penalties, the second derivative is symmetric with respect to
the norm and negative definite, like :math:`d^2/dx^2` with zero boundary
values. Waves then keep their energy:

.. code:: python

    L = sbp.diff(2) + sbp.dirichlet("left", 0) + sbp.dirichlet("right", 0)
    t = np.linspace(0, 2, 2001)
    pde = TimeDependentPDE(L, np.sin(np.pi * x), None, t, v0=np.zeros_like(x))
    u = pde.solve(method="verlet")

After one period, the string is back where it started, up to
:math:`1.0 \cdot 10^{-7}`, and the discrete energy
:math:`v^T H v - u^T H L u` changes by less than :math:`3 \cdot 10^{-6}` of
its value on the way.

Boundary Value Problems
-----------------------

For a boundary value problem, subtract the source from the right-hand side
and solve without other boundary conditions. :math:`u'' = 2 - \pi^2
\sin\pi x` with :math:`u(0) = 0` and :math:`u'(1) = 2 - \pi`:

.. code:: python

    sat = sbp.dirichlet("left", 0.0) + sbp.neumann("right", 2 - np.pi)
    f = 2 - np.pi**2 * np.sin(np.pi * x)
    u = PDE(sbp.diff(2) + sat, f - sat.source(), BoundaryConditions(x.shape)).solve()
    np.abs(u - (np.sin(np.pi * x) + x**2)).max()  # 9.4e-07

Several Dimensions
------------------

Create one ``SBP`` object for each axis, with the shape of the whole grid.
The boundary values of a penalty are then arrays over the boundary face, or
callables that return them. Advection :math:`u_t + u_x + 2 u_y = 0` on the
unit square, with inflow at :math:`x = 0` and :math:`y = 0`:

.. code:: python

    n = 41
    x = y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    along_x = SBP((n, n), axis=0, h=x[1] - x[0], acc=4)
    along_y = SBP((n, n), axis=1, h=y[1] - y[0], acc=4)

    def exact(t):
        return np.sin(2 * np.pi * (X - t)) * np.cos(np.pi * (Y - 2 * t))

    sat = along_x.inflow("left", lambda t: exact(t)[0, :], speed=1) + along_y.inflow(
        "left", lambda t: exact(t)[:, 0], speed=2
    )
    L = -along_x.diff() - 2 * along_y.diff() + sat
    t = np.linspace(0, 0.25, 201)
    u = TimeDependentPDE(L, exact(0), None, t, source=sat.source).solve(method="rk4")
    np.abs(u - exact(0.25)).max()  # 9.9e-04

Accuracy
--------

The boundary stencils are of order ``acc // 2``, but they act only at a few
points. The solution of advection problems converges with the order
``acc // 2 + 1``: 2, 3 and 4 for ``acc`` 2, 4 and 6. For diffusion, the
smoothing of the equation helps further, and the order is often ``acc``.

When to use SBP operators instead of ``Diff`` with ``BoundaryConditions``:
for time-dependent problems of high order, in particular hyperbolic ones,
waves and advection, and for long integrations, where a slowly growing
mode would ruin the solution in the end. For boundary value problems and
the heat equation, ``Diff`` with ``boundary="centered"`` (see
:doc:`time-dependent-pdes`) is often simpler. :doc:`../theory/summation-by-parts`
explains how the operators are built and why they are stable.
