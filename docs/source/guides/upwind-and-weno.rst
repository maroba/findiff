=========================
Upwind, TVD, ENO and WENO
=========================

Advection problems, where something is carried along by a flow, need
derivatives that look in the right direction. Centered differences treat
both sides alike; for advection, they let short waves run at the wrong speed
and make wiggles at steep fronts. *findiff* has two kinds of alternatives:
linear *upwind* stencils, which lean towards the side the flow comes from,
and nonlinear schemes for solutions with jumps and shocks: *TVD* schemes
with flux limiters, *ENO* and *WENO*.

.. code:: python

    import numpy as np
    from findiff import ENO, TVD, WENO, BoundaryConditions, Diff, TimeDependentPDE

Upwind Stencils
---------------

``Diff(..., upwind=velocity)`` uses stencils for the first derivative that
take more points from upstream than from downstream: one more for odd
accuracy orders, two more for even ones. Only the sign of the velocity
matters: for a positive velocity, the flow comes from the left. With
``upwind``, the accuracy order can be any positive integer:

.. code:: python

    x = np.linspace(0, 1, 101)
    dx = x[1] - x[0]
    d_dx = Diff(0, dx, acc=3, upwind=1)
    print(d_dx.matrix(x.shape).toarray()[50, 47:53] * 6 * dx)
    # [ 0.  1. -6.  3.  2.  0.]: one point to the right, two to the left

    error = d_dx(np.sin(x)) - np.cos(x)
    print(np.abs(error).max())  # 2.1e-07

``acc=1`` gives the first order upwind stencil :math:`(f_i - f_{i-1})/h`, odd
orders the common upwind-biased stencils with one point more upstream, and
even orders stencils with two points more upstream:
:math:`(3 f_i - 4 f_{i-1} + f_{i-2})/2h` for ``acc=2``, which ends at the
point itself, and the points :math:`i - 3, \dots, i + 1` for ``acc=4``. In
general, ``acc=p`` takes the points :math:`i - \lfloor p/2 \rfloor - 1, \dots,
i + \lceil p/2 \rceil - 1`. A negative velocity mirrors the stencils. Near a
boundary they shift to fit into the grid, like all one-sided stencils.

If the flow changes direction, pass the velocity as an array. It is
broadcast to the shape of the arrays the operator is applied to, and each
grid point gets the stencil for its own direction:

.. code:: python

    X, Y = np.meshgrid(x, x, indexing="ij")
    vx = np.sin(2 * np.pi * Y)  # to the right in some rows, to the left in others
    d_dx = Diff(0, dx, acc=3, upwind=vx)
    advection = vx * d_dx  # the term vx * d/dx of an advection equation
    print(advection.matrix(X.shape).shape)  # (10201, 10201)

Upwind derivatives are linear operators like any other. They combine with
other operators, have matrices, and work with all methods of
``TimeDependentPDE``. A power such as ``d_dx**2`` applies the upwind
derivative repeatedly, which leans twice as far upstream; for diffusion
terms, take a centered ``Diff`` instead. Their main use is stability: they damp the shortest
waves on the grid, so that explicit time steps work where they fail with
centered differences.

.. code:: python

    x = np.linspace(0, 1, 100, endpoint=False)
    dx = x[1] - x[0]
    u0 = np.exp(-(((x - 0.5) / 0.08) ** 2))
    bc = BoundaryConditions(x.shape)  # periodic: no boundary conditions
    t = np.linspace(0, 1, 201)  # time step 0.5 dx

    upwind = TimeDependentPDE(-Diff(0, dx, acc=3, periodic=True, upwind=1), u0, bc, t)
    u = upwind.solve(method="rk4")
    print(np.abs(u - u0).max())  # 0.021 after once around

The time step of an explicit method has a limit for each scheme. With RK4
it is 1.39 :math:`h/|c|` for ``acc=1`` and 1.75 :math:`h/|c|` for ``acc=3``.
Forward Euler is stable only with ``acc=1``, up to :math:`h/|c|`;
``TimeDependentPDE`` warns if a time step is too large (see
:doc:`../theory/upwind-schemes`).

WENO
----

Where a solution jumps, every linear scheme of an order higher than one
oscillates (Godunov's theorem); upwind stencils of third order make small
over- and undershoots. The WENO scheme of Jiang and Shu (1996) avoids them:
it combines three stencils with weights that depend on the function, and
near a jump it gives almost all weight to the stencil that does not cross
it. Where the function is smooth, it is of fifth order.

.. code:: python

    x = np.linspace(0, 1, 101)
    dx = x[1] - x[0]
    step = np.where(x < 0.5, 1.0, 0.0)

    weno = WENO(0, dx)  # flow from the left, as upwind=1
    print(np.count_nonzero(np.abs(weno(step)) > 1e-10))  # 2: only at the jump
    print(np.count_nonzero(np.abs(Diff(0, dx, acc=4)(step)) > 1e-10))  # 4

``WENO`` takes the axis, the grid spacing (it needs an equidistant grid),
``periodic`` and the direction of the flow, ``upwind=1`` or ``upwind=-1``.
It is nonlinear, so it has no matrix, but it can be applied to arrays,
combined with other operators and used with the explicit methods of
``TimeDependentPDE``:

.. code:: python

    x = np.linspace(0, 1, 100, endpoint=False)
    dx = x[1] - x[0]
    square = np.where(np.abs(x - 0.5) < 0.15, 1.0, 0.0)
    bc = BoundaryConditions(x.shape)
    t = np.linspace(0, 1, 251)
    u = TimeDependentPDE(-WENO(0, dx, periodic=True), square, bc, t).solve(method="rk4")
    print(u.min() > -1e-3, u.max() < 1 + 1e-3)  # True True: no wiggles

Near a non-periodic boundary, only the stencils that fit into the grid are
combined, and at the boundary points themselves the derivative is a
one-sided formula of second order.

TVD Schemes with Flux Limiters
------------------------------

A *TVD* (total variation diminishing) scheme never increases the total
variation :math:`\sum_i |u_{i+1} - u_i|` of the solution, so it creates no
new maxima or minima: no wiggles at all, not even small ones. ``TVD`` is the
classic scheme of this kind. It reconstructs the values between grid points
with a straight line from the upwind side whose slope a *flux limiter*
reduces near jumps and extrema. It is of second order where the solution is
smooth and monotone, and of first order at extrema. The limiter decides how
sharp fronts stay:

.. code:: python

    x = np.linspace(0, 1, 100, endpoint=False)
    dx = x[1] - x[0]
    square = np.where(np.abs(x - 0.5) < 0.15, 1.0, 0.0)
    t = np.linspace(0, 1, 251)  # Courant number 0.4

    for limiter in ("minmod", "van Leer", "MC", "superbee"):
        d_dx = TVD(0, dx, periodic=True, limiter=limiter)
        u = TimeDependentPDE(-d_dx, square, None, t).solve(method="ssprk3")
        print(limiter, u.min() >= 0, u.max() <= 1, np.abs(u - square).mean())
    # minmod True True 0.063
    # van Leer True True 0.043
    # MC True True 0.038
    # superbee True True 0.018

``minmod`` is the most diffusive limiter and ``superbee`` the least; the
default, ``van Leer``, and ``MC`` (monotonized central) lie in between.
``superbee`` keeps jumps sharpest, but it also steepens smooth waves into
something like steps, so for smooth parts of a solution, ``van Leer`` and
``MC`` are the better choices. A limiter can also be any function
``phi(r)`` of an array, for example ``limiter=lambda r: np.maximum(0,
np.minimum(1, r))`` for minmod; :doc:`../theory/upwind-schemes` explains
which functions make a TVD scheme.

ENO
---

``ENO`` (essentially non-oscillatory) chooses for each grid point the
smoothest of several candidate stencils on the upwind side and uses only
that one. ``order=2`` takes two points and gives a scheme much like
``TVD`` with ``minmod``; ``order=3`` (default) takes three points and is of
third order wherever the solution is smooth, also at extrema:

.. code:: python

    for d_dx in (ENO(0, dx, periodic=True, order=2), ENO(0, dx, periodic=True)):
        u = TimeDependentPDE(-d_dx, square, None, t).solve(method="ssprk3")
        print(d_dx, np.abs(u - square).mean())
    # ENO2(d/dx0) 0.063
    # ENO3(d/dx0) 0.042

ENO schemes are not strictly TVD: they can create new extrema, but only of
the size of the truncation error. WENO combines the same three-point
candidates as ENO3 with smooth weights instead of picking one, and is of
fifth order.

Which Scheme?
-------------

All three nonlinear schemes take the same arguments: the axis, the grid
spacing (they need an equidistant grid), ``periodic``, the direction of the
flow and, for conservation laws, the flux. As a rule of thumb:

- ``WENO`` for the best accuracy where the solution is smooth, with tiny
  over- and undershoots at jumps;
- ``TVD`` where new maxima or minima must not appear at all, for example
  for concentrations that cannot be negative;
- ``ENO`` in between, of third order also at smooth extrema, where ``TVD``
  is of first order.

The gallery example :doc:`../gallery/flux_limiters` compares them on a
square wave and a smooth wave.

Time Stepping
-------------

A TVD scheme keeps the total variation bounded with forward Euler steps up
to the Courant number :math:`|c|\,\Delta t / h = 1/2`. Forward Euler is
of first order in time, though. The method ``'ssprk3'`` of
``TimeDependentPDE`` is the strong-stability-preserving Runge-Kutta method
of third order of Shu and Osher: each of its steps is an average of forward
Euler steps, so it keeps every bound that forward Euler keeps, with the same
time step, and is of third order. It is the method of choice for TVD, ENO
and WENO schemes:

.. code:: python

    u = TimeDependentPDE(-TVD(0, dx, periodic=True), square, None, t).solve(
        method="ssprk3"
    )

The methods ``'ssprk43'`` (order 3) and ``'ssprk104'`` (order 4) are built
from forward Euler steps as well and allow two and six times the time step
at 4/3 and 10/3 times the work per step; see
:ref:`More Runge-Kutta Methods <more-runge-kutta-methods>`.

``'rk4'`` mostly works as well, but gives no such guarantee.

Conservation Laws
-----------------

For conservation laws :math:`u_t + F(u)_x = 0`, pass the flux :math:`F` and
its derivative :math:`F'`, the speed, to ``WENO``, ``ENO`` or ``TVD``. It then returns
:math:`\partial F(u)/\partial x`, with the flux split into a part that moves
to the right and one that moves to the left, each differentiated from its
upwind side (Lax-Friedrichs splitting). For the Burgers equation,
:math:`F(u) = u^2/2`:

.. code:: python

    x = np.linspace(0, 1, 200, endpoint=False)
    dx = x[1] - x[0]
    d_flux = WENO(0, dx, periodic=True, flux=lambda u: u**2 / 2, speed=lambda u: u)
    u0 = np.sin(2 * np.pi * x)
    t = np.linspace(0, 0.5, 251)
    bc = BoundaryConditions(x.shape)
    u = TimeDependentPDE(-d_flux, u0, bc, t).solve(method="ssprk3")

The gallery examples :doc:`../gallery/advection_schemes`,
:doc:`../gallery/flux_limiters` and :doc:`../gallery/burgers` compare the
schemes, and
:doc:`../theory/upwind-schemes` explains how they work.
