==============================
Time-Dependent PDEs
==============================

*findiff* can solve time-dependent PDEs of the form

.. math::

   \frac{\partial u}{\partial t} = L(u) + s(t)
   \qquad \text{or} \qquad
   \frac{\partial^2 u}{\partial t^2} = L(u) + s(t)

(e.g. diffusion or wave equations, with an optional source term :math:`s`)
using the Method of Lines (MOL). The spatial operator :math:`L` is
discretised with *findiff*'s finite difference operators, and the
resulting system of ODEs is advanced in time with one of several
built-in time-stepping methods.

.. versionadded:: 0.14

.. contents:: Contents
   :local:


Quick Start: 1D Heat Equation
-------------------------------

Solve :math:`u_t = D\, u_{xx}` on :math:`[0, 1]` with
:math:`u(0)=u(1)=0` and initial condition :math:`u_0 = \sin(\pi x)`:

.. code:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx = 101
    x = np.linspace(0, 1, nx)
    dx = x[1] - x[0]
    D = 0.01

    L = D * Diff(0, dx)**2
    u0 = np.sin(np.pi * x)

    bc = BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = 0

    t = np.linspace(0, 1, 500)

    pde = TimeDependentPDE(L, u0, bc, t)
    u_final = pde.solve()   # returns the solution at t=1

    # Compare with exact solution
    u_exact = np.sin(np.pi * x) * np.exp(-D * np.pi**2 * t[-1])
    print("Max error:", np.max(np.abs(u_final - u_exact)))


Time-Stepping Methods
-----------------------

The method is selected via the ``method`` parameter of
:meth:`~findiff.ivp.TimeDependentPDE.solve`. Six methods with a fixed time
step are built in:

.. list-table::
   :header-rows: 1
   :widths: 25 15 20 40

   * - Method
     - Order
     - Type
     - Notes
   * - ``'forward-euler'``
     - 1
     - Explicit
     - Simple but requires small time steps (CFL condition).
   * - ``'ssprk3'``
     - 3
     - Explicit
     - Keeps the total variation and the maximum bounded like forward Euler;
       for TVD, ENO and WENO schemes (see :doc:`upwind-and-weno`).
   * - ``'rk4'``
     - 4
     - Explicit
     - High accuracy per step; still subject to CFL stability.
   * - ``'backward-euler'``
     - 1
     - Implicit
     - Unconditionally stable; low accuracy.
   * - ``'crank-nicolson'``
     - 2
     - Implicit
     - Unconditionally stable; good balance of accuracy and
       stability (default).
   * - ``'verlet'``
     - 2
     - Explicit
     - Only for problems of second order in time (wave equations);
       conserves energy over long times.

**Explicit methods** evaluate the spatial operator directly at each
step and are fast per step, but the time step is limited by stability
(roughly :math:`\Delta t < \Delta x^2 / (2D)` for diffusion problems).
They require all boundary conditions to be Dirichlet.

**Implicit methods** solve a sparse linear system at each step.  They
are unconditionally stable, so large time steps are possible.  They
support Dirichlet, Neumann, and Robin boundary conditions.

.. code:: python

    # Explicit: Forward Euler
    u = pde.solve(method='forward-euler')

    # Explicit: Runge-Kutta 4
    u = pde.solve(method='rk4')

    # Implicit: Backward Euler
    u = pde.solve(method='backward-euler')

    # Implicit: Crank-Nicolson (default)
    u = pde.solve(method='crank-nicolson')

More methods are described below: the IMEX methods ``'imex-euler'``,
``'imex-rk2'`` and ``'imex-rk3'`` for a stiff linear and a nonstiff
nonlinear part (`Implicit-Explicit Methods`_), the integrators of SciPy
``'RK45'``, ``'RK23'``, ``'DOP853'``, ``'Radau'``, ``'BDF'`` and
``'LSODA'`` with adaptive time steps (`Adaptive Time Steps`_), the
multistep methods ``'ab2'`` to ``'ab4'``, ``'bdf2'`` to ``'bdf6'`` and
``'leapfrog'`` (`Multistep Methods`_), further explicit Runge-Kutta methods
``'ssprk2'``, ``'ssprk43'``, ``'ssprk104'``, ``'lsrk45'`` and any
:class:`~findiff.ButcherTableau` (`More Runge-Kutta Methods`_), and ``'adi'``
for diffusion in several dimensions (`ADI`_).


2D Heat Equation
-----------------

Solve :math:`u_t = D\,(\nabla^2 u)` on a unit square with zero
Dirichlet boundary conditions:

.. code:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx, ny = 51, 51
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    dx, dy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')

    D = 0.01
    L = D * (Diff(0, dx)**2 + Diff(1, dy)**2)

    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    bc = BoundaryConditions((nx, ny))
    bc[0, :] = 0
    bc[-1, :] = 0
    bc[:, 0] = 0
    bc[:, -1] = 0

    t = np.linspace(0, 0.5, 200)
    u_final = TimeDependentPDE(L, u0, bc, t).solve()


Advection with Periodic BCs
-----------------------------

Solve :math:`u_t = -c\, u_x` on :math:`[0, 2\pi)` with periodic
boundary conditions:

.. code:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx = 201
    c = 1.0
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    dx = x[1] - x[0]

    L = -c * Diff(0, dx, periodic=True)
    u0 = np.sin(x)

    # Empty BCs (periodic operator handles wrapping internally)
    bc = BoundaryConditions((nx,))

    t = np.linspace(0, 2 * np.pi, 1000)
    u_final = TimeDependentPDE(L, u0, bc, t).solve(method='rk4')

    # After one full period the wave should return to start
    print("Max error:", np.max(np.abs(u_final - u0)))


Time-Dependent Boundary Conditions and Sources
-----------------------------------------------

.. versionadded:: 0.16

Boundary values can be functions of time: assign a callable ``g(t)`` instead
of a number. This works for Dirichlet, Neumann and Robin conditions. The
callable may return a scalar, an array with the shape of the selected boundary
points, or an array with the shape of the whole grid.

A source term :math:`s` turns the problem into
:math:`u_t = L(u) + s(t)`. Pass it as an array (constant in time) or as a
callable ``s(t)``:

.. code-block:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx = 101
    x = np.linspace(0, 1, nx)
    dx = x[1] - x[0]

    bc = BoundaryConditions((nx,))
    bc[0] = lambda t: np.sin(2 * np.pi * t)       # oscillating temperature
    bc[-1] = Diff(0, dx), lambda t: 0.1 * t       # growing heat flux

    heating = lambda t: np.exp(-((x - 0.5) / 0.1) ** 2) * (t < 1)

    t = np.linspace(0, 2, 401)
    u = TimeDependentPDE(0.05 * Diff(0, dx)**2, np.zeros(nx), bc, t,
                         source=heating).solve()

Boundary values and sources are evaluated at the times each method requires
(including the intermediate stages of RK4), so all methods keep their order of
accuracy. Explicit methods still require Dirichlet conditions only.

``PDE`` (for boundary value problems) does not accept time-dependent boundary
conditions.


Nonlinear Equations
-------------------

The operator can also be a function of the solution, or of the solution
and the time, such as ``lambda u: d2(u) + u * (1 - u)`` for a
reaction-diffusion equation. The explicit methods evaluate it in each
stage; ``backward-euler`` and ``crank-nicolson`` solve a nonlinear system
in each step with Newton's method, best with the Jacobian of the operator
as ``jacobian=``. See :doc:`nonlinear-problems` and the gallery example
:doc:`../gallery/fisher_kpp`.


Implicit-Explicit Methods
-------------------------

Many equations have a stiff linear part, such as diffusion, and a nonlinear
part that is not stiff, such as a reaction. Implicit methods treat both
implicitly and need Newton's method in each step; explicit methods need
tiny time steps for the diffusion. **IMEX** methods treat the linear part
implicitly and the rest explicitly: each stage solves a linear system with
a fixed matrix, factorized once. Pass the linear part as the operator and
the rest as ``explicit``, a function of ``u`` or of ``u`` and ``t``:

.. code-block:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    x = np.linspace(0, 1, 201)
    d2 = Diff(0, x[1] - x[0]) ** 2

    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0

    u0 = np.sin(np.pi * x)
    t = np.linspace(0, 1, 101)     # 800 times the limit of forward Euler

    pde = TimeDependentPDE(d2, u0, bc, t, explicit=lambda u: u - u**3)
    u = pde.solve(method="imex-rk2")

Three methods are available, all of them with an implicit part that is
stable for any time step (L-stable):

- ``'imex-euler'``: first order; backward Euler for the linear part,
  forward Euler for the rest.
- ``'imex-rk2'``: second order, the method ARS(2,2,2) of Ascher, Ruuth and
  Spiteri.
- ``'imex-rk3'``: third order, ARS(3,4,3). For very stiff problems its order
  can drop towards two.

The time step is still limited by the explicit part: for a reaction
:math:`f(u)` roughly by :math:`\Delta t\, |f'(u)| \lesssim 1`. Time-dependent
boundary values, Neumann and Robin conditions and sources work as for
the implicit methods. The operator must be linear. ``explicit`` also works
with all other methods, which then simply add it to the operator. See the
gallery example :doc:`../gallery/allen_cahn`.

.. versionadded:: 0.17.0


Multistep Methods
-----------------

Multistep methods use the solutions of several earlier time steps, so they
reach a high order with one evaluation of the operator (explicit) or one
linear system (implicit) per step. They need equally spaced times ``t``.

.. list-table::
   :header-rows: 1
   :widths: 25 15 20 40

   * - Method
     - Order
     - Type
     - Notes
   * - ``'ab2'``, ``'ab3'``, ``'ab4'``
     - 2, 3, 4
     - Explicit
     - Adams-Bashforth; one evaluation per step, but smaller stability
       regions than Runge-Kutta methods of the same order.
   * - ``'bdf2'`` ... ``'bdf6'``
     - 2 ... 6
     - Implicit
     - Backward differentiation formulas for stiff problems; they damp
       the stiff modes, like backward Euler, at a higher order. ``'bdf2'``
       is stable for every decaying mode, the higher orders for all but
       those that oscillate much faster than they decay. They also solve algebraic equations
       (``mass``).
   * - ``'leapfrog'``
     - 2
     - Explicit
     - :math:`u^{n+1} = u^{n-1} + 2 \Delta t\, L(u^n)` for waves and
       advection; neither damps nor amplifies, but is unstable for diffusion.

The first steps, for which there are not enough earlier solutions yet,
are taken with RK4 (explicit methods) or with backward Euler extrapolated
to the order of the method (BDF), so the whole solution has the order of
the method.

BDF methods are the method of choice for stiff problems with rough data.
Crank-Nicolson is of order 2 as well, but it does not damp the stiff
modes: they flip their sign from step to step and decay slowly. For heat
diffusing from a block with sharp edges, with time steps 80 times the
limit of the explicit methods:

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, TimeDependentPDE

    x = np.linspace(0, 1, 201)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    u0 = np.where(np.abs(x - 0.5) < 0.25, 1.0, 0.0)

    t_fine = np.linspace(0, 0.01, 2001)
    reference = TimeDependentPDE(Diff(0, h) ** 2, u0, bc, t_fine).solve("bdf4")

    t = np.linspace(0, 0.01, 11)
    for method in ("backward-euler", "crank-nicolson", "bdf2", "bdf4"):
        u = TimeDependentPDE(Diff(0, h) ** 2, u0, bc, t).solve(method)
        print(method, np.abs(u - reference).max())

.. code:: text

    backward-euler 0.0081
    crank-nicolson 0.24
    bdf2 0.00086
    bdf4 0.00032

The leapfrog method keeps the amplitude of waves: for advection with
central differences on a periodic grid, the quantity
:math:`\langle u^{n+1}, u^n \rangle` is conserved exactly. Its second,
parasitic solution, which flips its sign from step to step, can be damped
with the filter of Robert and Asselin, ``asselin`` (typically 0.01 to 0.1),
at the cost of some damping of the waves and of the order:

.. code:: python

    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    advection = -1 * Diff(0, h, periodic=True)
    t = np.linspace(0, 10, 2001)

    pde = TimeDependentPDE(advection, np.sin(2 * np.pi * x), None, t)
    np.abs(pde.solve("leapfrog")).max()  # 0.9995
    np.abs(pde.solve("leapfrog", asselin=0.05)).max()  # 0.949

The stability regions of all methods are drawn by
:func:`~findiff.analysis.stability_function` (see :doc:`analysis`); for a
multistep method, it gives the largest modulus of the roots of the
characteristic polynomial.

.. versionadded:: 0.17.0


.. _more-runge-kutta-methods:

More Runge-Kutta Methods
------------------------

Besides ``'ssprk3'`` and ``'rk4'``, four explicit Runge-Kutta methods are
built in:

.. list-table::
   :header-rows: 1
   :widths: 25 15 15 45

   * - Method
     - Order
     - Stages
     - Notes
   * - ``'ssprk2'``
     - 2
     - 2
     - Strong stability preserving (Heun's method), SSP coefficient 1.
   * - ``'ssprk43'``
     - 3
     - 4
     - SSP coefficient 2: twice the time step of ``'ssprk3'`` for a third
       more work.
   * - ``'ssprk104'``
     - 4
     - 10
     - SSP coefficient 6, the most efficient SSP method of order 4
       (Ketcheson); stores only two arrays.
   * - ``'lsrk45'``
     - 4
     - 5
     - Low storage (Carpenter and Kennedy): two arrays; a larger stability
       region than RK4.

A *strong stability preserving* (SSP) method keeps the total variation and
the maximum of the solution bounded, as a forward Euler step does, for time
steps up to its SSP coefficient times the forward Euler limit. This matters
for the TVD, ENO and WENO schemes of :doc:`upwind-and-weno`, which are
free of oscillations only for such time steps. Per evaluation of the
operator, ``'ssprk104'`` gets furthest. TVD schemes keep the total
variation with forward Euler up to the Courant number 1/2, so ``'ssprk3'``
may take steps of half a cell and ``'ssprk104'`` of three cells:

.. code:: python

    import numpy as np
    from findiff import TimeDependentPDE, TVD

    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]
    square = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)
    advection = -TVD(0, h, periodic=True, limiter="minmod")

    for method, courant, stages in (("ssprk3", 0.5, 3), ("ssprk104", 3.0, 10)):
        steps = int(np.ceil(1 / (courant * h)))
        t = np.linspace(0, 1, steps + 1)
        u = TimeDependentPDE(advection, square, None, t).solve(method)
        print(method, steps * stages, u.min() >= -1e-10, u.max() <= 1)

.. code:: text

    ssprk3 600 True True
    ssprk104 340 True True

Both keep the square wave free of over- and undershoots; ``'ssprk104'``
needs little more than half as many evaluations of the operator.

**Your own method.** Any explicit Runge-Kutta method can be given by its
Butcher tableau, the coefficients :math:`a_{ij}` and the weights
:math:`b_i` (the nodes :math:`c_i` are the row sums). The tableau checks its
order conditions up to order 5:

.. code:: python

    from findiff import ButcherTableau, Diff
    from findiff.analysis import stable_time_step

    rk38 = ButcherTableau(
        [[0, 0, 0, 0], [1 / 3, 0, 0, 0], [-1 / 3, 1, 0, 0], [1, -1, 1, 0]],
        [1 / 8, 3 / 8, 3 / 8, 1 / 8],
    )
    rk38.order  # 4
    rk38.stability_function(-2.0)  # R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24

    u = TimeDependentPDE(-Diff(0, h, periodic=True), np.sin(2 * np.pi * x),
                         None, np.linspace(0, 1, 101)).solve(rk38)
    stable_time_step(-Diff(0, h, periodic=True), x.shape, rk38)  # 2.83 h

The time step check of ``solve`` and the functions of :mod:`findiff.analysis`
(:func:`~findiff.analysis.stability_function`,
:func:`~findiff.analysis.stable_time_step`,
:func:`~findiff.analysis.modified_equation`) take a tableau as well. Like
the other explicit methods, the Runge-Kutta methods need Dirichlet
conditions and are for problems of first order in time. See
:doc:`../theory/time-dependent` for the theory.

.. versionadded:: 0.17.0


Adaptive Time Steps
-------------------

The integrators of SciPy's ``scipy.integrate.solve_ivp`` choose their
time steps themselves, from an estimate of the error of each step. Pass
their name as the method; the times ``t`` are then only the times at which
the solution is returned:

.. code-block:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    x = np.linspace(0, 1, 101)
    dx = x[1] - x[0]
    d2 = Diff(0, dx) ** 2

    bc = BoundaryConditions(x.shape)
    bc[0] = (Diff(0, dx), 0)       # Neumann conditions are fine
    bc[-1] = 1

    t = [0, 0.01, 0.1, 1, 10]
    sol = TimeDependentPDE(d2, np.zeros_like(x), bc, t).solve(
        method="BDF", store_every=1, rtol=1e-8, atol=1e-10)
    sol.u[-1]                      # nearly 1 everywhere

- ``'RK45'``, ``'RK23'`` and ``'DOP853'`` are explicit Runge-Kutta methods
  of order 5, 3 and 8. Their steps are limited by stability, as for any
  explicit method, so they suit nonstiff problems such as waves.
- ``'Radau'``, ``'BDF'`` and ``'LSODA'`` are for **stiff** problems such as
  diffusion: implicit methods (``'LSODA'`` switches between both kinds)
  that use the Jacobian of the operator. For a linear operator *findiff*
  passes its sparse matrix; for a nonlinear one, the Jacobian given as
  ``jacobian=``, or else one computed by finite differences with the
  sparsity pattern of the operator (:doc:`nonlinear-problems`).

Further keyword arguments of ``solve`` go to ``solve_ivp``, such as
``rtol`` and ``atol`` (*findiff* sets ``rtol=1e-6`` and ``atol=1e-9``) or
``max_step``. ``solver``, ``callback`` and ``filter`` are not available.
The boundary conditions of all kinds are eliminated: the values at the
boundary points follow from those at the other points
(:doc:`../theory/time-dependent`). Problems of second order in time work
too. If the integrator fails, ``solve`` raises a ``RuntimeError`` with the
message of SciPy. See the gallery example :doc:`../gallery/stiff_integrators`.

.. versionadded:: 0.17.0


ADI
---

The alternating direction implicit method (``'adi'``) solves diffusion
problems in two and three dimensions with second order, stable for any time
step, at a cost that grows only linearly with the number of grid points: it
treats one axis after the other implicitly, so that each linear system
couples only the points along single grid lines.

.. code-block:: python

    import numpy as np
    from findiff import Diff, Laplacian, TimeDependentPDE, BoundaryConditions

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0

    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    t = np.linspace(0, 0.1, 51)
    u = TimeDependentPDE(Laplacian(h=[h, h]), u0, bc, t).solve(method="adi")

The operator must be a sum of terms along single axes, such as
:math:`a(x, y)\,\partial_x^2 + b\,\partial_y^2 + c(x, y)`; mixed
derivatives cannot be split. Only Dirichlet conditions are supported, also
with time-dependent values, and sources. For other problems use
``'crank-nicolson'``. See the gallery example :doc:`../gallery/adi`.

.. versionadded:: 0.17.0


Second Order in Time: the Wave Equation
---------------------------------------

.. versionadded:: 0.16

Pass the initial velocity ``v0`` to solve problems of second order in time,
:math:`u_{tt} = L(u) + s(t)`, such as the wave equation
:math:`u_{tt} = c^2 u_{xx}`:

.. code-block:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx, c = 201, 1.0
    x = np.linspace(0, 1, nx)
    dx = x[1] - x[0]

    bc = BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = 0

    u0 = np.exp(-((x - 0.5) / 0.05) ** 2)    # Gaussian pulse at rest
    t = np.arange(0, 2, 0.5 * dx / c)

    sol = TimeDependentPDE(c**2 * Diff(0, dx)**2, u0, bc, t,
                           v0=np.zeros(nx)).solve(method="verlet", store_every=10)
    sol.u    # displacement snapshots
    sol.v    # velocity snapshots

Available methods:

- ``'verlet'``: explicit Stoermer-Verlet, second order. Conserves energy over
  long times; the method of choice for waves. Stable for
  :math:`c\,\Delta t / \Delta x \lesssim 1` (Dirichlet conditions only).
- ``'rk4'``: explicit, fourth order (Dirichlet conditions only).
- ``'crank-nicolson'``: implicit, second order, unconditionally stable and
  energy-conserving (equivalent to the Newmark method with
  :math:`\beta = 1/4, \gamma = 1/2`). Supports Neumann and Robin conditions.
- ``'backward-euler'``: implicit, first order, damps the solution.
- ``'RK45'``, ``'DOP853'``, ``'Radau'`` and the other integrators of SciPy
  (`Adaptive Time Steps`_).

``'forward-euler'`` is not available, since it is unstable for undamped waves.
Time-dependent boundary values and source terms work as for first-order
problems.

Damping and absorbing layers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``damping=`` adds a damping term, :math:`u_{tt} = L(u) - \gamma u_t + s(t)`,
with a number or an array :math:`\gamma \ge 0` with the shape of the grid.
All methods for problems of second order in time take it; ``'verlet'``
integrates the damping exactly and stays stable for any :math:`\gamma`.

Damping in a layer along the edges of the grid absorbs waves that would
otherwise be reflected there. :meth:`PML.damping <findiff.PML.damping>`
gives the damping of such a layer for the wave speed :math:`c`:

.. code-block:: python

    import numpy as np
    from findiff import Diff, PML, TimeDependentPDE, BoundaryConditions

    x = np.linspace(-3, 3, 601)
    dx = x[1] - x[0]
    pml = PML(x, width=1.0, reflection=1e-3)

    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0

    u0 = (1 - 2 * (x / 0.1) ** 2) * np.exp(-(x / 0.1) ** 2)  # Ricker wavelet
    t = np.arange(0, 6, 0.5 * dx)
    u = TimeDependentPDE(Diff(0, dx)**2, u0, bc, t, v0=np.zeros_like(x),
                         damping=pml.damping(speed=1.0)).solve(method="verlet")
    abs(u[pml.interior]).max()           # the pulse has left: 0.0014

Unlike the PML of the Helmholtz equation, a damping layer is not perfectly
matched: where the damping changes, it reflects a little, the more the
longer the waves are compared with the layer. Layers several wavelengths
wide with ``reflection`` around ``1e-3`` work well. A pulse with a nonzero
mean, such as a Gaussian, leaves a displacement in the layer that decays
only slowly; here it would leave 6 % behind instead of 0.14 %. See the
gallery example :doc:`../gallery/absorbing_layers`.

.. versionadded:: 0.17.0

Stability of high-order operators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On non-periodic equidistant grids, the one-sided boundary stencils of high
accuracy orders give the discrete second derivative eigenvalues that make the
solution grow exponentially, regardless of the time-stepping method: complex
eigenvalues (fatal for wave equations) from ``acc=4`` on, and eigenvalues with
positive real part (fatal for any time-dependent problem) from ``acc=6`` on.

Use ``boundary="centered"`` in that case. Points near the boundary then use
the widest centered stencil that fits into the grid, which keeps the spectrum
real and negative for any ``acc``:

.. code-block:: python

    L = c**2 * Diff(0, dx, acc=6, boundary="centered")**2

The accuracy drops towards the boundary (to second order next to it), but the
global error of time-dependent problems typically still converges with
fourth to fifth order, much better than with ``acc=2``.

On non-uniform grids, second derivatives with ``acc=2`` and ``acc=4`` are
stable for both diffusion and waves.

``TimeDependentPDE`` checks the spectrum of each second derivative in the
operator and emits a ``RuntimeWarning`` if the problem would be unstable.

First derivatives with one-sided stencils have the same problem, for
example in advection with an inflow boundary, and so do boundary values set
at the boundary points. Summation-by-parts operators with penalty terms for
the boundary conditions are stable for any order, with a proof; see
:doc:`summation-by-parts`.


Systems of Equations
--------------------

Several coupled fields are one :class:`~findiff.BlockOperator` (see
:doc:`systems-of-pdes`) with a tuple of initial fields and a tuple of
boundary conditions, one ``BoundaryConditions`` or ``None`` per field.
The fields may live on different grids. Maxwell's equations in one
dimension, :math:`E_t = H_x`, :math:`H_t = E_x`, have the electric field
on the nodes and the magnetic field on the midpoints of a staggered grid,
with :math:`E = 0` on perfectly conducting walls:

.. code:: python

    import numpy as np
    from findiff import BlockOperator, BoundaryConditions, Diff, TimeDependentPDE

    n = 80
    h = 1 / n
    nodes = np.linspace(0, 1, n + 1)
    midpoints = (np.arange(n) + 0.5) * h

    maxwell = BlockOperator(
        [
            [None, Diff(0, h, to="nodes")],
            [Diff(0, h, to="midpoints"), None],
        ]
    )
    bc_E = BoundaryConditions(nodes.shape)
    bc_E[0] = 0
    bc_E[-1] = 0

    k = 2 * np.pi
    t = np.linspace(0, 1, 161)  # one period of the standing wave
    E, H = TimeDependentPDE(
        maxwell, (np.sin(k * nodes), np.zeros(n)), (bc_E, None), t
    ).solve("rk4")
    np.abs(E - np.sin(k * nodes)).max(), np.abs(H).max()  # 1.3e-06, 1.6e-03

``solve`` returns one array per field, and with ``store_every`` a
:class:`~findiff.ivp.MOLSolution` whose ``u`` is a tuple with the snapshots
of each field. All methods but ``'adi'`` work for systems, as do the
iterative solvers except multigrid. A source, the initial velocities
``v0`` of a problem of second order in time and ``damping`` are tuples with
one entry per field.

The right-hand side can also be a function of the tuple of fields, ``L(fields)``
or ``L(fields, t)``, which returns one array per equation; for the IMEX
methods, the linear part is a block operator and the rest the ``explicit``
term. A reaction between two diffusing species:

.. code:: python

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    d2 = Diff(0, h) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    diffusion = BlockOperator([[0.1 * d2, None], [None, 0.05 * d2]])

    def reaction(fields):
        u, v = fields
        return -u * v, u * v

    t = np.linspace(0, 2, 201)
    start = (np.sin(np.pi * x), 0.1 * np.ones_like(x))
    u, v = TimeDependentPDE(
        diffusion, start, (bc, None), t, explicit=reaction
    ).solve("imex-rk2")

The field :math:`v` has no boundary conditions here: without them, the
boundary points follow the equation like all others. A ``filter`` or a
``callback`` receives the tuple of fields as well.
:doc:`../gallery/gray_scott` grows patterns with the Gray-Scott system.

**Algebraic equations.** An equation without a time derivative,
:math:`0 = L_i(u)`, holds at all times and has a mass of 0 in
``mass``, one entry per field. Such systems need the method
``'backward-euler'``, which solves the algebraic equations at the end of
each step. For :math:`u_t = u_{xx} - w` with :math:`w = 2u`:

.. code:: python

    system = BlockOperator([[d2, -1], [2, -1]])
    t = np.linspace(0, 0.1, 101)
    u, w = TimeDependentPDE(
        system, (np.sin(np.pi * x), np.zeros_like(x)), (bc, None), t, mass=(1, 0)
    ).solve("backward-euler")
    np.abs(w - 2 * u).max()  # 3.5e-18

.. versionadded:: 0.17.0
    Systems of equations and ``mass``.


Complex-Valued Problems
-----------------------

Initial conditions, velocities, sources, boundary values and operator
coefficients may be complex. An example is the free Schroedinger equation
:math:`i\,u_t = -\tfrac{1}{2} u_{xx}`, i.e. :math:`u_t = \tfrac{i}{2} u_{xx}`,
for a moving wave packet:

.. code:: python

    import numpy as np
    from findiff import Diff, TimeDependentPDE, BoundaryConditions

    nx = 201
    x = np.linspace(-10, 10, nx)
    dx = x[1] - x[0]

    L = 0.5j * Diff(0, dx)**2
    u0 = np.exp(-x**2) * np.exp(2j * x)

    bc = BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = 0

    t = np.linspace(0, 1, 401)
    u = TimeDependentPDE(L, u0, bc, t).solve(method='crank-nicolson')

    # Crank-Nicolson conserves the norm of the wave function
    print(np.sum(np.abs(u0)**2) * dx, np.sum(np.abs(u)**2) * dx)

The solution is complex whenever one of the inputs is.


Using Iterative Solvers
-------------------------

For large problems, implicit methods can use iterative solvers with
preconditioning — the same interface as :meth:`PDE.solve`:

.. code:: python

    pde = TimeDependentPDE(L, u0, bc, t)
    u = pde.solve(
        method='crank-nicolson',
        solver='gmres',
        preconditioner='ilu',
        rtol=1e-10,
    )

Supported solvers: ``'cg'``, ``'gmres'``, ``'bicgstab'``, ``'lgmres'``,
``'minres'``, or a custom callable.  See :doc:`solving-pdes` for details.


Monitoring with Callbacks
---------------------------

Pass a ``callback`` function that is called after each time step.
Return ``False`` from the callback to stop early:

.. code:: python

    def monitor(step, t, u):
        if step % 100 == 0:
            print(f"Step {step}, t={t:.4f}, max|u|={np.max(np.abs(u)):.6f}")
        if np.max(np.abs(u)) < 1e-10:
            return False  # solution has decayed, stop early

    u = pde.solve(method='crank-nicolson', callback=monitor)


Storing Solution History
-------------------------

By default, :meth:`~findiff.ivp.TimeDependentPDE.solve` returns only
the final solution to save memory.  Use ``store_every`` to keep
snapshots:

.. code:: python

    # Store every 10th time step
    sol = pde.solve(method='crank-nicolson', store_every=10)
    print(sol.t.shape)      # (num_stored_steps,)
    print(sol.u.shape)      # (num_stored_steps, *spatial_shape)
    print(sol.final.shape)  # spatial_shape

    # Store all steps
    sol = pde.solve(method='crank-nicolson', store_every=1)

    # Access individual snapshots
    u_at_step_5 = sol[5]
    t_at_step_5 = sol.t[5]

When ``store_every`` is set, the return type is a
:class:`~findiff.ivp.MOLSolution` instead of a plain *ndarray*.


Choosing Time Steps
--------------------

**Explicit methods** are subject to the CFL stability condition.  For
diffusion problems with coefficient :math:`D`:

.. math::

   \Delta t < \frac{\Delta x^2}{2\, D}

If the time step is too large, the solution will blow up.  Forward Euler
is the most restrictive; RK4 has a somewhat larger stability region.

``solve`` checks this before it starts: for the explicit methods
(``forward-euler``, the Runge-Kutta and Adams-Bashforth methods, ``verlet``,
``leapfrog``) it estimates the eigenvalues
of the spatial operator and issues a ``RuntimeWarning`` if the time step lies
outside of the stability region of the method.  For operators whose matrix is
not normal, such as upwind differences with an inflow boundary, the
eigenvalues allow time steps with which errors grow by many orders of
magnitude on their way across the grid; the check then also takes the symbol
of the operator at all wavenumbers (the von Neumann condition), so that it
warns for Courant numbers above the usual limits.  The message states the
largest stable time step:

.. code:: text

    RuntimeWarning: The time step 0.001 is too large for the explicit method
    'rk4': the solution is unstable and will grow without bound. Use a time
    step of at most 0.000435 or an implicit method ('crank-nicolson',
    'backward-euler').

Some combinations are unstable for every time step, for example forward
Euler with central differences for the advection equation; the warning says
so.  Solutions that grow because the equation demands it, such as
:math:`u_t = 3u`, are not reported.

**Implicit methods** (Backward Euler, Crank-Nicolson) are
unconditionally stable — any time step will produce a bounded solution.
However, accuracy still improves with smaller steps:

- Backward Euler: :math:`O(\Delta t)` — first-order accurate
- Crank-Nicolson: :math:`O(\Delta t^2)` — second-order accurate

For most problems, **Crank-Nicolson is the recommended choice**: it
is unconditionally stable and second-order accurate.
