=====================
Analysis of Schemes
=====================

.. versionadded:: 0.17.0

The module ``findiff.analysis`` answers the classical questions about a
finite difference scheme without running it. How accurately does it treat
waves of each length? Which time steps are stable? What is the leading term
of its truncation error? Which equation does the discrete scheme actually
solve? The theory behind the answers is in :doc:`../theory/fourier-analysis`
and :doc:`../theory/time-dependent`.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff
    from findiff.analysis import (
        courant_number,
        leading_error_term,
        modified_equation,
        modified_wavenumber,
        resolving_efficiency,
        stability_function,
        stable_time_step,
        symbol,
    )


The Symbol of an Operator
-------------------------

On an unbounded uniform grid, a linear operator with constant coefficients
turns the Fourier mode :math:`e^{ikx}` into a multiple of itself. The factor
is the *symbol* :math:`\sigma`, a function of the scaled wavenumber
:math:`\theta = k h`. For the exact second derivative it is :math:`-k^2`; the
second order finite difference gives :math:`-4 \sin^2(\theta / 2) / h^2`:

.. code:: python

    h = 0.01
    symbol(Diff(0, h) ** 2, np.pi / 2)   # -20000 = -2 / h**2, exact: -24674

The operator can be any combination of explicit, compact, upwind and
staggered derivatives with constant coefficients. For an operator along several
axes, pass one wavenumber per axis:

.. code:: python

    laplacian = Diff(0, h) ** 2 + Diff(1, h) ** 2
    symbol(laplacian, (np.pi, np.pi))    # -80000 = -8 / h**2

The symbol of a periodic operator gives its eigenvalues: for
:math:`\theta = 2 \pi j / n`, :math:`j = 0, \ldots, n - 1`, they are exactly
the eigenvalues of its matrix on a grid of :math:`n` points.


The Modified Wavenumber
-----------------------

A finite difference for the *n*-th derivative acts like the exact derivative
for another wavenumber :math:`k'`, the *modified wavenumber*.
``modified_wavenumber`` returns :math:`(k' h)^n`, which is
:math:`\theta^n` for the exact derivative:

.. code:: python

    theta = np.array([np.pi / 4, np.pi / 2])
    modified_wavenumber(Diff(0, h, acc=4), theta).real   # [0.776, 1.333], exact: [0.785, 1.571]

The result is complex. Its real part describes the *dispersion*, the
imaginary part the *dissipation*: centered schemes have none, upwind schemes
damp short waves (for the first derivative, a negative imaginary part damps
the mode):

.. code:: python

    modified_wavenumber(Diff(0, h, upwind=1.0, acc=3), theta)
    # [0.776 - 0.029j, 1.333 - 0.333j]

For compact schemes, the real part is
:meth:`CompactScheme.modified_wavenumber
<findiff.CompactScheme.modified_wavenumber>`. ``resolving_efficiency`` gives
the fraction of :math:`[0, \pi]` that a derivative resolves with a relative
error below ``tol`` (Lele, 1992); a scheme with efficiency :math:`e` needs about
:math:`2/e` points per wavelength:

.. code:: python

    resolving_efficiency(Diff(0, h, acc=6), tol=0.01)               # 0.35
    resolving_efficiency(Diff(0, h, acc=4, optimized=7), tol=0.01)  # 0.49

The gallery example
:doc:`../gallery/modified_wavenumber` compares the modified wavenumbers of
several schemes.


Stable Time Steps
-----------------

A method of lines solver (:doc:`time-dependent-pdes`) for
:math:`u_t = L u` multiplies the component of each eigenvalue :math:`\lambda`
of :math:`L` by :math:`R(\Delta t \lambda)` per step. ``stability_function``
returns :math:`R` for the methods of ``TimeDependentPDE``:

.. code:: python

    R = stability_function("rk4")
    abs(R(2.8j))       # 0.93: stable
    abs(R(2.9j))       # 1.19: unstable

``stable_time_step`` returns the largest :math:`\Delta t` such that this and
every smaller time step has :math:`|R(\Delta t \lambda)| \le 1` for all
eigenvalues of the operator on a given grid. (Modes that grow in the exact
solution, with :math:`\mathrm{Re}\,\lambda > 0`, may grow up to twice as
fast.) For the heat equation with forward Euler, this is the classical
:math:`h^2 / (2D)`; for upwind advection, the Courant condition
:math:`a \Delta t / h \le 1`:

.. code:: python

    x = np.linspace(0, 1, 100, endpoint=False)
    h = x[1] - x[0]

    D = 0.1
    heat = D * Diff(0, h, periodic=True) ** 2
    stable_time_step(heat, x.shape, "forward-euler")     # 0.0005 = h**2 / (2 D)

    a = 2.0
    upwind = -a * Diff(0, h, periodic=True, upwind=a, acc=1)
    stable_time_step(upwind, x.shape, "forward-euler")   # 0.005 = h / a

    centered = -a * Diff(0, h, periodic=True, acc=4)
    stable_time_step(centered, x.shape, "rk4")           # 2.06 h / a
    stable_time_step(centered, x.shape, "forward-euler") # 0: never stable
    stable_time_step(centered, x.shape, "crank-nicolson")  # inf: always stable

With ``bcs``, the values at Dirichlet points are held fixed, as in
``TimeDependentPDE``. On grids with up to 400 points all eigenvalues are
computed. On larger grids the values of the symbol take their place, which
are the eigenvalues on a periodic grid; for operators without a symbol, such
as those with coefficient arrays, the result is an estimate.

Eigenvalues alone do not decide for operators whose matrix is not normal,
such as upwind differences on a grid that is not periodic: all eigenvalues
of the first order upwind stencil with an inflow condition are
:math:`-a/h`, which would allow :math:`a \Delta t / h \le 2`, but errors
grow by many orders of magnitude on their way across the grid for every
Courant number above 1. For such operators the condition must hold for the
symbol at all wavenumbers as well (the von Neumann condition):

.. code:: python

    inflow = BoundaryConditions(x.shape)
    inflow[0] = 0
    upwind = -a * Diff(0, h, upwind=a, acc=1)  # the same grid, not periodic
    stable_time_step(upwind, x.shape, "forward-euler", inflow)  # 0.005 = h / a

``courant_number`` gives :math:`|a| \Delta t / h`, also for velocity fields
and several axes:

.. code:: python

    courant_number(a, 0.004, h)                          # 0.8
    courant_number((u, v), dt, (hx, hy))                 # max of |u| dt/hx + |v| dt/hy

The gallery example :doc:`../gallery/stability_regions` shows the stability
regions with the eigenvalues of diffusion and advection.


The Leading Error Term
----------------------

``leading_error_term`` returns the leading term of the truncation error of a
derivative in the interior of the grid,
:math:`f^{(n)}_\text{approx} = f^{(n)} + c\, h^p f^{(m)} + \ldots`:

.. code:: python

    leading_error_term(Diff(0, h))          # ErrorTerm(coefficient=1/6, power=2, deriv=3)
    print(leading_error_term(Diff(0, h)))   # 1/6 h^2 f^(3)

    print(leading_error_term(Diff(0, h, acc=4)))                # -1/30 h^4 f^(5)
    print(leading_error_term(Diff(0, h, compact=3, acc=4)))     # -1/180 h^4 f^(5)
    print(leading_error_term(Diff(0, h, to="midpoints")))       # 1/24 h^2 f^(3)

The compact scheme of fourth order is six times as accurate as the explicit one,
and the derivative at the midpoints four times as accurate as the centered one
on the nodes.


The Modified Equation
---------------------

The numerical solution of a scheme for :math:`u_t = L u` solves another
equation, the *modified equation* (Warming and Hyett, 1974),

.. math::

    u_t = \sum_m b_m \frac{\partial^m u}{\partial x^m},

more accurately than the original one. Its terms beyond the original ones show
what the scheme does wrong: even derivatives add diffusion (or
anti-diffusion), odd ones dispersion. For the upwind scheme with forward Euler,
the modified equation of :math:`u_t + a u_x = 0` is
:math:`u_t + a u_x = \frac{ah}{2}(1 - \nu) u_{xx} + \ldots` with the Courant
number :math:`\nu = a \Delta t / h`:

.. code:: python

    h, dt = 0.01, 0.004
    modified_equation(-a * Diff(0, h, upwind=a, acc=1), "forward-euler", dt, max_deriv=3)
    # {1: -2.0, 2: 0.002, 3: 4e-06}

The numerical diffusion :math:`a h (1 - \nu) / 2 = 0.002` vanishes for
:math:`\nu = 1`, where the scheme is exact. Without ``method``, the result is
the modified equation of the semi-discrete problem, exact in time; for the
centered derivative, its leading error is dispersive:

.. code:: python

    modified_equation(-a * Diff(0, h), max_deriv=3)
    # {1: -2.0, 3: -3.33e-05}, i.e. -a h**2 / 6 u_xxx
