=================================
Upwind, TVD, ENO and WENO Schemes
=================================

The advection equation :math:`u_t + c\,u_x = 0` carries a function along
with the speed :math:`c`. Its discretization looks simple, but it is where
the choice of stencils matters most: centered stencils make waves of the
wrong speed and wiggles at fronts, and explicit time steps with them are
unstable or need care. This page explains how upwind stencils damp the
problem away and how the nonlinear TVD, ENO and WENO schemes avoid the
wiggles that remain. The
:doc:`guide <../guides/upwind-and-weno>` shows how to use them.

.. code:: python

    import numpy as np
    from findiff import ENO, TVD, Diff, coefficients

Upwind Stencils
---------------

Information travels with the flow, from upstream to downstream. An upwind
stencil for :math:`c > 0` takes more points from the left than from the
right. With :math:`p + 1` points it has the order :math:`p`, and *findiff*
places the points :math:`i - \lfloor p/2 \rfloor - 1, \dots, i + \lceil p/2
\rceil - 1`:

.. code:: python

    for p, offsets in ((1, [-1, 0]), (2, [-2, -1, 0]), (3, [-2, -1, 0, 1])):
        print(p, coefficients(1, offsets=offsets)["coefficients"])
    # 1: -1, 1;  2: 1/2, -2, 3/2;  3: 1/6, -1, 1/2, 1/3

These are the stencils of ``Diff(..., acc=p, upwind=c)``. For odd orders,
the stencil has one point more on the left than on the right; for even
orders two more, so that it ends at the point itself for :math:`p = 2` and
at :math:`i + 1` for :math:`p = 4`.

Damping
-------

Fourier analysis (see :doc:`fourier-analysis`) shows what the extra point
does. Applied to a wave :math:`e^{ikx}`, a stencil returns the wave times a
factor :math:`\lambda`, the eigenvalue of the operator. For the exact
derivative, :math:`-c\,\partial_x` has :math:`\lambda = -ick`: purely
imaginary, so the wave moves without changing its height. For a centered
stencil, :math:`\lambda` is purely imaginary too, but with a modified
wavenumber, so short waves move at the wrong speed. For an upwind stencil,
:math:`\lambda` has a negative real part, which damps the wave:

.. code:: python

    theta = np.linspace(0, np.pi, 5)  # k h from long waves to the shortest
    for p in (1, 3):
        stencil = Diff(0, 1.0, acc=p, upwind=1, periodic=True).matrix(16).toarray()[8]
        offsets = np.arange(16) - 8
        eigenvalue = -np.array([np.sum(stencil * np.exp(1j * offsets * t)) for t in theta])
        print(p, np.round(eigenvalue.real, 3))
    # 1: 0, -0.293, -1, -1.707, -2      (that is -(1 - cos kh))
    # 3: 0, -0.029, -0.333, -0.971, -1.333  (that is -(1 - cos kh)^2 / 3)

The first order stencil damps every wave, the long ones like
:math:`(kh)^2`: it adds a diffusion term :math:`\tfrac12 c h\,u_{xx}` to the
equation, which smears out every front. The third order stencil damps like
:math:`(kh)^4`, so long waves hardly at all, while the shortest waves, which
the grid cannot resolve anyway, lose most of their height in each step.

Stable Time Steps
-----------------

The eigenvalues decide which time steps are stable (see
:doc:`time-dependent`): :math:`\Delta t\,\lambda` must lie in the stability
region of the method for every wave. With the Courant number
:math:`C = |c|\,\Delta t/h`, the limits are:

=======================  =================  ==========
scheme                   forward Euler      RK4
=======================  =================  ==========
centered, ``acc=2``      unstable           2.83
centered, ``acc=4``      unstable           2.06
upwind, ``acc=1``        1                  1.39
upwind, ``acc=2``        unstable           0.70
upwind, ``acc=3``        unstable           1.75
upwind, ``acc=5``        unstable           1.73
=======================  =================  ==========

Centered stencils have purely imaginary eigenvalues, and forward Euler is
unstable for all of them. Upwind stencils of first order move the
eigenvalues into the stability region of forward Euler; those of higher
order bring the eigenvalues of the long waves so close to the imaginary
axis that forward Euler is still unstable, but RK4 (and other methods whose
stability region contains a piece of the imaginary axis) is fine.
``TimeDependentPDE`` checks the time step of explicit methods with the
eigenvalues of largest magnitude and of largest imaginary part, and on
small grids with all of them.

Godunov's Theorem
-----------------

A jump consists of waves of all lengths, and no linear scheme moves them all
correctly. Godunov (1959) showed more: a linear scheme that never creates
new maxima or minima, so that it does not oscillate, is at most of first
order. Higher order needs a scheme that adapts to the solution, a nonlinear
one.

All nonlinear schemes in *findiff* have the *conservation form*. For
:math:`c > 0`, they reconstruct a value :math:`\hat u_{i+1/2}` of :math:`u`
at the point :math:`x_{i+1/2}` halfway to the right neighbor from points on
the upwind side, and the derivative is the difference of the reconstructions
on both sides of a grid point,

.. math::

   \partial_x u(x_i) \approx \frac{\hat u_{i+1/2} - \hat u_{i-1/2}}{h}.

Summed over the grid, the differences cancel, so the schemes conserve the
integral of :math:`u`, and shocks move at the right speed. The schemes
differ in how they reconstruct. For :math:`c < 0`, everything is mirrored.

TVD Schemes and Flux Limiters
-----------------------------

The total variation :math:`TV(u) = \sum_i |u_{i+1} - u_i|` is the sum of
all ups and downs of :math:`u`. A new maximum or minimum adds to it, so a
scheme that never increases it, a *total variation diminishing* (TVD) scheme
(Harten 1983), does not oscillate. Harten gave a simple test: a time step
that can be written as

.. math::

   u_i^{n+1} = u_i^n - C_{i-1/2} \, (u_i^n - u_{i-1}^n)
   \quad\text{with}\quad 0 \le C_{i-1/2} \le 1

is TVD, since each new value is an average of two old ones.

``TVD`` reconstructs linearly from the upwind side, with a slope that a
*flux limiter* :math:`\phi` adjusts:

.. math::

   \hat u_{i+1/2} = u_i + \tfrac12 \phi(r_i)\,(u_{i+1} - u_i), \qquad
   r_i = \frac{u_i - u_{i-1}}{u_{i+1} - u_i}.

The ratio :math:`r_i` of consecutive differences is close to 1 where
:math:`u` is smooth, negative at an extremum and far from 1 at a jump. With
:math:`\phi = 1`, the derivative is the centered difference of second order;
with :math:`\phi(r) = r`, it is the upwind stencil of second order
(``acc=2``); with :math:`\phi = 0`, the first order upwind stencil. Inserted
into a forward Euler step with the Courant number :math:`C = c\,\Delta t/h`,
the reconstruction gives Harten's form with

.. math::

   C_{i-1/2} = C \left(1 + \tfrac12 \frac{\phi(r_i)}{r_i} -
   \tfrac12 \phi(r_{i-1})\right).

This lies between 0 and 1 if :math:`\phi(r) = 0` for :math:`r \le 0` and

.. math::

   0 \le \phi(r) \le \min(2r, 2) \quad\text{for}\quad r > 0,

and :math:`C \le 1/2`. This is Sweby's TVD region (Sweby 1984). For second
order where :math:`u` is smooth, :math:`\phi` also has to be 1 at
:math:`r = 1`. The limiters of *findiff* all have these properties:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - ``limiter``
     - :math:`\phi(r)` for :math:`r > 0`
     - by
   * - ``"minmod"``
     - :math:`\min(r, 1)`
     - Roe (1986)
   * - ``"van Leer"``
     - :math:`2r/(1 + r)`
     - van Leer (1974)
   * - ``"MC"``
     - :math:`\min(2r, (1 + r)/2, 2)`
     - van Leer (1977)
   * - ``"superbee"``
     - :math:`\max(\min(2r, 1), \min(r, 2))`
     - Roe (1986)

``minmod`` runs along the lower edge of the region for second order and
``superbee`` along its upper edge. The larger :math:`\phi`, the steeper the
reconstruction and the sharper fronts stay; ``superbee`` is steep enough to
turn smooth waves into steps over time.

At an extremum, :math:`r_i \le 0` and every TVD scheme falls back to the
first order stencil: a smooth maximum must not grow, and only first order
can guarantee that. So the largest error of a TVD scheme is of first order,
while the error away from the extrema, and so its mean, is of second:

.. code:: python

    for n in (100, 200, 400):
        x = np.linspace(0, 1, n, endpoint=False)
        d_dx = TVD(0, x[1] - x[0], periodic=True)
        error = np.abs(d_dx(np.sin(2 * np.pi * x)) - 2 * np.pi * np.cos(2 * np.pi * x))
        print(n, error.max(), error.mean())
    # 100  4.9e-02  4.9e-03
    # 200  2.5e-02  1.3e-03
    # 400  1.2e-02  3.2e-04

ENO
---

The ENO schemes (*essentially non-oscillatory*) of Harten, Engquist, Osher
and Chakravarthy (1987) give up the strict TVD property to avoid this loss
of accuracy. Instead of limiting a slope, they choose the stencil itself. To
reconstruct :math:`\hat u_{i+1/2}`, ENO starts from the point :math:`i` and
adds, one at a time, the neighbor on the side where the divided difference
is smaller in magnitude: first :math:`i - 1` if :math:`|u_i - u_{i-1}| \le
|u_{i+1} - u_i|`, otherwise :math:`i + 1`; then, for third order, the next
point on the side with the smaller second difference. A stencil that would
cross a jump has a large difference and is not chosen. ``ENO(..., order=2)``
then takes the line through the two points, and ``order=3`` the parabola
through the three points, which is one of the three candidates

.. math::

   q_0 &= \tfrac16(2u_{i-2} - 7u_{i-1} + 11u_i), \\
   q_1 &= \tfrac16(-u_{i-1} + 5u_i + 2u_{i+1}), \\
   q_2 &= \tfrac16(2u_i + 5u_{i+1} - u_{i+2}).

At an extremum the third order scheme simply takes another parabola, and it
keeps its order there:

.. code:: python

    for n in (100, 200, 400):
        x = np.linspace(0, 1, n, endpoint=False)
        d_dx = ENO(0, x[1] - x[0], periodic=True)
        error = np.abs(d_dx(np.sin(2 * np.pi * x)) - 2 * np.pi * np.cos(2 * np.pi * x))
        print(n, error.max())
    # 100  3.9e-04
    # 200  4.9e-05
    # 400  6.1e-06

The price is that ENO can create new extrema, but only of the size of the
truncation error. ``order=2`` takes the smaller of the two one-sided slopes,
as the minmod limiter does, except at extrema, where minmod takes slope zero.
It does not keep its order there: where the choice between the two lines
changes, the values on the two sides of a grid point have different errors,
and the derivative is off by :math:`h |u''| / 2`. So ``order=2`` is of second
order where :math:`u` is monotone, and in the mean, but of first order at
smooth extrema.

WENO
----

The WENO scheme of Jiang and Shu (1996) uses all three candidates
:math:`q_0, q_1, q_2` of ENO3 at once, with weights. The combination :math:`\tfrac1{10} q_0 + \tfrac6{10} q_1 + \tfrac3{10} q_2`
is the reconstruction of fifth order from all five points. WENO replaces the
weights :math:`d_k = (\tfrac1{10}, \tfrac6{10}, \tfrac3{10})` by

.. math::

   w_k = \frac{\alpha_k}{\sum_j \alpha_j}, \qquad
   \alpha_k = \frac{d_k}{(\varepsilon + \beta_k)^2},

where :math:`\beta_k` measures how rough :math:`u` is on stencil :math:`k`
(a sum of squared differences). Where :math:`u` is smooth, all
:math:`\beta_k` are about equal and :math:`w_k \approx d_k`: the scheme is of
fifth order. A stencil that crosses a jump has a large :math:`\beta_k` and a
weight close to zero: the scheme uses only the smooth side, almost like ENO.

In *findiff*, :math:`\varepsilon` is :math:`10^{-6}` times the square of the
variation of :math:`u`, its largest minus its smallest value, so that the
scheme depends neither on the units of :math:`u` nor on a constant added to
it. For :math:`c < 0`, the stencils are mirrored.

Flux Splitting
--------------

For a conservation law :math:`u_t + F(u)_x = 0`, the speed
:math:`F'(u)` can change its sign, as in the Burgers equation with
:math:`F = u^2/2`. The Lax-Friedrichs splitting writes the flux as

.. math::

   F(u) = F^+(u) + F^-(u), \qquad
   F^\pm(u) = \tfrac12\left(F(u) \pm \alpha u\right), \qquad
   \alpha = \max |F'(u)|,

where :math:`F^+` only moves to the right and :math:`F^-` only to the left,
since :math:`\alpha` is at least as large as every speed. ``WENO``,
``ENO`` and ``TVD`` differentiate :math:`F^+` with the stencils for
:math:`c > 0` and :math:`F^-` with those for :math:`c < 0`. The term
:math:`\alpha u` adds some damping, which is what keeps the shock sharp but
steady (see :doc:`../gallery/burgers`).

Time Stepping That Keeps the Bounds
-----------------------------------

The TVD property above holds for forward Euler steps with :math:`C \le
1/2`, and similar bounds for ENO and WENO hold for forward Euler too. Forward
Euler is only of first order in time, though, and other methods do not
automatically keep such bounds. The *strong-stability-preserving* Runge-Kutta
method of third order of Shu and Osher (1988), ``method="ssprk3"``, is built
from forward Euler steps:

.. math::

   u^{(1)} &= u^n + \Delta t\, L(u^n), \\
   u^{(2)} &= \tfrac34 u^n + \tfrac14 \left(u^{(1)} + \Delta t\,
   L(u^{(1)})\right), \\
   u^{n+1} &= \tfrac13 u^n + \tfrac23 \left(u^{(2)} + \Delta t\,
   L(u^{(2)})\right).

Each stage is an average, with positive weights, of forward Euler steps of
the same size :math:`\Delta t`. Every bound that forward Euler keeps, such
as :math:`TV(u^{n+1}) \le TV(u^n)` or :math:`\max u^{n+1} \le \max u^n`,
the averages keep too, with the same time step (Gottlieb, Shu and Tadmor
2001). For linear problems, the method is the classic Runge-Kutta method of
third order, with the stability function :math:`1 + z + z^2/2 + z^3/6`. Its
stability region contains the imaginary axis up to :math:`\sqrt 3`, so
``ssprk3`` can also be used with upwind stencils of higher order, and
``TimeDependentPDE`` checks its time steps like those of the other explicit
methods. Methods with more stages allow larger steps: ``ssprk43`` twice and
``ssprk104`` six times the forward Euler step (Kraaijevanger 1991, Ketcheson
2008; see :doc:`time-dependent`).
