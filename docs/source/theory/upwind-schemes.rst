=======================
Upwind Schemes and WENO
=======================

The advection equation :math:`u_t + c\,u_x = 0` carries a function along
with the speed :math:`c`. Its discretization looks simple, but it is where
the choice of stencils matters most: centered stencils make waves of the
wrong speed and wiggles at fronts, and explicit time steps with them are
unstable or need care. This page explains how upwind stencils damp the
problem away and how WENO avoids the wiggles that remain. The
:doc:`guide <../guides/upwind-and-weno>` shows how to use them.

.. code:: python

    import numpy as np
    from findiff import Diff, coefficients

Upwind Stencils
---------------

Information travels with the flow, from upstream to downstream. An upwind
stencil for :math:`c > 0` takes one point more from the left than from the
right. With :math:`p + 1` points it has the order :math:`p`, and *findiff*
places the points :math:`i - \lfloor p/2 \rfloor - 1, \dots, i + \lceil p/2
\rceil - 1`:

.. code:: python

    for p, offsets in ((1, [-1, 0]), (2, [-2, -1, 0]), (3, [-2, -1, 0, 1])):
        print(p, coefficients(1, offsets=offsets)["coefficients"])
    # 1: -1, 1;  2: 1/2, -2, 3/2;  3: 1/6, -1, 1/2, 1/3

These are the stencils of ``Diff(..., acc=p, upwind=c)``. For odd orders,
the stencil is centered except for one point; for even orders, it ends at
the point itself.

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

Godunov's Theorem and WENO
--------------------------

A jump consists of waves of all lengths, and no linear scheme moves them all
correctly. Godunov (1959) showed more: a linear scheme that never creates
new maxima or minima, so that it does not oscillate, is at most of first
order. Higher order needs a scheme that adapts to the solution, a nonlinear
one.

The WENO scheme of Jiang and Shu (1996) is such a scheme. For :math:`c > 0`,
it reconstructs the value of :math:`u` at the point :math:`x_{i+1/2}` halfway
to the right neighbor from three candidate stencils of three points each,

.. math::

   q_0 = \tfrac16(2u_{i-2} - 7u_{i-1} + 11u_i), \quad
   q_1 = \tfrac16(-u_{i-1} + 5u_i + 2u_{i+1}), \quad
   q_2 = \tfrac16(2u_i + 5u_{i+1} - u_{i+2}).

The combination :math:`\tfrac1{10} q_0 + \tfrac6{10} q_1 + \tfrac3{10} q_2`
is the reconstruction of fifth order from all five points. WENO replaces the
weights :math:`d_k = (\tfrac1{10}, \tfrac6{10}, \tfrac3{10})` by

.. math::

   w_k = \frac{\alpha_k}{\sum_j \alpha_j}, \qquad
   \alpha_k = \frac{d_k}{(\varepsilon + \beta_k)^2},

where :math:`\beta_k` measures how rough :math:`u` is on stencil :math:`k`
(a sum of squared differences). Where :math:`u` is smooth, all
:math:`\beta_k` are about equal and :math:`w_k \approx d_k`: the scheme is of
fifth order. A stencil that crosses a jump has a large :math:`\beta_k` and a
weight close to zero: the scheme uses only the smooth side. The derivative
is the difference of the reconstructions on both sides of a grid point,
:math:`(\hat u_{i+1/2} - \hat u_{i-1/2})/h`. This *conservation form* matters
for shocks: summed over the grid, the differences cancel, so the scheme
conserves the integral of :math:`u`, and shocks move at the right speed.

In *findiff*, :math:`\varepsilon` is :math:`10^{-6}` times the square of the
largest absolute value of :math:`u`, so that the scheme does not depend on
the units of :math:`u`. For :math:`c < 0`, the stencils are mirrored.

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
since :math:`\alpha` is at least as large as every speed. WENO
differentiates :math:`F^+` with the stencils for :math:`c > 0` and
:math:`F^-` with those for :math:`c < 0`. The term :math:`\alpha u` adds some
damping, which is what keeps the shock sharp but steady
(see :doc:`../gallery/burgers`).
