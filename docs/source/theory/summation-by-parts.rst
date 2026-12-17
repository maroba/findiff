=================================
Summation by Parts and Penalties
=================================

Most stability results for finite differences hold on periodic grids or
far from the boundary. At the boundary, one-sided stencils and boundary
values set at the boundary points can make a time-dependent problem
unstable, although every stencil on its own is accurate (see
:doc:`boundaries`). Summation-by-parts operators with penalty terms are
built so that the semi-discrete problem satisfies the same energy estimate
as the differential equation, which proves its stability for any order.

The Energy Method
-----------------

Advection :math:`u_t + a u_x = 0` on :math:`[0, 1]` with :math:`a > 0`
and the inflow value :math:`u(0, t) = g(t)` has a bound for its
*energy* :math:`\|u\|^2 = \int_0^1 u^2 \, dx`. Multiply the equation by
:math:`u`, integrate over the interval and integrate by parts:

.. math::

    \frac{d}{dt} \|u\|^2 = -2a \int_0^1 u u_x \, dx = a\, u(0)^2 - a\, u(1)^2
    = a g^2 - a\, u(1)^2 .

Without inflow, :math:`g = 0`, the energy can only decrease. The only tool
in this argument is integration by parts. A discretization that has a
discrete version of it inherits the bound.

Summation-by-Parts Operators
----------------------------

Let :math:`H` be a diagonal matrix with positive entries, the *norm*, which
defines the discrete inner product :math:`(u, v)_H = u^T H v`. A first
derivative :math:`D_1` is a *summation-by-parts* (SBP) operator if

.. math::

    D_1 = H^{-1} Q, \qquad Q + Q^T = B = \mathrm{diag}(-1, 0, \ldots, 0, 1).

Then

.. math::

    (u, D_1 v)_H = -(D_1 u, v)_H + u_N v_N - u_0 v_0 ,

the discrete version of integration by parts. The simplest example is the
second order operator: central differences in the interior, the one-sided
difference :math:`(u_1 - u_0)/h` at the ends, and the trapezoidal rule
:math:`H = h\, \mathrm{diag}(1/2, 1, \ldots, 1, 1/2)` as the norm.

For higher orders, the interior stencils are the central ones of order
``acc``, and a few rows at each end are different. The conditions on these
rows, :math:`Q + Q^T = B` and accuracy, are linear in the entries of
:math:`Q` and :math:`H`. With a diagonal norm, the boundary rows can be of
order ``acc // 2`` at most. For ``acc=4`` the solution is unique; the norm
starts with

.. math::

    H = h\, \mathrm{diag}\left(\tfrac{17}{48}, \tfrac{59}{48},
    \tfrac{43}{48}, \tfrac{49}{48}, 1, 1, \ldots\right).

For ``acc=6``, six rows differ, with one free parameter, for which *findiff*
takes the usual value. The norm is a quadrature rule: ``SBP.integrate``
integrates polynomials of degree below ``acc`` exactly.

A check with *findiff*:

.. code:: python

    import numpy as np
    from findiff import SBP

    n = 21
    sbp = SBP(n, h=0.05, acc=6)
    Q = np.diag(sbp.norm) @ sbp.diff().matrix(n).toarray()
    B = np.diag([-1] + [0] * (n - 2) + [1])
    print(np.abs(Q + Q.T - B).max())  # 2.2e-16

Penalties
---------

The boundary condition is not set at the boundary point. A *simultaneous
approximation term* (SAT) adds a penalty at the boundary instead, which
pulls :math:`u_0` towards :math:`g`:

.. math::

    \frac{du}{dt} = -a D_1 u - \tau H^{-1} e_0 (u_0 - g),

with :math:`e_0 = (1, 0, \ldots, 0)^T`. Multiply by :math:`u^T H` and use
summation by parts; for :math:`g = 0`:

.. math::

    \frac{d}{dt} \|u\|_H^2 = a u_0^2 - a u_N^2 - 2 \tau u_0^2 \le 0
    \quad \text{for} \quad \tau \ge a/2 .

The estimate is the same as for the differential equation. *findiff* takes
:math:`\tau = a`, which is the upwind flux. Note that :math:`u_0 = g` holds
only up to the truncation error, like the equation itself.

Setting :math:`u_0 = g` instead removes the first row and column from the
matrix. What is left is not an SBP operator, and nothing prevents
eigenvalues with positive real parts. For one-sided stencils of fourth
order on 81 points, the largest real part is :math:`0.37/h`, and the
solution grows like :math:`e^{0.37t/h}`; see
:doc:`../gallery/sbp_advection`.

Accuracy
--------

The boundary rows are of order ``acc // 2``, the interior of order
``acc``. Because the boundary rows are a fixed number of points, their
error costs less than one might think: for hyperbolic problems, the
solution converges with order ``acc // 2 + 1``, that is 2, 3 and 4 for
``acc`` 2, 4 and 6. Measured for advection of :math:`\sin 2\pi(x - t)`, the
orders are 2.0, 2.9 and 4.0. For diffusion, the order is often higher, up
to ``acc``.

The Second Derivative
---------------------

An SBP operator for the second derivative has the form

.. math::

    D_2 = H^{-1}\left(-M + B S\right),

where :math:`M` is symmetric and positive semidefinite, and the first and
last rows of :math:`S`, :math:`d_0` and :math:`d_N`, approximate the first
derivative at the ends. Then

.. math::

    (u, D_2 u)_H = -u^T M u - u_0\, d_0 u + u_N\, d_N u,

like :math:`\int u u_{xx} = -\int u_x^2 + [u u_x]_0^1`. The stencils of
:math:`D_2` are narrow: unlike those of :math:`D_1 D_1`, which is an SBP
operator too, they do not skip every second point, and they damp the
shortest waves. *findiff* uses the operators of Mattsson and
Nordström for ``acc`` 2 and 4. For ``acc=6``, the conditions leave one
free parameter. *findiff* takes the largest value for which the spectral
radius of :math:`D_2` is that of the interior stencil, :math:`6.04/h^2`;
larger values would make explicit time steps smaller.

For :math:`u_t = \varepsilon u_{xx}` with the *Neumann* condition
:math:`u_x(0) = g`, the penalty :math:`\varepsilon H^{-1} e_0 (d_0 u -
g)` replaces the boundary term :math:`-u_0 d_0 u` by :math:`-u_0 g`, exactly
as the boundary condition does in the integral.

For the *Dirichlet* condition :math:`u(0) = g`, the penalty is

.. math::

    \varepsilon H^{-1}\left(-\sigma e_0 - d_0^T\right)(u_0 - g).

The term :math:`-d_0^T` makes the operator with the penalties symmetric in
the inner product of :math:`H`, like the differential operator with
Dirichlet conditions. Then the eigenvalues are real, and waves keep their
energy. The energy estimate needs part of :math:`u^T M u` to control the
boundary term :math:`2 u_0\, d_0 u`. With the largest :math:`\alpha` such
that :math:`M - \alpha h (d_0^T d_0 + d_N^T d_N)` is still positive
semidefinite, the energy decreases if :math:`\sigma \ge 1/(\alpha h)`. The
constant :math:`\alpha` is 0.4, 0.25 and 0.12 for ``acc`` 2, 4 and 6;
*findiff* rounds it down a little and takes :math:`\sigma = 1/(\alpha
h)`.

The guide :doc:`../guides/summation-by-parts` shows how to use the
operators and penalties, and the papers in :doc:`references` give the
proofs.
