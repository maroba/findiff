==========================================
Compact Filters and the Mehrstellen Scheme
==========================================

Both methods on this page take a compact stencil, one that reaches only a
few neighbors, and add a second operator to the other side of the
equation: a tridiagonal one on the left for the filters, a weighting of the
right-hand side for the Mehrstellen scheme. The first gets sharper
filtering for the same stencil, the second higher order for the same
stencil.

Why Filter
----------

Central differences and compact schemes have real symbols: a wave
:math:`e^{ikx}` is differentiated to :math:`i \tilde k e^{ikx}` with a
real *modified wavenumber* :math:`\tilde k` (see
:doc:`fourier-analysis`). Nothing is damped. For linear problems, that is
what one wants. But the short waves, with :math:`kh` close to
:math:`\pi`, have a modified wavenumber far from the exact one: they
travel at the wrong speed, and the shortest wave, which changes sign from
point to point, does not move at all. In nonlinear problems, products such
as :math:`u u_x` turn two waves into waves of the sum and the difference of
their wavenumbers. Those that are too short for the grid appear as waves of
other wavenumbers (aliasing), and energy piles up at the shortest waves
until the solution blows up. Upwind and WENO schemes damp these waves
through their stencils; the alternative for central schemes is to remove
them with a filter now and then.

The Filters of Lele and of Gaitonde and Visbal
----------------------------------------------

A compact filter computes the filtered values :math:`\hat f_i` from

.. math::

    \alpha \hat f_{i-1} + \hat f_i + \alpha \hat f_{i+1}
    = \sum_{n=0}^{N} \frac{a_n}{2} (f_{i+n} + f_{i-n}).

Applied to a wave :math:`f_j = e^{i\omega j}` with :math:`\omega = kh`, both
sides are multiples of the wave, and the filter multiplies it by the
*transfer function*

.. math::

    T(\omega) = \frac{\sum_{n=0}^N a_n \cos(n\omega)}{1 + 2\alpha\cos\omega}.

The :math:`N+1` coefficients follow from :math:`N+1` conditions:

* :math:`T(\pi) = 0`: the shortest wave is removed,
  :math:`\sum_n (-1)^n a_n = 0`.
* :math:`T(\omega) = 1 + O(\omega^{2N})`: the numerator agrees with
  :math:`1 + 2\alpha\cos\omega` up to :math:`\omega^{2N-2}`. Comparing the
  Taylor coefficients of :math:`\omega^{2m}` gives
  :math:`\sum_n n^{2m} a_n = \delta_{m0} + 2\alpha` for
  :math:`m = 0, \dots, N-1`.

The filter is then of order :math:`2N`: polynomials of degree below
:math:`2N` pass unchanged, and a smooth function changes by
:math:`O(h^{2N})`. For :math:`N=1`, :math:`a_0 = a_1 = 1/2 + \alpha`; for
:math:`N=5`, the coefficients are those of Gaitonde and Visbal (2000), for
example :math:`a_0 = (193 + 126\alpha)/256`. *findiff* solves the small
linear system for any order.

The free parameter :math:`\alpha` sets the cutoff. With :math:`\alpha = 0`,
the filter is explicit; for :math:`\alpha \to 1/2`, the denominator
vanishes at :math:`\omega = \pi` and the filter keeps almost every wave
except the very shortest. :math:`|\alpha| < 1/2` makes the tridiagonal
matrix diagonally dominant and :math:`0 \le T \le 1`, so the filter never
amplifies a wave. Typical values are 0.4 to 0.49, with the order 8 or 10.

The gallery example :doc:`../gallery/filtering` shows the transfer
functions.

Explicit Filters
----------------

With :math:`\alpha = 0` and the largest possible order on
:math:`2N + 1` points, the conditions above give the filter of Shapiro
(1970),

.. math::

   \hat f_i = f_i - \left(-\frac{\delta^2}{4}\right)^N f_i,
   \qquad T(\omega) = 1 - \sin^{2N}(\omega / 2),

where :math:`\delta^2 f_i = f_{i+1} - 2 f_i + f_{i-1}`: the second difference
has the symbol :math:`-4 \sin^2(\omega/2)`. All of its freedom goes into
the order, none into the cutoff, so it starts to damp early. Bogey and
Bailly (2004) use the freedom differently: their 11-point filter
:math:`\hat f_i = f_i - \sigma \sum_{j=-5}^{5} d_j f_{i+j}` is only of
second order, but its coefficients minimize the damping of the waves
between :math:`\omega = \pi/16` and :math:`\pi/2`, so it keeps waves with
more than about four points per wavelength to a few parts in a thousand
and removes the shorter ones. The strength :math:`0 < \sigma \le 1`
scales the part that is removed, :math:`T = 1 - \sigma D(\omega)`; for
time stepping, :math:`\sigma` between 0.1 and 1 is common.

Artificial Dissipation
----------------------

A filter acts between the time steps; artificial dissipation acts within
the equation. Kreiss and Oliger (1973) add to the right-hand side

.. math::

   Q u = \sigma\, (-1)^{p+1} \frac{h^{2p-1}}{4^p} (D_+ D_-)^p u,
   \qquad \hat Q(\theta) = -\frac{\sigma}{h} \sin^{2p}(\theta / 2),

where :math:`D_+ D_-` is the standard second difference quotient. The
symbol is never positive, so every wave decays; the shortest at the rate
:math:`\sigma / h`, the long waves only like :math:`\theta^{2p}`. The term is
of the size :math:`h^{2p-1} u^{(2p)}` for smooth solutions, so it does not
lower the order of a scheme of accuracy order up to :math:`2p - 1`: with
central differences of order ``acc``, ``order=acc + 2`` is the usual
choice.

At a boundary, :math:`(D_+ D_-)^p` does not fit. Mattsson, Svärd and
Nordström (2004) write the dissipation as

.. math::

   Q = -\frac{\sigma}{4^p h} \Delta_p^T \Delta_p,

where :math:`\Delta_p` is the matrix of the undivided differences of order
:math:`p`, with :math:`N - p` rows for :math:`N` points. In the interior this is
the same operator, near the boundary the rows change by themselves, and the
matrix is symmetric and negative semidefinite: :math:`u^T Q u = -\sigma
\|\Delta_p u\|^2 / (4^p h) \le 0`. So :math:`\frac{d}{dt} \|u\|^2` can only
decrease by the dissipation, which keeps a scheme stable whose other part
does not let :math:`\|u\|` grow. :class:`~findiff.Dissipation` is built this
way.

Filtering Many Times
--------------------

When the filter is applied after each of :math:`m` time steps, a wave is
multiplied by :math:`T(\omega)^m`. For the well-resolved waves,
:math:`T = 1 - O(\omega^{2N})`, and the damping grows like
:math:`m\, \omega^{2N}`; the short waves are removed after a few steps.
This is why filters for time stepping are of high order and have
:math:`\alpha` close to 1/2: they must leave the resolved part of the
solution alone over thousands of steps.

Boundaries
----------

At a non-periodic boundary, the centered formula does not fit. *findiff*
uses, at the point with :math:`d < N` neighbors on its short side, the
centered filter of order :math:`2d` with the same :math:`\alpha`, and leaves
the boundary point itself unfiltered (:math:`d = 0`). These lower-order
formulas keep :math:`0 \le T \le 1`, so the filter stays stable; one-sided
formulas of high order, the other choice of Gaitonde and Visbal, can amplify
some waves.

The implicit left-hand side spreads what happens at the boundary into the
interior: the homogeneous solutions of
:math:`\alpha g_{i-1} + g_i + \alpha g_{i+1} = 0` decay like
:math:`r^{i}` with

.. math::

    r = \frac{-1 + \sqrt{1 - 4\alpha^2}}{2\alpha},

which is about :math:`-0.63` for :math:`\alpha = 0.45`. Noise at the
unfiltered boundary point thus leaks into the first few points, with
alternating sign and a factor 0.63 per point.

The Mehrstellen Scheme
----------------------

The second difference :math:`\delta^2 u_i = (u_{i+1} - 2u_i + u_{i-1})/h^2`
has the Taylor expansion

.. math::

    \delta^2 u = u'' + \frac{h^2}{12} u'''' + O(h^4).

In 1D, for :math:`u'' = f`, the error term is :math:`\frac{h^2}{12} f''`,
which the second difference of :math:`f` approximates well enough:
:math:`\delta^2 u = (1 + \frac{h^2}{12}\delta^2) f + O(h^4)`. This is
Numerov's method,

.. math::

    \frac{u_{i+1} - 2u_i + u_{i-1}}{h^2}
    = \frac{f_{i+1} + 10 f_i + f_{i-1}}{12}.

In several dimensions, let :math:`\delta_k^2` be the second difference
along axis :math:`k` with spacing :math:`h_k`. Applying
:math:`R = 1 + \sum_k \frac{h_k^2}{12}\delta_k^2` to :math:`f = \nabla^2 u`
gives

.. math::

    R f = \nabla^2 u + \sum_k \frac{h_k^2}{12} \partial_k^4 u
    + \sum_{j<k} \frac{h_j^2 + h_k^2}{12} \partial_j^2 \partial_k^2 u
    + O(h^4).

The first two terms are what :math:`\sum_k \delta_k^2 u` approximates to
fourth order; the mixed term is approximated to second order (enough, since
it carries a factor :math:`h^2`) by :math:`\delta_j^2 \delta_k^2 u`. So

.. math::

    L u = \sum_k \delta_k^2 u
    + \sum_{j<k} \frac{h_j^2 + h_k^2}{12} \delta_j^2 \delta_k^2 u
    = R f + O(h^4).

:math:`\delta_j^2\delta_k^2` reaches the diagonal neighbors, so *L* is the
9-point stencil in 2D and has 19 points in 3D (the corners of the cube are
not needed). This is the *Mehrstellenverfahren* of Collatz: "method of
several points", meaning that the right-hand side, too, is used at several
points.

Compared with a Laplacian of fourth order from wide stencils
(``acc=4``), the Mehrstellen scheme has the same number of entries per row
in 2D, a smaller error constant, and needs no one-sided formulas, since its
stencil fits next to any Dirichlet boundary. Its matrix is symmetric and
negative definite, like that of the 5-point Laplacian. For the Laplace
equation (:math:`f = 0`) in 2D with equal spacings, the error is even of
sixth order.

The limits: the trick needs to know the Laplacian of the solution, which is
:math:`f`. It works for the Poisson equation and for terms :math:`c\, u`
with a constant *c* (then *R* is applied to :math:`c\,u` as well), but not
for variable coefficients or first derivatives. And a boundary condition
with a derivative needs a one-sided formula, which brings back the second
order near that boundary.
