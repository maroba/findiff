================
Error Estimation
================

The error of a finite difference is usually unknown, because the exact
derivative is. ``estimate_error`` estimates it from the data alone, by
comparing two accuracy orders on the same grid. For the usage, see
:doc:`../guides/error-estimation`.


Comparing Two Orders
--------------------

By :doc:`finite-differences`, a derivative of accuracy order :math:`p` has
the error

.. math::

    D_p f - f^{(n)} = C_p\, h^p\, f^{(n+p)} + \mathcal{O}(h^{p+1}),

and one of order :math:`p + 2` has an error of order :math:`h^{p+2}`, which
is smaller by a factor of :math:`h^2` times a ratio of derivatives. Their
difference is therefore the error of the lower order, up to a small relative
correction:

.. math::

    D_p f - D_{p+2} f = \big(D_p f - f^{(n)}\big) - \big(D_{p+2} f - f^{(n)}\big)
    \approx C_p\, h^p\, f^{(n+p)}.

``estimate_error`` returns the result of order :math:`p`, the pointwise
difference as the error estimate, and the result of order :math:`p + 2`,
which is the better value to use.

This is the same idea as the *embedded* methods for ordinary differential
equations, which estimate the error of a Runge-Kutta step from a second method
of higher order. It differs from *Richardson extrapolation*, which compares
results on two grids with different spacing: here the grid stays the same,
and only the stencil gets wider.


When the Estimate Can Be Trusted
--------------------------------

The estimate relies on the error of order :math:`p + 2` being much smaller
than that of order :math:`p`. This holds when the function is well resolved:
many grid points per wavelength or per length scale of the function
(:doc:`fourier-analysis`). Then the estimate agrees with the true error to a
few percent.

Where the function is under-resolved, both orders are inaccurate, and the
difference between them says little about either. The estimate may then be
too small. A practical test is to check whether the estimated error falls like
:math:`h^p` when the grid is refined, or whether it is small compared with the
derivative itself.

Noise and rounding errors are not estimated: they enter both orders, with
different weights, and their difference reflects them only partly. See
:doc:`../gallery/noisy_data`. :doc:`../gallery/error_estimate` compares the
estimate with the true error for a function with a steep flank.


Richardson Extrapolation
------------------------

.. versionadded:: 0.17.0

If a result computed with the spacing :math:`h` has the error expansion

.. math::

    A_h = A + c_p\, h^p + c_{p+1}\, h^{p+1} + c_{p+2}\, h^{p+2} + \cdots

with coefficients that do not depend on :math:`h`, the result with the
spacing :math:`h / r` has the same coefficients, with powers of :math:`h/r`.
The combination

.. math::

    \frac{r^p A_{h/r} - A_h}{r^p - 1} = A + \mathcal{O}(h^{p+1})

removes the term of order :math:`p` (Richardson, 1911). For centered
differences, :math:`c_{p+1} = 0`: the stencil is symmetric, and the
expansion of :math:`f(x \pm k h)` contains odd powers of :math:`h` with
opposite signs, which cancel. The order then rises to :math:`p + 2`, and the
step can be repeated with :math:`p + 2` for order :math:`p + 4` (Romberg's
method for integrals is this repetition for the trapezoidal rule). The
one-sided stencils at the boundary have all powers, and there the order
rises by one only.

The same holds for the solution of a boundary value problem if the
discretization is stable: its error has the expansion of the truncation
error, applied through the inverse of the operator. Both results must be
compared at common points, those of the coarse grid; ``richardson`` takes
every :math:`r`-th value of the fine result. The difference between the fine
result and the extrapolated one estimates the error of the fine result.

Unlike ``estimate_error``, which only widens the stencil, the expansion is
an assumption about the computation as a whole: if the solution is not
smooth, if the grid is too coarse for the asymptotic regime, or if the
coarse and the fine computation differ in more than the spacing (another
time step, another tolerance of an iterative solver), the extrapolated
result can be worse than the fine one.


Defect Correction
-----------------

Richardson extrapolation needs a second grid; **defect correction** gets the
higher order on one grid, with a second operator instead (Stetter, 1978;
Böhmer, Hemker and Stetter, 1984). Let :math:`A_p` and :math:`A_q` be the
matrices of the problem with derivatives of order :math:`p` and :math:`q >
p`, with the same boundary rows, and :math:`u_p` and :math:`u_q` the
solutions of :math:`A_p u_p = f` and :math:`A_q u_q = f`. The correction

.. math::

    u_1 = u_p + A_p^{-1}\,(f - A_q u_p)

has, with :math:`f = A_q u_q`,

.. math::

    u_1 - u_q = A_p^{-1}(A_p - A_q)\,(u_p - u_q).

The difference :math:`u_p - u_q` is of order :math:`p` and, for a stable
scheme and a smooth solution, a smooth grid function itself; :math:`A_p - A_q`
is the difference of two approximations of the same derivatives, which is of
order :math:`p` on smooth functions. So :math:`u_1` differs from
:math:`u_q`, whose error is of order :math:`q`, by a term of order
:math:`2p`, and one correction reaches the order :math:`\min(q, 2p)`
(``PDE.solve(correct=q)``). This holds on grids that are periodic along all
axes. Next to a boundary, the one-sided stencils take over from the centered
ones, and the error of the first solution is not smooth there: on grids with
boundaries, one correction reaches the order :math:`\min(q, p + 2)`, order 4
from order 2 and order 6 from order 4.

Further corrections would be the iteration :math:`u_{k+1} = u_k +
A_p^{-1}(f - A_q u_k)` for :math:`A_q u = f`, which converges if the
eigenvalues of :math:`I - A_p^{-1} A_q` are less than 1 in modulus. For the
interior stencils of the second derivative they are (the ratio of the
symbols, :doc:`fourier-analysis`), but not always for the one-sided boundary
stencils of high orders: from order 2 to 6, the iteration diverges, while a
single correction is still of order 4. *findiff* therefore makes one
correction. The residual needs only the product with :math:`A_q`, so the
matrix of high order is never factorized; :math:`A_p` is, once, and for
fast solvers that only take order 2 (FFT, :doc:`boundary-value-problems`),
the correction is the way to a higher order.
