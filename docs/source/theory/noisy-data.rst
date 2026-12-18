=========================
Derivatives of Noisy Data
=========================

Differentiation amplifies noise. This page explains how much, and how the
least squares derivatives of Savitzky and Golay and the regularized
derivatives of Tikhonov and of total variation reduce it. For the usage,
see :doc:`../guides/noisy-data`; the gallery example
:doc:`../gallery/noisy_data` shows them at work.


How Noise Propagates
--------------------

Let the data be :math:`f_j = f(x_j) + \varepsilon_j` with uncorrelated
noise of standard deviation :math:`\sigma`. A linear formula
:math:`\frac{1}{h^n} \sum_j c_j f_j` for the :math:`n`-th derivative turns
the noise into

.. math::

    \frac{1}{h^n} \sum_j c_j \varepsilon_j, \qquad
    \text{with the standard deviation} \quad
    \frac{\sigma}{h^n} \sqrt{\sum_j c_j^2}.

For the central difference of order 2, :math:`\sqrt{\sum_j c_j^2} =
1/\sqrt 2`, and the noise grows like :math:`\sigma / h`, while the
truncation error falls like :math:`h^2`. The total error is smallest in
between, and higher orders do not help: their weights are larger, with
:math:`\sqrt{\sum_j c_j^2}` 0.95 for order 4 and 1.08 for order 6.

The way out is to use more points than the accuracy order needs, so that
the weights can be smaller. The question is which weights.


Least Squares Polynomials
-------------------------

Savitzky and Golay (1964) fit a polynomial :math:`p` of degree :math:`d`
to the :math:`2m + 1` points around :math:`x_i` by least squares and take
:math:`p^{(n)}(x_i)` as the derivative. With the Vandermonde matrix
:math:`V_{jk} = s_j^k` of the offsets :math:`s_j = (x_{i+j} - x_i)/h`,
the coefficients of the polynomial are :math:`V^+ f` with the
pseudo-inverse :math:`V^+ = (V^T V)^{-1} V^T`, and

.. math::

    p^{(n)}(x_i) = \frac{n!}{h^n}\, (V^+ f)_n, \qquad
    c_j = n!\, (V^+)_{nj}.

These weights depend only on the offsets and are computed once, by
:func:`~findiff.coefs.least_squares_coefficients`. They are exact for
polynomials up to degree :math:`d`, which makes the formula of accuracy
order :math:`d + 1 - n`, or one more on symmetric offsets, where odd and
even powers decouple. With exactly :math:`d + 1` points, the fit
interpolates, and the weights are those of the finite difference.

Among all formulas that are exact for polynomials up to degree :math:`d`,
the least squares weights have the smallest :math:`\sum_j c_j^2`: the
fit is the best linear unbiased estimate (the theorem of Gauss and
Markov). For the first derivative from a straight line or a parabola
(:math:`d = 1` or 2) on :math:`2m + 1` points,

.. math::

    c_j = \frac{j}{\sum_k k^2}, \qquad
    \sum_j c_j^2 = \frac{3}{m (m + 1)(2m + 1)} \approx \frac{3}{2 m^3},

so the noise falls like :math:`m^{-3/2}`, faster than the
:math:`m^{-1/2}` of an average: the outer points get the larger weights,
and their differences are larger. The truncation error of these weights
for :math:`f(x) = x^3` is about :math:`f''' (m h)^2 / 10`. Together,

.. math::

    E(m) \approx \sqrt{\frac 3 2}\, \frac{\sigma}{h\, m^{3/2}}
    + \frac{|f'''|}{10} (m h)^2,

which is smallest for a window of half-width
:math:`m h \propto (\sigma \sqrt h / |f'''|)^{2/7}`. The window must
grow with the noise and shrink where the function curves strongly.

Near the boundary, :class:`~findiff.SmoothDiff` fits the first or the last
:math:`2m + 1` points and evaluates the derivative of that polynomial at
the points near the end, like ``scipy.signal.savgol_filter`` with
``mode="interp"``. These one-sided weights are larger, as for one-sided
finite differences: the noise there is larger. On non-uniform grids, the
weights are computed for each point from its own offsets.

The degree matters less than it seems: on symmetric windows, the weights
for :math:`d = 2k` and :math:`2k + 1` agree for even derivatives, and those
for :math:`2k - 1` and :math:`2k` for odd ones (Schafer, 2011).


Regularization
--------------

Instead of fitting the data locally, one can look for the derivative
:math:`u` on the whole interval whose integral fits the data, and add a
penalty that keeps :math:`u` from following the noise (Cullum, 1971).
:func:`~findiff.tikhonov_derivative` minimizes

.. math::

    \frac{\alpha}{2} \int u'(x)^2 \, dx
    + \frac{1}{2} \int \Big( c + \int_{x_0}^x u - f \Big)^2 dx

over :math:`u` and the constant of integration :math:`c`. On the grid, the
integral is the trapezoidal sum :math:`A u`, the first term
:math:`\frac{\alpha}{2h} \sum_j (u_{j+1} - u_j)^2`, and the best
:math:`c` removes the mean of :math:`A u - f`, a projection :math:`P`.
The minimum solves the linear system

.. math::

    \Big( \frac{\alpha}{h} D^T D + h\, (PA)^T PA \Big) u = h\, (PA)^T f

with the difference matrix :math:`D`. Its matrix is dense because
:math:`A` is, and it is solved by a Cholesky factorization. The penalty
makes :math:`u'` small, which acts at the ends as the natural boundary
condition :math:`u' = 0`: there the derivative is bent flat. A linear
function :math:`f` has a constant derivative, which the penalty does not
see, so it comes out exactly.

The square in the penalty makes a steep jump of :math:`u` expensive, so
Tikhonov's derivative rounds jumps off. The total variation
:math:`\int |u'| \, dx` charges a jump its height, however steep it is.
:func:`~findiff.tv_derivative` minimizes

.. math::

    \alpha \int |u'(x)| \, dx
    + \frac{1}{2} \int \Big( c + \int_{x_0}^x u - f \Big)^2 dx,

the method of Chartrand (2011), after the total variation denoising of
Rudin, Osher and Fatemi (1992). The result tends to be piecewise
constant: between the jumps, any slope costs as much as a jump of the same
height, and the fit to the data decides where the jumps go. For large
:math:`\alpha`, the jumps come out a little too small, since shrinking a
jump saves its cost.

The absolute value is not differentiable, so the minimum is not the
solution of a linear system. *findiff* finds it with the alternating
direction method of multipliers (Boyd et al., 2011), which takes the
differences :math:`z = D u` as separate unknowns with the constraint
:math:`z = D u` and alternates between three steps:

.. math::

    u &\leftarrow \big( h (PA)^T PA + \rho D^T D \big)^{-1}
        \big( h (PA)^T f + \rho D^T (z - w) \big), \\
    z &\leftarrow S_{\alpha/\rho}(D u + w), \\
    w &\leftarrow w + D u - z,

with the soft thresholding :math:`S_t(v) = \operatorname{sign}(v)
\max(|v| - t, 0)`, which sets all small differences exactly to 0. The
matrix of the first step stays the same, so its Cholesky factorization
is reused; the parameter :math:`\rho` is adapted now and then so that the
two residuals, :math:`\|Du - z\|` and the change of :math:`z`, fall
together, and the iteration stops when both are below ``tol`` relative to
the size of the derivative.


Choosing the Parameters
-----------------------

The window of :class:`~findiff.SmoothDiff` and the :math:`\alpha` of the
regularized derivatives set the balance between noise and resolution. A
common rule, the discrepancy principle, chooses the strongest smoothing
whose integrated derivative still fits the data to about the noise level:
a smaller misfit means that noise is fitted, a larger one that the signal
is lost. When the noise level is unknown, it can be estimated from the
differences of the data, whose standard deviation on a fine grid is
about :math:`\sqrt 2 \sigma`.
