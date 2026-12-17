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
