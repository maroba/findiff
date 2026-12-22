=========================
Derivatives of Noisy Data
=========================

A finite difference divides differences of the data by the grid spacing,
so noise in the data reaches the derivative amplified by :math:`1/h`, and
a higher accuracy order makes it worse, not better. The tools on this page
trade some resolution for less noise. They all start from the same data:

.. code:: python

    import numpy as np
    from findiff import Diff, SmoothDiff, tikhonov_derivative, tv_derivative

    x = np.linspace(0, 2 * np.pi, 401)
    h = x[1] - x[0]
    rng = np.random.RandomState(0)
    f = np.sin(x) + 0.01 * rng.standard_normal(x.size)   # noise of 0.01

    def rms(error):
        return np.sqrt(np.mean(error**2))

    rms(Diff(0, h)(f) - np.cos(x))           # 0.44
    rms(Diff(0, h, acc=4)(f) - np.cos(x))    # 0.59

.. versionadded:: 0.17.0


Least Squares Polynomials
-------------------------

:class:`~findiff.SmoothDiff` fits a polynomial of degree ``degree`` to the
``window`` points around each point by least squares and differentiates it
at the point: the filter of Savitzky and Golay. It is an operator like
:class:`~findiff.Diff`, with fixed weights, so it is linear and fast:

.. code:: python

    d_dx = SmoothDiff(0, h, window=31, degree=3)
    rms(d_dx(f) - np.cos(x))     # 0.030, 15 times less than Diff
    d_dx.accuracy                # 4: exact for cubic polynomials
    d_dx.noise_gain              # 3.2: the noise is multiplied by 3.2

``noise_gain`` is the factor by which the standard deviation of
uncorrelated noise grows, :math:`\sqrt{\sum_j c_j^2} / h^n` for the weights
:math:`c_j`; it is 45 for ``Diff(0, h)`` here. A wider window removes more
noise but also more of the signal: features narrower than the window are
smoothed away. A higher degree keeps them better but removes less noise.
Choose the window by looking at the result, or so that the smoothed
derivative changes little when the window grows.

Near the boundary, the fits use the first or last ``window`` points, as
``scipy.signal.savgol_filter(..., mode="interp")`` does, with which
:class:`~findiff.SmoothDiff` agrees to rounding errors on uniform grids.
It also works on non-uniform grids, with the coordinates instead of the
spacing, on periodic data (``periodic=True``, uniform grids), for higher
derivatives (``deriv=2``) and along any axis of an array of any dimension:

.. code:: python

    xs = np.sort(np.concatenate([[0, 2 * np.pi], rng.uniform(0, 2 * np.pi, 300)]))
    fs = np.sin(xs) + 0.01 * rng.standard_normal(xs.size)
    rms(SmoothDiff(0, xs, window=31, degree=3)(fs) - np.cos(xs))   # 0.024

    d2_dx2 = SmoothDiff(0, h, window=41, degree=4, deriv=2)
    rms(d2_dx2(f) + np.sin(x))   # 0.29

Like other operators, it has a sparse ``matrix(shape)`` and combines with
other operators, e.g. ``SmoothDiff(0, h) + Diff(1, dy)``.

The weights themselves come from
:func:`~findiff.coefs.least_squares_coefficients`, for any offsets:

.. code:: python

    from findiff.coefs import least_squares_coefficients

    least_squares_coefficients(1, [-3, -2, -1, 0, 1, 2, 3], degree=2)
    # {'coefficients': array([-0.107, -0.071, -0.036, 0., 0.036, 0.071, 0.107]),
    #  'offsets': array([-3., -2., -1., 0., 1., 2., 3.]), 'accuracy': 2}


Regularization
--------------

:func:`~findiff.tikhonov_derivative` finds the derivative :math:`u` whose
integral fits the data best, with a penalty on the slope of :math:`u` of
strength ``alpha``:

.. code:: python

    u = tikhonov_derivative(f, h, alpha=1e-3)
    rms(u - np.cos(x))           # 0.013

Larger ``alpha`` gives smoother derivatives. A good value makes the misfit
of the integral about as large as the noise; scan a few powers of ten. At
the ends, the penalty bends the derivative flat, so the first and last few
points are less accurate.

:func:`~findiff.tv_derivative` penalizes the total variation of :math:`u`
instead, the sum of the sizes of its jumps (Chartrand, 2011). A jump costs
its height, however steep it is, so jumps of the derivative, i.e. kinks in
the data, stay sharp, and between them the derivative tends to be constant:

.. code:: python

    rng = np.random.RandomState(9)
    g = np.abs(x - np.pi) + 0.01 * rng.standard_normal(x.size)
    jump = np.sign(x - np.pi)
    rms(tv_derivative(g, h, alpha=1e-3) - jump)               # 0.045
    rms(SmoothDiff(0, h, window=31, degree=3)(g) - jump)      # 0.10

Both take 1D data on a uniform grid and solve linear systems with dense
matrices of the size of the data, so they are meant for series of up to a
few thousand points. :func:`~findiff.tv_derivative` iterates; ``tol`` and
``iterations`` control when it stops, and it warns if the iterations end
before the tolerance is met.

The gallery example :doc:`../gallery/noisy_data` compares all of them,
and :doc:`../theory/noisy-data` explains how they work and how to choose
their parameters.
