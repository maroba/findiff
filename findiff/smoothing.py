r"""Derivatives of noisy data.

A finite difference divides differences of the data by the grid spacing, so
noise in the data reaches the derivative amplified by :math:`1/h`. The
tools of this module trade some resolution for less noise:

- :class:`SmoothDiff`: the derivative of the least squares polynomial over
  a window of points (Savitzky and Golay, 1964), an operator like
  :class:`~findiff.Diff` with fixed weights;
- :func:`tikhonov_derivative`: the derivative that fits the data best when
  integrated, with a penalty on its slope, which keeps it smooth;
- :func:`tv_derivative`: the same with a penalty on its total variation
  (Chartrand, 2011), which keeps jumps of the derivative sharp.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any

import numpy as np
from scipy import linalg, sparse

from findiff.coefs import _least_squares_weights, least_squares_coefficients
from findiff.grids import EquidistantAxis, make_axis
from findiff.operators import Expression, _keep_precision
from findiff.rowwise import kron_along_axis


def _check_integer(value, name, lowest):
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or value < lowest
    ):
        raise ValueError(
            "`%s` must be an integer of at least %d, got %r." % (name, lowest, value)
        )
    return int(value)


class SmoothDiff(Expression):
    r"""The derivative of noisy data from local least squares polynomials
    (Savitzky and Golay, 1964).

    At each point, a polynomial of degree `degree` is fitted to the values
    in a window of `window` points around it, and its derivative of order
    `deriv` at the point is the result. Near the boundary, the window is
    the first or last `window` points. The weights are those of
    :func:`~findiff.coefs.least_squares_coefficients`: the operator is
    linear, exact for polynomials up to `degree`, and on a uniform grid the
    same as :func:`scipy.signal.savgol_filter` with ``mode="interp"``.

    With more points than a finite difference of the same accuracy needs,
    the weights are smaller, and so is the noise in the result: for
    uncorrelated noise of standard deviation :math:`\sigma`, the derivative
    has the standard deviation :math:`\sigma \sqrt{\sum_j c_j^2} / h^n`.
    The price is resolution: features narrower than the window are smoothed
    away.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    axis : int
        The axis along which to differentiate.
    grid : float or array
        The grid spacing of a uniform grid, or the coordinates of a
        non-uniform one.
    window : int
        The number of points of each fit, odd and larger than `degree`, at
        least 3.
    degree : int
        The degree of the polynomials, at least `deriv`. Degree 0 (with
        ``deriv=0``) is the moving average.
    deriv : int
        The order of the derivative; 0 smooths the data.
    periodic : bool
        Whether the data are periodic along `axis` (uniform grids only).

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import SmoothDiff
    >>> x = np.linspace(0, 1, 101)
    >>> d_dx = SmoothDiff(0, x[1] - x[0], window=11, degree=3)
    >>> bool(np.allclose(d_dx(x**3), 3 * x**2))
    True

    Noise in the data reaches the derivative amplified by 24.6, instead of
    70.7 for the central difference ``Diff(0, h)`` (both of them times the
    standard deviation of the noise):

    >>> round(d_dx.noise_gain, 1)
    24.6
    """

    def __init__(
        self,
        axis: int = 0,
        grid: Any = 1.0,
        window: int = 11,
        degree: int = 3,
        deriv: int = 1,
        periodic: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        deriv = _check_integer(deriv, "deriv", 0)
        degree = _check_integer(degree, "degree", deriv)
        # a window of one point (for degree 0) would be the identity
        window = _check_integer(window, "window", max(degree + 1, 3))
        if window % 2 == 0:
            raise ValueError(
                "`window` must be odd, so that the points lie symmetrically "
                "around the center, got %r." % (window,)
            )
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r." % (periodic,))
        grid_axis = make_axis(int(axis), grid)
        if grid_axis is None:
            raise TypeError("`grid` must be the grid spacing or the coordinates.")
        self.dim = int(axis)
        self.window = window
        self.degree = degree
        self.deriv = deriv
        self._use_axis(grid_axis, bool(periodic))
        half = window // 2
        interior = least_squares_coefficients(deriv, range(-half, half + 1), degree)
        self._interior = interior["coefficients"]
        self.accuracy = int(interior["accuracy"])

    def _use_axis(self, grid_axis, periodic):
        if periodic and not isinstance(grid_axis, EquidistantAxis):
            raise ValueError(
                "SmoothDiff supports periodic data on uniform grids only; "
                "pass the grid spacing."
            )
        self.periodic = periodic
        self._grid_axis = grid_axis
        # the matrices by the number of points along the axis
        self._cache: dict[int, Any] = {}

    def set_grid(self, grid: Any) -> None:
        """Sets the grid, as :meth:`Diff.set_grid <findiff.Diff.set_grid>`
        does: the operator takes the spacing or the coordinates of its axis
        from `grid`, and keeps its own if `grid` does not have this axis."""
        super().set_grid(grid)
        grid_axis = None if self.grid is None else self.grid.get_axis(self.dim)
        if grid_axis is not None:
            self._use_axis(grid_axis, self.periodic or bool(grid_axis.periodic))

    def __str__(self):
        return "SmoothDiff(axis=%d, window=%d, degree=%d, deriv=%d)" % (
            self.dim,
            self.window,
            self.degree,
            self.deriv,
        )

    def set_accuracy(self, acc: int) -> None:
        # the window and the degree fix the accuracy
        pass

    @property
    def noise_gain(self) -> float:
        r"""The factor :math:`\sqrt{\sum_j c_j^2} / h^n` by which the
        standard deviation of uncorrelated noise in the data turns into
        that of the derivative in the interior (uniform grids only)."""
        if not isinstance(self._grid_axis, EquidistantAxis):
            raise ValueError("`noise_gain` is defined for uniform grids only.")
        h = float(self._grid_axis.spacing)
        return float(np.sqrt(np.sum(self._interior**2)) / h**self.deriv)

    def _axis_of(self, ndim):
        axis = self.dim if self.dim >= 0 else self.dim + ndim
        if not 0 <= axis < ndim:
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d "
                "dimension%s." % (self.dim, ndim, "" if ndim == 1 else "s")
            )
        return axis

    def _line_matrix(self, n):
        """The matrix for `n` points along the axis."""
        if n in self._cache:
            return self._cache[n]
        if n < self.window:
            raise ValueError(
                "SmoothDiff with a window of %d points needs at least %d points "
                "along its axis, but the array has only %d."
                % (self.window, self.window, n)
            )
        window, half = self.window, self.window // 2
        rows = np.repeat(np.arange(n), window)
        if self.periodic:
            h = float(self._grid_axis.spacing)
            cols = (rows + np.tile(np.arange(-half, half + 1), n)) % n
            values = np.tile(self._interior, n) / h**self.deriv
        else:
            starts = np.clip(np.arange(n) - half, 0, n - window)
            cols = (starts[:, None] + np.arange(window)).reshape(-1)
            if isinstance(self._grid_axis, EquidistantAxis):
                h = float(self._grid_axis.spacing)
                weights = np.tile(self._interior, (n, 1))
                edge = np.arange(half)
                # the windows at the boundary: offsets -i, ..., window-1-i
                offsets = edge[:, None] * -1.0 + np.arange(window)
                left = _least_squares_weights(self.deriv, offsets, self.degree)
                weights[:half] = left
                sign = -1.0 if self.deriv % 2 else 1.0
                weights[n - half :] = sign * left[::-1, ::-1]
                values = weights.reshape(-1) / h**self.deriv
            else:
                coords = np.asarray(self._grid_axis.coords, dtype=float)
                if len(coords) != n:
                    raise ValueError(
                        "The array has %d points along axis %d, but the grid "
                        "has %d coordinates." % (n, self.dim, len(coords))
                    )
                offsets = coords[cols.reshape(n, window)] - coords[:, None]
                values = _least_squares_weights(
                    self.deriv, offsets, self.degree
                ).reshape(-1)
        mat = sparse.csr_matrix((values, (rows, cols)), shape=(n, n))
        self._cache[n] = mat
        return mat

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        if f.dtype.kind not in "fc":
            f = f.astype(float)
        axis = self._axis_of(f.ndim)
        mat = self._line_matrix(f.shape[axis])
        lines = np.moveaxis(f, axis, 0)
        result = mat @ lines.reshape(lines.shape[0], -1)
        return _keep_precision(np.moveaxis(result.reshape(lines.shape), 0, axis), f)

    def matrix(self, shape: Any) -> Any:
        """The matrix of the operator for arrays of the given shape."""
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        axis = self._axis_of(len(shape))
        return kron_along_axis(self._line_matrix(shape[axis]), shape, axis)


def _check_data(f, h, alpha):
    f = np.asarray(f)
    if f.ndim != 1 or f.size < 3:
        raise ValueError(
            "`f` must be a 1D array of at least 3 values, got shape %r." % (f.shape,)
        )
    if f.dtype.kind not in "biuf" or f.dtype.kind == "b":
        raise TypeError("`f` must hold real numbers.")
    f = f.astype(float)
    if not np.all(np.isfinite(f)):
        raise ValueError("`f` must hold finite numbers.")
    for name, value in (("h", h), ("alpha", alpha)):
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not np.isfinite(value)
            or not value > 0
        ):
            raise ValueError("`%s` must be a positive number, got %r." % (name, value))
    return f, float(h), float(alpha)


def _integration(n, h):
    """The fit of the integral of u to the data, up to a constant: the
    matrix B = P A, with the trapezoidal integral A from the first point and
    the projection P that removes the mean, so that ||B u - P f|| is the
    misfit for the best constant of integration."""
    A = h * np.tril(np.ones((n, n)), -1)
    A[1:, 0] = h / 2
    A[np.arange(1, n), np.arange(1, n)] = h / 2
    return A - A.mean(axis=0)


def _differences(n):
    return sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))


def tikhonov_derivative(f: Any, h: float, alpha: float) -> np.ndarray:
    r"""The derivative of noisy data by Tikhonov regularization.

    The derivative :math:`u` minimizes

    .. math::

        \frac{\alpha}{2} \int u'(x)^2 \, dx
        + \frac{1}{2} \int \Big( c + \int_{x_0}^x u - f \Big)^2 dx

    over :math:`u` and the constant :math:`c`: its integral fits the data,
    and the first term keeps it smooth. The integrals are trapezoidal sums
    on the grid. The result solves one linear system with a dense matrix of
    the size of the data, which costs :math:`\mathcal{O}(n^3)` operations;
    it is meant for series of up to a few thousand points.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    f : array
        The data, a 1D array on a uniform grid.
    h : float
        The grid spacing.
    alpha : float
        The strength of the regularization, positive. Larger values give
        smoother derivatives; a good value makes the misfit of the integral
        about as large as the noise.

    Returns
    -------
    numpy.ndarray
        The derivative at the grid points.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import tikhonov_derivative
    >>> x = np.linspace(0, 1, 201)
    >>> rng = np.random.default_rng(1)
    >>> data = np.sin(2 * np.pi * x) + 0.01 * rng.standard_normal(x.size)
    >>> u = tikhonov_derivative(data, x[1] - x[0], alpha=1e-6)
    >>> exact = 2 * np.pi * np.cos(2 * np.pi * x)
    >>> bool(np.max(np.abs(u - exact)[20:-20]) < 0.5)
    True
    """
    f, h, alpha = _check_data(f, h, alpha)
    n = f.size
    B = _integration(n, h)
    D = _differences(n).toarray()
    matrix = (alpha / h) * D.T @ D + h * B.T @ B
    return linalg.solve(matrix, h * B.T @ f, assume_a="pos")


def tv_derivative(
    f: Any,
    h: float,
    alpha: float,
    iterations: int = 10000,
    tol: float = 1e-6,
) -> np.ndarray:
    r"""The derivative of noisy data by total variation regularization
    (Chartrand, 2011).

    The derivative :math:`u` minimizes

    .. math::

        \alpha \int |u'(x)| \, dx
        + \frac{1}{2} \int \Big( c + \int_{x_0}^x u - f \Big)^2 dx

    over :math:`u` and the constant :math:`c`. The total variation of a
    jump is its height, however steep the jump is, while the term of
    :func:`tikhonov_derivative` grows without bound for steep jumps. So
    jumps of the derivative, kinks of the data, stay sharp; in between, the
    derivative tends to be piecewise constant, and its jumps are a bit too
    small for large `alpha`. The minimum is found by the alternating
    direction method of multipliers (ADMM), which treats the differences
    :math:`z = \Delta u` as separate unknowns: each iteration solves a
    linear system with a matrix that is rarely factorized anew, and shrinks
    :math:`z` towards 0, which makes most differences exactly 0. The
    factorization costs :math:`\mathcal{O}(n^3)` operations and each
    iteration :math:`\mathcal{O}(n^2)`; it is meant for series of up to a
    few thousand points.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    f : array
        The data, a 1D array on a uniform grid.
    h : float
        The grid spacing.
    alpha : float
        The strength of the regularization, positive. Larger values give
        fewer and larger steps.
    iterations : int
        The largest number of iterations. If they do not suffice for the
        tolerance, the last iterate is returned with a ``RuntimeWarning``.
    tol : float
        The relative tolerance of the iteration: it stops when the
        constraint and the optimality condition hold to `tol` relative to
        the size of the derivative.

    Returns
    -------
    numpy.ndarray
        The derivative at the grid points.

    Examples
    --------
    The derivative of :math:`|x|` jumps from -1 to 1:

    >>> import numpy as np
    >>> from findiff import tv_derivative
    >>> x = np.linspace(-1, 1, 201)
    >>> rng = np.random.default_rng(2)
    >>> data = np.abs(x) + 0.01 * rng.standard_normal(x.size)
    >>> u = tv_derivative(data, x[1] - x[0], alpha=1e-3)
    >>> bool(np.max(np.abs(u - np.sign(x))[np.abs(x) > 0.1]) < 0.1)
    True
    """
    f, h, alpha = _check_data(f, h, alpha)
    iterations = _check_integer(iterations, "iterations", 1)
    if (
        isinstance(tol, bool)
        or not isinstance(tol, numbers.Real)
        or not np.isfinite(tol)
        or not tol > 0
    ):
        raise ValueError("`tol` must be a positive number, got %r." % (tol,))
    n = f.size
    B = _integration(n, h)
    D = _differences(n).toarray()
    normal = h * B.T @ B
    rhs = h * B.T @ f
    DtD = D.T @ D
    if np.ptp(f) == 0:
        # constant data: the tolerances below would vanish
        return np.zeros(n)
    # the typical size of u, for the absolute tolerances; data that are
    # constant up to rounding count with the size of their rounding errors
    size = max(np.ptp(f), np.finfo(float).eps * np.max(np.abs(f))) / ((n - 1) * h)
    # ADMM for alpha |z|_1 + fit(u) with the constraint z = D u
    rho = np.linalg.norm(normal, 2) / 4
    factor = linalg.cho_factor(normal + rho * DtD)
    u = linalg.cho_solve(factor, rhs)
    z = D @ u
    w = np.zeros(n - 1)
    for k in range(iterations):
        u = linalg.cho_solve(factor, rhs + rho * D.T @ (z - w))
        Du = D @ u
        previous = z
        z = _shrink(Du + w, alpha / rho)
        w = w + Du - z
        primal = np.linalg.norm(Du - z)
        dual = rho * np.linalg.norm(D.T @ (z - previous))
        primal_tol = tol * (
            np.sqrt(n) * size + max(np.linalg.norm(Du), np.linalg.norm(z))
        )
        dual_tol = tol * rho * (np.sqrt(n) * size + np.linalg.norm(D.T @ w))
        if primal <= primal_tol and dual <= dual_tol:
            break
        # balance the two residuals (Boyd et al. 2011, section 3.4.1)
        if k % 20 == 19:
            if primal / primal_tol > 10 * dual / dual_tol:
                rho, w = 2 * rho, w / 2
                factor = linalg.cho_factor(normal + rho * DtD)
            elif dual / dual_tol > 10 * primal / primal_tol:
                rho, w = rho / 2, 2 * w
                factor = linalg.cho_factor(normal + rho * DtD)
    else:
        warnings.warn(
            "tv_derivative did not converge in %d iterations: the constraint "
            "and the optimality condition are violated by %.1e and %.1e times "
            "their tolerances. The result is the last iterate; use more "
            "`iterations` or a larger `tol`."
            % (iterations, primal / primal_tol, dual / dual_tol),
            RuntimeWarning,
            stacklevel=2,
        )
    return u


def _shrink(values, threshold):
    """Soft thresholding, the proximal map of threshold * |.|."""
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0)
