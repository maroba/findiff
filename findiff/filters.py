"""Compact low-pass filters.

The filters of Lele (1992) and Gaitonde and Visbal (2000) compute a filtered
array from a tridiagonal system along one axis,

    alpha * g[i-1] + g[i] + alpha * g[i+1] = sum_n a[n] / 2 * (f[i+n] + f[i-n]),

with the sum over n = 0..N. The coefficients a[n] make the filter exact for
polynomials up to degree 2N - 1 (the filter is of order 2N) and remove the
shortest wave on the grid, the one that changes sign from point to point.
The free parameter alpha, between -0.5 and 0.5, sets how sharp the filter
is: the closer to 0.5, the fewer waves it touches.
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from findiff.operators import Expression
from findiff.rowwise import kron_along_axis


def filter_coefficients(acc: int, alpha: float) -> np.ndarray:
    """The coefficients a[0], ..., a[N] of the compact filter of order
    ``acc = 2N`` with the parameter `alpha`.

    The conditions are that the filter keeps polynomials up to degree
    2N - 1 and removes the wave that changes sign from point to point.
    """
    num = acc // 2
    n = np.arange(num + 1, dtype=float)
    rows = [n ** (2 * m) for m in range(num)]
    rows.append((-1.0) ** n)
    rhs = [1.0 + 2 * alpha] + [2 * alpha] * (num - 1) + [0.0]
    return np.linalg.solve(np.array(rows), np.array(rhs))


def _check_acc(acc):
    if (
        isinstance(acc, bool)
        or not isinstance(acc, numbers.Integral)
        or acc < 2
        or acc % 2
    ):
        raise ValueError(
            "The order of a filter must be a positive even integer, got %r." % (acc,)
        )


def _check_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError("`alpha` must be a number, got %r." % (alpha,))
    if not -0.5 < alpha < 0.5:
        raise ValueError(
            "`alpha` must lie between -0.5 and 0.5 (exclusive), got %r. Values "
            "close to 0.5 give the sharpest filters." % (alpha,)
        )


class Filter(Expression):
    r"""A compact low-pass filter along one axis.

    Central differences and compact schemes do not damp any wave, so the
    waves that the grid resolves badly, which travel at the wrong speed, can
    pile up, and nonlinear terms can make them grow. Applying a filter now
    and then (for example after each time step) removes them, while the
    well-resolved part of the solution stays as it is to the order of the
    filter.

    The filtered array :math:`\hat f` solves the tridiagonal system

    .. math::

        \alpha \hat f_{i-1} + \hat f_i + \alpha \hat f_{i+1}
        = \sum_{n=0}^{N} \frac{a_n}{2} (f_{i+n} + f_{i-n})

    (Lele 1992, Gaitonde and Visbal 2000). With ``alpha=0`` the filter is
    explicit.

    Parameters
    ----------
    axis : int
        The axis along which to filter.
    acc : int
        The order 2N of the filter, a positive even number: polynomials of
        degree below `acc` pass unchanged. Higher orders touch fewer waves.
    alpha : float
        Between -0.5 and 0.5. The closer to 0.5, the sharper the filter:
        with ``alpha=0.49``, only the shortest waves are damped.
    periodic : bool
        Whether the array is periodic along `axis`.

    Near a non-periodic boundary, the filter uses a centered formula of
    lower order that still fits into the grid, and it leaves the boundary
    points themselves as they are.

    The filter does not need the grid spacing; it works on the grid points
    as they are, also on non-uniform grids.

    Examples
    --------
        >>> import numpy as np
        >>> from findiff import Filter
        >>> x = np.linspace(0, 1, 41)
        >>> noisy = np.sin(2 * np.pi * x) + 0.1 * (-1.0) ** np.arange(41)
        >>> smooth = Filter(0, acc=8, alpha=0.45)(noisy)
        >>> bool(np.abs(smooth - np.sin(2 * np.pi * x))[1:-1].max() < 1e-3)
        True
    """

    def __init__(
        self,
        axis: int = 0,
        acc: int = 8,
        alpha: float = 0.45,
        periodic: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        _check_acc(acc)
        _check_alpha(alpha)
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        self.dim = int(axis)
        self.acc = int(acc)
        self.alpha = float(alpha)
        self.periodic = bool(periodic)
        self.coefficients = filter_coefficients(self.acc, self.alpha)
        self._cache: dict[int, tuple[Any, Any]] = {}

    def __str__(self):
        return "Filter(axis=%d, acc=%d, alpha=%g)" % (self.dim, self.acc, self.alpha)

    def transfer_function(self, omega: Any) -> np.ndarray:
        r"""The factor :math:`T(\omega)` by which the filter multiplies the
        wave :math:`e^{i \omega j}` (away from boundaries), for wavenumbers
        :math:`\omega = k h` between 0 and :math:`\pi`."""
        omega = np.asarray(omega, dtype=float)
        numerator = sum(a * np.cos(n * omega) for n, a in enumerate(self.coefficients))
        return numerator / (1 + 2 * self.alpha * np.cos(omega))

    def _rows(self, n):
        """The right-hand side and the factorized left-hand side for `n`
        points along the axis."""
        if n in self._cache:
            return self._cache[n]
        num = self.acc // 2
        if self.periodic and n < 2 * num + 1:
            raise ValueError(
                "A periodic filter of order %d needs at least %d points along "
                "its axis, but the array has only %d." % (self.acc, 2 * num + 1, n)
            )
        left = sparse.lil_matrix((n, n))
        right = sparse.lil_matrix((n, n))
        for i in range(n):
            if self.periodic:
                reach = num
            else:
                reach = min(num, i, n - 1 - i)
            if reach == 0:
                left[i, i] = 1.0
                right[i, i] = 1.0
                continue
            coefs = (
                self.coefficients
                if reach == num
                else filter_coefficients(2 * reach, self.alpha)
            )
            left[i, i] = 1.0
            left[i, (i - 1) % n] += self.alpha
            left[i, (i + 1) % n] += self.alpha
            right[i, i] += coefs[0]
            for k in range(1, reach + 1):
                right[i, (i + k) % n] += coefs[k] / 2
                right[i, (i - k) % n] += coefs[k] / 2
        result = (splu(sparse.csc_matrix(left)), sparse.csr_matrix(right))
        self._cache[n] = result
        return result

    def _axis_of(self, ndim):
        axis = self.dim if self.dim >= 0 else self.dim + ndim
        if not 0 <= axis < ndim:
            raise ValueError(
                "Cannot filter along axis %d of an array with %d dimension%s."
                % (self.dim, ndim, "" if ndim == 1 else "s")
            )
        return axis

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        if f.dtype.kind not in "fc":
            f = f.astype(float)
        axis = self._axis_of(f.ndim)
        lu, right = self._rows(f.shape[axis])
        lines = np.moveaxis(f, axis, 0)
        flat = right @ lines.reshape(lines.shape[0], -1)
        if np.iscomplexobj(flat):
            result = lu.solve(np.ascontiguousarray(flat.real)) + 1j * lu.solve(
                np.ascontiguousarray(flat.imag)
            )
        else:
            result = lu.solve(np.ascontiguousarray(flat))
        return np.moveaxis(result.reshape(lines.shape), 0, axis)

    def matrix(self, shape: Any) -> Any:
        """The matrix of the filter for arrays of the given shape.

        Like the matrices of compact derivatives, it couples all points on
        a grid line along the axis, because it contains the inverse of the
        tridiagonal matrix.
        """
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        axis = self._axis_of(len(shape))
        lu, right = self._rows(shape[axis])
        mat = sparse.csr_matrix(lu.solve(right.toarray()))
        return kron_along_axis(mat, shape, axis)
