"""Low-pass filters and artificial dissipation.

The compact filters of Lele (1992) and Gaitonde and Visbal (2000) compute a
filtered array from a tridiagonal system along one axis,

    alpha * g[i-1] + g[i] + alpha * g[i+1] = sum_n a[n] / 2 * (f[i+n] + f[i-n]),

with the sum over n = 0..N. The coefficients a[n] make the filter exact for
polynomials up to degree 2N - 1 (the filter is of order 2N) and remove the
shortest wave on the grid, the one that changes sign from point to point.
The free parameter alpha, between -0.5 and 0.5, sets how sharp the filter
is: the closer to 0.5, the fewer waves it touches.

The explicit filters of Shapiro (1970) and Bogey and Bailly (2004) are the
case alpha = 0, and the artificial dissipation of Kreiss and Oliger (1973)
is a term for the right-hand side of a time-dependent equation that damps
the same short waves.
"""

from __future__ import annotations

import math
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


# the 11-point optimized selective filter of Bogey and Bailly (2004), d_0..d_5
_BOGEY_BAILLY = np.array(
    [
        0.215044884112,
        -0.187772883589,
        0.123755948787,
        -0.059227575576,
        0.018721609157,
        -0.002999540835,
    ]
)

_KINDS = ("compact", "shapiro", "bogey-bailly")


def _explicit_coefficients(kind, acc, strength):
    """The coefficients a[0], ..., a[N] of an explicit filter (alpha = 0) in
    the form of the compact filters. The filtered value is
    f_i - strength * (d[0] f_i + sum_n d[n] (f_{i+n} + f_{i-n})), where the
    d[n] remove the part of f that the filter damps."""
    if kind == "bogey-bailly":
        d = _BOGEY_BAILLY
    else:
        # Shapiro: the transfer function 1 - sin(omega/2)^acc
        num = acc // 2
        k = np.arange(num + 1)
        binom = np.array([math.comb(acc, num + j) for j in k], dtype=float)
        d = (-1.0) ** k * binom / 4.0**num
    a = -2 * strength * d
    a[0] = 1 - strength * d[0]
    return a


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


def _check_strength(strength):
    if isinstance(strength, bool) or not isinstance(strength, numbers.Real):
        raise TypeError("`strength` must be a number, got %r." % (strength,))
    if not 0 < strength <= 1:
        raise ValueError(
            "`strength` must lie between 0 (exclusive) and 1, got %r." % (strength,)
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
    r"""A low-pass filter along one axis: compact or explicit.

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

    Two explicit filters are available with `kind`:

    - ``"shapiro"`` (Shapiro 1970): the filter of order `acc` = 2N on
      2N + 1 points, with the transfer function
      :math:`1 - \sin^{2N}(\omega/2)`. It is the compact filter with
      ``alpha=0``;
    - ``"bogey-bailly"``: the optimized selective filter of Bogey and Bailly
      (2004) on 11 points, which damps waves with fewer than about four
      points per wavelength and leaves longer waves nearly alone. It is of
      second order (`acc` is 2).

    Explicit filters are usually applied with a `strength` :math:`\sigma`
    below 1, as :math:`\hat f = f - \sigma D f`, where :math:`D f` is the
    part that the filter with full strength removes.

    Parameters
    ----------
    axis : int
        The axis along which to filter.
    acc : int, optional
        The order 2N of the filter, a positive even number: polynomials of
        degree below `acc` pass unchanged. Higher orders touch fewer waves.
        Default 8; not for ``kind="bogey-bailly"``.
    alpha : float, optional
        The parameter of the compact filter, between -0.5 and 0.5. The
        closer to 0.5, the sharper the filter: with ``alpha=0.49``, only the
        shortest waves are damped. Default 0.45; only for
        ``kind="compact"``.
    periodic : bool
        Whether the array is periodic along `axis`.
    kind : str
        ``"compact"`` (default), ``"shapiro"`` or ``"bogey-bailly"``.

        .. versionadded:: 0.17.0
    strength : float
        The strength :math:`\sigma` of an explicit filter, between 0
        (exclusive) and 1. Default 1.

        .. versionadded:: 0.17.0

    Near a non-periodic boundary, the filter uses a centered formula of
    lower order that still fits into the grid (for the explicit filters,
    Shapiro filters of lower order), and it leaves the boundary points
    themselves as they are.

    The filter does not need the grid spacing; it works on the grid points
    as they are, also on non-uniform grids.

    Examples
    --------
        >>> import numpy as np
        >>> from findiff import Filter
        >>> x = np.linspace(0, 1, 40, endpoint=False)
        >>> noisy = np.sin(2 * np.pi * x) + 0.1 * (-1.0) ** np.arange(40)
        >>> smooth = Filter(0, acc=8, alpha=0.45, periodic=True)(noisy)
        >>> bool(np.abs(smooth - np.sin(2 * np.pi * x)).max() < 1e-9)
        True
    """

    def __init__(
        self,
        axis: int = 0,
        acc: int | None = None,
        alpha: float | None = None,
        periodic: bool = False,
        kind: str = "compact",
        strength: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        if kind not in _KINDS:
            raise ValueError(
                "Unknown kind of filter %r; use 'compact', 'shapiro' or "
                "'bogey-bailly'." % (kind,)
            )
        if kind == "bogey-bailly":
            if acc is not None:
                raise ValueError(
                    "The filter of Bogey and Bailly has a fixed stencil of 11 "
                    "points and order 2; leave out `acc`."
                )
            acc = 2
        elif acc is None:
            acc = 8
        _check_acc(acc)
        if kind == "compact":
            if strength != 1:
                raise ValueError(
                    "`strength` is for the explicit filters ('shapiro' and "
                    "'bogey-bailly'); a compact filter is set with `alpha`."
                )
            alpha = 0.45 if alpha is None else alpha
            _check_alpha(alpha)
        else:
            if alpha is not None:
                raise ValueError(
                    "`alpha` is the parameter of the compact filter; the %s "
                    "filter is explicit." % kind
                )
            _check_strength(strength)
            alpha = 0.0
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        self.dim = int(axis)
        self.acc = int(acc)
        self.alpha = float(alpha)
        self.periodic = bool(periodic)
        self.kind = kind
        self.strength = float(strength)
        if kind == "compact":
            self.coefficients = filter_coefficients(self.acc, self.alpha)
        else:
            self.coefficients = _explicit_coefficients(kind, self.acc, self.strength)
        self._cache: dict[int, tuple[Any, Any]] = {}

    def __str__(self):
        if self.kind == "compact":
            return "Filter(axis=%d, acc=%d, alpha=%g)" % (
                self.dim,
                self.acc,
                self.alpha,
            )
        return "Filter(axis=%d, kind=%r, acc=%d, strength=%g)" % (
            self.dim,
            self.kind,
            self.acc,
            self.strength,
        )

    def _coefficients_for(self, reach):
        """The coefficients of the filter that reaches `reach` points to
        each side, used near a non-periodic boundary."""
        if self.kind == "compact":
            return filter_coefficients(2 * reach, self.alpha)
        return _explicit_coefficients("shapiro", 2 * reach, self.strength)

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
        num = len(self.coefficients) - 1
        if self.periodic and n < 2 * num + 1:
            raise ValueError(
                "This periodic filter needs at least %d points along its axis, "
                "but the array has only %d." % (2 * num + 1, n)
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
            coefs = self.coefficients if reach == num else self._coefficients_for(reach)
            left[i, i] = 1.0
            left[i, (i - 1) % n] += self.alpha
            left[i, (i + 1) % n] += self.alpha
            right[i, i] += coefs[0]
            for k in range(1, reach + 1):
                right[i, (i + k) % n] += coefs[k] / 2
                right[i, (i - k) % n] += coefs[k] / 2
        if self.alpha == 0:
            result = (None, sparse.csr_matrix(right))
        else:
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
        if lu is None:
            result = flat
        elif np.iscomplexobj(flat):
            result = lu.solve(np.ascontiguousarray(flat.real)) + 1j * lu.solve(
                np.ascontiguousarray(flat.imag)
            )
        else:
            result = lu.solve(np.ascontiguousarray(flat))
        return np.moveaxis(result.reshape(lines.shape), 0, axis)

    def matrix(self, shape: Any) -> Any:
        """The matrix of the filter for arrays of the given shape.

        For a compact filter, like the matrices of compact derivatives, it
        couples all points on a grid line along the axis, because it
        contains the inverse of the tridiagonal matrix. The matrix of an
        explicit filter is banded.
        """
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        axis = self._axis_of(len(shape))
        lu, right = self._rows(shape[axis])
        if lu is None:
            return kron_along_axis(right, shape, axis)
        mat = sparse.csr_matrix(lu.solve(right.toarray()))
        return kron_along_axis(mat, shape, axis)


class Dissipation(Expression):
    r"""Artificial dissipation along one axis (Kreiss and Oliger 1973).

    Central differences do not damp any wave. Adding a small dissipation
    term to the right-hand side of a time-dependent equation,
    :math:`u_t = L u + Q u`, damps the short waves that the grid resolves
    badly, while the long waves stay nearly untouched. For ``order=2p``,

    .. math::

        Q = -\frac{\sigma}{4^p\, h} \Delta_p^T \Delta_p,

    where :math:`\Delta_p` takes the undivided differences of order
    :math:`p`. In the interior this is
    :math:`\sigma (-1)^{p+1} h^{2p-1} (D_+ D_-)^p / 4^p`, the dissipation of
    Kreiss and Oliger, with the symbol
    :math:`-\sigma \sin^{2p}(\theta / 2) / h`: it is never positive, it is
    :math:`-\sigma / h` for the shortest wave, and it vanishes like
    :math:`\theta^{2p}` for long waves, so it does not change the order of a
    scheme of accuracy order up to ``2p - 1``.

    The form :math:`\Delta_p^T \Delta_p` needs no special formulas at
    the boundary: the matrix is symmetric and negative semidefinite also on
    non-periodic grids, so the dissipation never makes a scheme unstable.
    It vanishes on polynomials of degree below `order` in the interior, and
    of degree below ``order / 2`` everywhere.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    axis : int
        The axis along which to damp.
    h : float
        The grid spacing, uniform.
    order : int
        The order 2p of the differences, a positive even number. Default 4.
    strength : float
        The strength :math:`\sigma`, positive; typical values lie between 0.01
        and 1. With explicit time stepping, the largest stable time step
        shrinks when :math:`\sigma \Delta t / h` gets large. Default 0.1.
    periodic : bool
        Whether the array is periodic along `axis`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Dissipation
    >>> x = np.linspace(0, 1, 21)
    >>> dissipation = Dissipation(0, h=x[1] - x[0], order=4, strength=0.5)
    >>> bool(np.allclose(dissipation(x**3)[2:-2], 0))
    True
    >>> zigzag = (-1.0) ** np.arange(21)
    >>> float(dissipation(zigzag)[10] / zigzag[10] * (x[1] - x[0]))
    -0.5
    """

    def __init__(
        self,
        axis: int = 0,
        h: float = 1.0,
        order: int = 4,
        strength: float = 0.1,
        periodic: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        if isinstance(h, bool) or not isinstance(h, numbers.Real) or not h > 0:
            raise ValueError(
                "`h` must be the positive spacing of a uniform grid, got %r." % (h,)
            )
        if (
            isinstance(order, bool)
            or not isinstance(order, numbers.Integral)
            or order < 2
            or order % 2
        ):
            raise ValueError(
                "The order of the dissipation must be a positive even integer, "
                "got %r." % (order,)
            )
        if (
            isinstance(strength, bool)
            or not isinstance(strength, numbers.Real)
            or not strength > 0
        ):
            raise ValueError(
                "`strength` must be a positive number, got %r." % (strength,)
            )
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        self.dim = int(axis)
        self.h = float(h)
        self.order = int(order)
        self.strength = float(strength)
        self.periodic = bool(periodic)
        self._cache: dict[int, Any] = {}

    def __str__(self):
        return "Dissipation(axis=%d, order=%d, strength=%g)" % (
            self.dim,
            self.order,
            self.strength,
        )

    def set_accuracy(self, acc: int) -> None:
        # the dissipation has no accuracy order of its own
        pass

    def _axis_of(self, ndim):
        axis = self.dim if self.dim >= 0 else self.dim + ndim
        if not 0 <= axis < ndim:
            raise ValueError(
                "Cannot damp along axis %d of an array with %d dimension%s."
                % (self.dim, ndim, "" if ndim == 1 else "s")
            )
        return axis

    def _line_matrix(self, n):
        """The matrix for `n` points along the axis."""
        if n in self._cache:
            return self._cache[n]
        p = self.order // 2
        if n < p + 1 or (self.periodic and n < self.order + 1):
            raise ValueError(
                "Dissipation of order %d needs at least %d points along its "
                "axis, but the array has only %d."
                % (self.order, self.order + 1 if self.periodic else p + 1, n)
            )
        weights = np.array([(-1.0) ** (p - k) * math.comb(p, k) for k in range(p + 1)])
        if self.periodic:
            rows = np.repeat(np.arange(n), p + 1)
            cols = (rows + np.tile(np.arange(p + 1), n)) % n
            delta = sparse.csr_matrix((np.tile(weights, n), (rows, cols)), shape=(n, n))
        else:
            delta = sparse.diags(
                list(weights), list(range(p + 1)), shape=(n - p, n), format="csr"
            )
        mat = (-self.strength / (4.0**p * self.h)) * (delta.T @ delta)
        mat = sparse.csr_matrix(mat)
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
        return np.moveaxis(result.reshape(lines.shape), 0, axis)

    def matrix(self, shape: Any) -> Any:
        """The matrix of the dissipation for arrays of the given shape:
        symmetric and negative semidefinite."""
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        axis = self._axis_of(len(shape))
        return kron_along_axis(self._line_matrix(shape[axis]), shape, axis)
