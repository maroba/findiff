r"""Fractional derivatives and integrals with the Grünwald-Letnikov formula.

The Grünwald-Letnikov derivative of order :math:`\alpha` generalizes the
backward difference quotient :math:`h^{-n} \nabla^n f` to non-integer orders
by the binomial series of :math:`(1 - E^{-1})^\alpha`:

.. math::

    D^\alpha f(x) \approx h^{-\alpha} \sum_{k=0}^{n} \omega_k f(x - k h),
    \qquad \omega_k = (-1)^k \binom{\alpha}{k}.

Lubich's fractional linear multistep methods replace :math:`1 - \zeta` by
the generating polynomial of the backward differentiation formula of order
p, which gives order p. Starting weights near the lower terminal make the
formula exact for polynomials, so that the order holds for all smooth
functions, not only for those that vanish at the terminal with their
derivatives.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from math import ceil, comb
from typing import Any

import numpy as np
from scipy import sparse
from scipy.special import gamma, rgamma

from findiff.backend import get_namespace
from findiff.operators import Expression

__all__ = ["FractionalDiff", "fractional_weights"]

_KINDS = ("riemann-liouville", "caputo")
_SIDES = ("left", "right", "both")
_MAX_ACC = 6
# the largest condition number of the system for the starting weights
_MAX_CONDITION = 1e12


def _check_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError("`alpha` must be a real number, got %r." % (alpha,))
    alpha = float(alpha)
    if not np.isfinite(alpha):
        raise ValueError("`alpha` must be finite, got %r." % (alpha,))
    return alpha


def _check_acc(acc, largest):
    if isinstance(acc, bool) or not isinstance(acc, numbers.Integral):
        raise TypeError("`acc` must be an integer, got %r." % (acc,))
    if not 1 <= acc <= largest:
        raise ValueError("`acc` must be between 1 and %d, got %r." % (largest, acc))
    return int(acc)


def _bdf_polynomial(acc):
    """The coefficients of sum_{j=1}^{acc} (1 - z)^j / j, the generating
    polynomial of the backward differentiation formula of order `acc`."""
    coefs = np.zeros(acc + 1)
    for j in range(1, acc + 1):
        for i in range(j + 1):
            coefs[i] += comb(j, i) * (-1) ** i / j
    return coefs


def fractional_weights(alpha: float, n: int, acc: int = 1) -> np.ndarray:
    r"""The convolution weights of the fractional derivative of order `alpha`.

    For ``acc=1``, these are the Grünwald-Letnikov weights
    :math:`\omega_k = (-1)^k \binom{\alpha}{k}`, the coefficients of the
    power series of :math:`(1 - \zeta)^\alpha`. For higher `acc`, they are
    the weights of Lubich's fractional backward differentiation formula, the
    coefficients of :math:`\left(\sum_{j=1}^{p} (1 - \zeta)^j / j
    \right)^\alpha` with :math:`p` = `acc`.

    The derivative is :math:`h^{-\alpha} \sum_k \omega_k f(x - k h)`, without
    the starting weights that :class:`FractionalDiff` adds near the lower
    terminal.

    Parameters
    ----------
    alpha : float
        The order of the derivative; a negative order gives the weights of
        the Riemann-Liouville integral of order ``-alpha``.
    n : int
        The number of weights.
    acc : int
        The accuracy order, from 1 to 6.

    Returns
    -------
    numpy.ndarray
        The weights :math:`\omega_0, \dots, \omega_{n-1}`.

    Examples
    --------
    For integer orders, these are the backward differences:

    >>> fractional_weights(2, 4)
    array([ 1., -2.,  1.,  0.])
    >>> fractional_weights(0.5, 4)
    array([ 1.    , -0.5   , -0.125 , -0.0625])
    """
    alpha = _check_alpha(alpha)
    acc = _check_acc(acc, _MAX_ACC)
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError("`n` must be a non-negative integer, got %r." % (n,))
    a = _bdf_polynomial(acc)
    weights = np.zeros(int(n))
    if n == 0:
        return weights
    weights[0] = a[0] ** alpha
    # J. C. P. Miller's recurrence for the powers of a power series
    for m in range(1, int(n)):
        j = np.arange(1, min(m, acc) + 1)
        weights[m] = np.sum(((alpha + 1) * j - m) * a[j] * weights[m - j]) / (m * a[0])
    return weights


def _default_exponents(alpha, acc):
    """The powers 0, 1, ... below acc + ceil(alpha) (below acc for negative
    alpha): the starting weights make the formula exact for polynomials of
    this degree, which keeps the order `acc` up to the terminal."""
    return list(range(acc + max(ceil(alpha), 0)))


def _check_exponents(exponents):
    try:
        values = [float(q) for q in exponents]
    except TypeError:
        raise TypeError(
            "`exponents` must be a sequence of numbers, got %r." % (exponents,)
        ) from None
    if not all(np.isfinite(q) and q >= 0 for q in values):
        raise ValueError(
            "The exponents must be non-negative numbers, got %r." % (exponents,)
        )
    if len(set(values)) != len(values):
        raise ValueError("The exponents must be distinct, got %r." % (exponents,))
    return sorted(values)


def _starting_weights(matrix, alpha, exponents, caputo):
    """Adds the starting weights to the convolution `matrix` (for h = 1), so
    that it is exact for the powers x**q, q in `exponents`, of the distance
    x from the terminal."""
    n = matrix.shape[0]
    powers = np.array(exponents[:n], dtype=float)
    count = len(powers)
    if count == 0:
        return matrix
    points = np.arange(n, dtype=float)
    # the derivatives of x^q at the grid points x = 0, 1, ..., n-1
    factor = gamma(powers + 1) * rgamma(powers + 1 - alpha)
    targets = np.zeros((count, n))
    targets[:, 1:] = factor[:, None] * points[1:] ** (powers[:, None] - alpha)
    # at the terminal: zero for x^q with q > alpha, q! for q == alpha; the
    # Riemann-Liouville derivative of x^q with q < alpha is infinite there
    # (unless it vanishes), and gets the value of functions that vanish
    # there, zero.
    targets[:, 0] = np.where(powers == alpha, factor, 0.0)
    if caputo:
        # the Caputo derivative annihilates the Taylor polynomial of degree
        # ceil(alpha) - 1
        targets[(powers == np.round(powers)) & (powers < ceil(alpha)), :] = 0.0
    monomials = points[:, None] ** powers[None, :]
    reached = (matrix @ monomials).T
    vandermonde = np.arange(count, dtype=float)[None, :] ** powers[:, None]
    condition = np.linalg.cond(vandermonde)
    if not condition < _MAX_CONDITION:
        raise ValueError(
            "The starting weights for the exponents %r cannot be computed "
            "accurately (the condition number of their system is %.0e); use "
            "fewer exponents, or exponents further apart."
            % ([float(q) for q in powers], condition)
        )
    correction = np.linalg.solve(vandermonde, targets - reached)
    matrix[:, :count] += correction.T
    return matrix


def _left_matrix(n, alpha, acc, caputo, shifted, exponents):
    """The dense matrix of the left-sided derivative for h = 1."""
    if shifted:
        weights = fractional_weights(alpha, n + 1)
    else:
        weights = fractional_weights(alpha, n, acc)
    index = np.arange(n)
    lag = index[:, None] - index[None, :]
    if not shifted:
        matrix = np.where(lag >= 0, weights[np.clip(lag, 0, None)], 0.0)
        return _starting_weights(matrix, alpha, exponents, caputo)
    # shifted by one grid step: the weight w_k multiplies f(x - (k - 1) h)
    matrix = np.where(lag >= -1, weights[np.clip(lag + 1, 0, None)], 0.0)
    if acc == 2:
        # the weighted and shifted Grünwald difference of Tian, Zhou and Deng
        unshifted = np.where(lag >= 0, weights[np.clip(lag, 0, None)], 0.0)
        matrix = alpha / 2 * matrix + (1 - alpha / 2) * unshifted
    return matrix


class FractionalDiff(Expression):
    r"""The fractional derivative of order `alpha` along an axis.

    The derivative is approximated by the Grünwald-Letnikov formula and,
    for higher accuracy, by Lubich's fractional backward differentiation
    formulas:

    .. math::

        D^\alpha f(x_n) \approx h^{-\alpha} \left( \sum_{k=0}^{n} \omega_k
        f(x_{n-k}) + \sum_{j=0}^{s-1} w_{n,j} f(x_j) \right).

    The lower terminal of the derivative is the first grid point (the last
    one for the right-sided derivative). The starting weights
    :math:`w_{n,j}` make the formula exact for polynomials, so that it is of
    order `acc` for all smooth functions, wherever they start.

    Parameters
    ----------
    axis : int
        The axis along which to differentiate.
    alpha : float
        The order of the derivative. A negative order gives the
        Riemann-Liouville integral of order ``-alpha``; integer orders give
        the ordinary derivatives.
    h : float
        The grid spacing of the equidistant grid along `axis`.
    side : {"left", "right", "both"}
        The left-sided derivative :math:`D_+^\alpha` integrates from the
        first grid point, the right-sided :math:`D_-^\alpha` from the last
        one, with the sign convention :math:`D_-^n = (-1)^n D^n` for integer
        orders. ``"both"``
        is the Riesz derivative
        :math:`-(D_+^\alpha + D_-^\alpha) / (2 \cos(\pi \alpha / 2))`, the
        fractional Laplacian :math:`-(-\Delta)^{\alpha/2}` in 1D, for
        positive orders that are not odd integers.
    kind : {"riemann-liouville", "caputo"}
        The Caputo derivative differentiates :math:`f` minus its Taylor
        polynomial of degree :math:`\lceil \alpha \rceil - 1` at the terminal,
        so that it vanishes for constants, as initial value problems need.
        The Riemann-Liouville derivative is the limit of the Grünwald-Letnikov
        formula; at the terminal, where it is infinite unless :math:`f`
        vanishes there, the operator returns zero.
    acc : int
        The accuracy order: from 1 to 6, or 1 and 2 with `shifted`.
    shifted : bool
        Use the shifted Grünwald formula (``acc=1``, Meerschaert and
        Tadjeran) or the weighted and shifted Grünwald difference (``acc=2``,
        Tian, Zhou and Deng). They shift the sum by one grid point towards
        the other end, which makes implicit schemes for space-fractional
        diffusion with :math:`1 < \alpha \le 2` stable. They assume that the
        function vanishes outside of the grid and smoothly at the terminal,
        as with homogeneous Dirichlet conditions, and need the
        Riemann-Liouville kind.
    exponents : sequence of float, optional
        The powers :math:`q` of the distance from the terminal for which
        the starting weights make the formula exact. The default, the
        integers below ``acc + ceil(alpha)``, suits smooth functions.
        Solutions of fractional differential equations of order
        :math:`\alpha` behave like :math:`x^{k + j\alpha}` at the terminal;
        with these powers below `acc`, the formula keeps its order for them.
        For the Caputo derivative, the integers below ``ceil(alpha)`` are
        always among them. Many exponents, or exponents close to each other,
        make the starting weights inaccurate; such sets are refused. Not
        used with `shifted`.

    Examples
    --------
    The half derivative of :math:`x` is :math:`2 \sqrt{x / \pi}`:

    >>> import numpy as np
    >>> from findiff import FractionalDiff
    >>> x = np.linspace(0, 1, 101)
    >>> d = FractionalDiff(0, 0.5, h=x[1] - x[0])
    >>> bool(np.allclose(d(x), 2 * np.sqrt(x / np.pi)))
    True

    The Caputo derivative of :math:`e^x` of order 0.5, to fourth order:

    >>> from scipy.special import gammainc
    >>> d = FractionalDiff(0, 0.5, h=x[1] - x[0], kind="caputo", acc=4)
    >>> exact = np.exp(x) * gammainc(0.5, x)
    >>> bool(np.abs(d(np.exp(x)) - exact).max() < 1e-8)
    True
    """

    def __init__(
        self,
        axis: int = 0,
        alpha: float = 0.5,
        h: float = 1.0,
        side: str = "left",
        kind: str = "riemann-liouville",
        acc: int = 1,
        shifted: bool = False,
        exponents: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        if axis < 0:
            raise ValueError("`axis` must not be negative, got %r." % (axis,))
        self.axis = int(axis)
        self.alpha = _check_alpha(alpha)
        if isinstance(h, bool) or not isinstance(h, numbers.Real):
            raise TypeError("`h` must be a number, got %r." % (h,))
        if not (np.isfinite(h) and h > 0):
            raise ValueError("`h` must be a positive number, got %r." % (h,))
        self.h = float(h)
        if side not in _SIDES:
            raise ValueError(
                "`side` must be 'left', 'right' or 'both', got %r." % (side,)
            )
        if kind not in _KINDS:
            raise ValueError(
                "`kind` must be 'riemann-liouville' or 'caputo', got %r." % (kind,)
            )
        self.side = side
        self.kind = kind
        self.shifted = bool(shifted)
        if self.shifted and kind == "caputo":
            raise ValueError(
                "The shifted formulas approximate the Riemann-Liouville "
                "derivative of functions that vanish at the terminal; use "
                "kind='riemann-liouville'."
            )
        if side == "both":
            if kind == "caputo":
                raise ValueError(
                    "The Riesz derivative (side='both') is built from "
                    "Riemann-Liouville derivatives; use kind='riemann-liouville'."
                )
            if self.alpha <= 0 or (self.alpha % 2 == 1):
                raise ValueError(
                    "The Riesz derivative (side='both') needs a positive order "
                    "that is not an odd integer, got %r." % (alpha,)
                )
        self.acc = _check_acc(acc, 2 if self.shifted else _MAX_ACC)
        if exponents is not None and self.shifted:
            raise ValueError(
                "The shifted formulas have no starting weights; leave out `exponents`."
            )
        self.exponents = None if exponents is None else _check_exponents(exponents)
        self._cache: dict[int, np.ndarray] = {}

    def __str__(self):
        text = "FractionalDiff(axis=%d, alpha=%g, h=%g, side=%r, kind=%r, acc=%d" % (
            self.axis,
            self.alpha,
            self.h,
            self.side,
            self.kind,
            self.acc,
        )
        return text + (", shifted=True)" if self.shifted else ")")

    def set_grid(self, grid: Any) -> None:
        raise TypeError(
            "A fractional derivative gets its grid spacing when it is created: "
            "FractionalDiff(axis, alpha, h=...)."
        )

    def set_accuracy(self, acc: int) -> None:
        self.acc = _check_acc(acc, 2 if self.shifted else _MAX_ACC)
        self._cache.clear()

    def _matrix_1d(self, n):
        """The dense matrix along the axis, for `n` grid points."""
        if n not in self._cache:
            caputo = self.kind == "caputo"
            exponents = self.exponents
            if exponents is None:
                exponents = _default_exponents(self.alpha, self.acc)
            elif caputo:
                # the Caputo derivative must annihilate these powers
                missing = set(range(max(ceil(self.alpha), 0))) - set(exponents)
                exponents = sorted(set(exponents) | missing)
            left = _left_matrix(
                n, self.alpha, self.acc, caputo, self.shifted, exponents
            )
            if self.side == "left":
                matrix = left
            elif self.side == "right":
                matrix = left[::-1, ::-1]
            else:
                matrix = -(left + left[::-1, ::-1]) / (
                    2 * np.cos(np.pi * self.alpha / 2)
                )
            self._cache[n] = np.ascontiguousarray(matrix) / self.h**self.alpha
        return self._cache[n]

    def _check(self, shape):
        if self.axis >= len(shape):
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d "
                "dimension%s." % (self.axis, len(shape), "" if len(shape) == 1 else "s")
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        xp = get_namespace(f)
        if not hasattr(f, "shape"):
            f = np.asarray(f, dtype=float)
        self._check(f.shape)
        matrix = xp.asarray(self._matrix_1d(f.shape[self.axis]))
        moved = xp.moveaxis(f, self.axis, -1)
        return xp.moveaxis(moved @ matrix.T, -1, self.axis)

    def matrix(self, shape: Any) -> sparse.csr_matrix:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check(shape)
        before = int(np.prod(shape[: self.axis]))
        after = int(np.prod(shape[self.axis + 1 :]))
        result = sparse.csr_matrix(self._matrix_1d(shape[self.axis]))
        if after > 1:
            result = sparse.kron(result, sparse.identity(after, format="csr"))
        if before > 1:
            result = sparse.kron(sparse.identity(before, format="csr"), result)
        return sparse.csr_matrix(result)
