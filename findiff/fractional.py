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
from fractions import Fraction
from itertools import accumulate
from math import ceil, comb, isqrt, lcm, log2
from typing import Any

import numpy as np
from scipy import sparse

from findiff.backend import get_namespace
from findiff.operators import Expression, _keep_precision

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
    polynomial of the backward differentiation formula of order `acc`, as
    fractions."""
    coefs = [Fraction(0)] * (acc + 1)
    for j in range(1, acc + 1):
        for i in range(j + 1):
            coefs[i] += Fraction(comb(j, i) * (-1) ** i, j)
    return coefs


def _context(bits):
    """Floating point arithmetic with `bits` binary digits."""
    # sympy, which findiff requires, brings mpmath along
    import mpmath

    ctx = mpmath.MPContext()
    ctx.prec = bits
    return ctx


def _scaled_weights(ctx, alpha, n, acc, bits):
    """The convolution weights divided by the first one, and the first one,
    as integers in units of 2**-bits. The weights are accurate to about
    n**(|alpha| + 1) of these units."""
    a = _bdf_polynomial(acc)
    common = lcm(*(c.denominator for c in a))
    a = [int(c * common) for c in a]
    # a float is a fraction, so that the recurrence needs integers only
    numerator, denominator = Fraction(alpha).as_integer_ratio()
    weights = [1 << bits]
    # for a non-negative integer order, the series is a polynomial
    degree = acc * alpha if alpha >= 0 and alpha == int(alpha) else n
    # J. C. P. Miller's recurrence for the powers of a power series
    for m in range(1, n):
        if m > degree:
            weights.append(0)
            continue
        total = 0
        for j in range(1, min(m, acc) + 1):
            total += (
                ((numerator + denominator) * j - m * denominator)
                * a[j]
                * weights[m - j]
            )
        divisor = m * denominator * a[0]
        weights.append((2 * total + divisor) // (2 * divisor))
    first = ctx.power(ctx.mpf(a[0]) / common, ctx.mpf(alpha))
    return weights, int(ctx.ldexp(first, bits))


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
    n = int(n)
    if n == 0:
        return np.zeros(0)
    # In floating point numbers, the recurrence for the weights loses up to
    # 7 digits (alpha = 2.5, acc = 6), most of them within the first 100
    # weights. The weights are therefore computed as integers in units of
    # 2**-bits and rounded at the end: 53 bits for the result, the growth of
    # the errors in the recurrence, the decay of the weights and a reserve.
    bits = 128 + ceil((2 * abs(alpha) + 4) * log2(max(n, 2)))
    scaled, first = _scaled_weights(_context(2 * bits), alpha, n, acc, bits)
    # the division of integers is rounded correctly
    return np.array([first * weight / (1 << 2 * bits) for weight in scaled])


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


def _scaled_powers(ctx, n, exponent, bits):
    """m**exponent for m = 0, ..., n-1 (zero for m = 0) as integers in units
    of 2**-bits."""
    powers = [0] * n
    if n > 1:
        powers[1] = 1 << bits
    # only the powers of the primes need the power function, the others are
    # products
    factor = list(range(n))
    for p in range(2, isqrt(max(n - 1, 0)) + 1):
        if factor[p] == p:
            for m in range(p * p, n, p):
                if factor[m] == m:
                    factor[m] = p
    for m in range(2, n):
        p = factor[m]
        if p == m:
            powers[m] = int(ctx.ldexp(ctx.power(m, exponent), bits))
        else:
            powers[m] = (powers[p] * powers[m // p]) >> bits
    return powers


def _convolve(a, b):
    """The first len(a) terms of the convolution of two sequences of integers
    of the same length; those of `b` are not negative."""
    n = len(a)
    # make all terms non-negative and write each sequence as the digits of
    # one long integer: their product has the convolution as its digits
    shift = max(abs(v) for v in a)
    width = ((2 * shift * max(max(b), 1) * n).bit_length() + 7) // 8 + 1

    def pack(values):
        return int.from_bytes(
            b"".join(v.to_bytes(width, "little") for v in values), "little"
        )

    product = pack([v + shift for v in a]) * pack(b)
    digits = product.to_bytes(2 * n * width, "little")
    return [
        int.from_bytes(digits[m * width : (m + 1) * width], "little") - shift * partial
        for m, partial in enumerate(accumulate(b))
    ]


def _defect(n, alpha, acc, powers, caputo):
    """What the convolution sum (for h = 1) lacks of the derivative of x**q
    at the grid points x = 0, ..., n-1, for the exponents q in `powers`:
    an array of shape (len(powers), n).

    The derivative and the sum both grow like x**(q - alpha), while their
    difference falls or grows much more slowly. In floating point numbers,
    nothing is left of the difference from a few hundred points on. The two
    are therefore computed as integers in units of 2**-bits, with as many bits
    as the difference needs, and only the difference is rounded.
    """
    largest = max(powers)
    # 53 bits for the result and 75 in reserve; the errors of the weights are
    # summed up with x**q and have grown by x**(|alpha| + 1) in the
    # recurrence, and the difference can be as small as x**(-|alpha| - 1)
    bits = 128 + ceil((largest + 2 * abs(alpha) + 4) * log2(max(n, 2)))
    ctx = _context(2 * bits)
    order = ctx.mpf(alpha)

    def scaled(value):
        return int(ctx.ldexp(value, bits))

    weights, first_weight = _scaled_weights(ctx, alpha, n, acc, bits)
    # the sums of the weights, the sums of these sums and so on: the
    # convolutions with the binomial coefficients binom(x + j, j)
    sums = [np.array(list(accumulate(weights)), dtype=object)]
    for _ in range(int(largest)):
        sums.append(np.array(list(accumulate(sums[-1])), dtype=object))
    points = np.arange(n, dtype=object)
    inverse = np.array(_scaled_powers(ctx, n, -order, bits), dtype=object)

    defect = np.zeros((len(powers), n))
    for row, q in enumerate(powers):
        # without the rounding of q + 1 in floating point numbers
        factor = ctx.gamma(ctx.mpf(q) + 1) * ctx.rgamma(ctx.mpf(q) + 1 - order)
        if caputo and q == int(q) and q < ceil(alpha):
            # the Caputo derivative annihilates the Taylor polynomial of
            # degree ceil(alpha) - 1
            factor = ctx.mpf(0)
        if q == int(q):
            q = int(q)
            # x**q = sum_j c_j binom(x, j) with the forward differences c_j
            # of x**q at zero, and the convolution of the weights with
            # binom(x, j) is their (j + 1)-fold sum, shifted by j
            reached = np.zeros(n, dtype=object)
            for j in range(min(q, n - 1) + 1):
                c = sum((-1) ** (j - i) * comb(j, i) * i**q for i in range(j + 1))
                reached[j:] += c * sums[j][: n - j]
            target = scaled(factor) * inverse * points**q
        else:
            exponent = ctx.mpf(q)
            reached = np.array(
                _convolve(weights, _scaled_powers(ctx, n, exponent, bits)),
                dtype=object,
            )
            reached >>= bits
            target = scaled(factor) * np.array(
                _scaled_powers(ctx, n, exponent - order, bits), dtype=object
            )
        target >>= bits
        # at the terminal: zero for x^q with q > alpha, q! for q == alpha; the
        # Riemann-Liouville derivative of x^q with q < alpha is infinite there
        # (unless it vanishes), and gets the value of functions that vanish
        # there, zero.
        target[0] = scaled(factor) if q == alpha else 0
        difference = target - (first_weight * reached >> bits)
        # the division of integers is rounded correctly
        defect[row] = [value / (1 << bits) for value in difference]
    return defect


def _starting_weights(n, alpha, acc, exponents, caputo):
    """The starting weights (for h = 1) that make the convolution sum exact
    for the powers x**q, q in `exponents`, of the distance x from the
    terminal: an array of shape (n, number of exponents)."""
    powers = np.array(exponents[:n], dtype=float)
    count = len(powers)
    if count == 0:
        return np.zeros((n, 0))
    vandermonde = np.arange(count, dtype=float)[None, :] ** powers[:, None]
    condition = np.linalg.cond(vandermonde)
    if not condition < _MAX_CONDITION:
        raise ValueError(
            "The starting weights for the exponents %r cannot be computed "
            "accurately (the condition number of their system is %.0e); use "
            "fewer exponents, or exponents further apart."
            % ([float(q) for q in powers], condition)
        )
    defect = _defect(n, alpha, acc, [float(q) for q in powers], caputo)
    return np.linalg.solve(vandermonde, defect).T


def _convolution_matrix(weights, n, shift=0):
    """The matrix with weights[i - j + shift] in row i and column j."""
    matrix = np.zeros((n, n))
    for i in range(n):
        stop = min(i + shift + 1, n)
        matrix[i, :stop] = weights[i + shift :: -1][:stop]
    return matrix


def _left_matrix(n, alpha, acc, caputo, shifted, exponents):
    """The dense matrix of the left-sided derivative for h = 1."""
    if not shifted:
        matrix = _convolution_matrix(fractional_weights(alpha, n, acc), n)
        count = min(len(exponents), n)
        matrix[:, :count] += _starting_weights(n, alpha, acc, exponents, caputo)
        return matrix
    weights = fractional_weights(alpha, n + 1)
    # shifted by one grid step: the weight w_k multiplies f(x - (k - 1) h)
    matrix = _convolution_matrix(weights, n, shift=1)
    if acc == 2:
        # the weighted and shifted Grünwald difference of Tian, Zhou and Deng
        unshifted = _convolution_matrix(weights, n)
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

    Notes
    -----
    The weights are computed with integers of as many bits as the number of
    grid points needs and rounded at the end, so that the order `acc` holds
    on grids of any size. The round-off of the sum itself remains: about
    :math:`10^{-16} h^{-\alpha}` times the size of the data, and more for a
    high `acc`, whose starting weights are larger. The matrix along the axis
    is dense, with :math:`n^2` entries for :math:`n` grid points.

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
        return _keep_precision(xp.moveaxis(moved @ matrix.T, -1, self.axis), f)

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
