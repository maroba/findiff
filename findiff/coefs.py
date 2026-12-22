"""
This module determines finite difference coefficients for uniform and
non-uniform grids for any desired even accuracy order.

Most important function:

coefficients(deriv, acc=None, offsets=None, symbolic=False)

to calculate the finite difference coefficients for a given derivative
order and given accuracy order to given offsets.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np


def _sympy():
    """Imports sympy on first use.

    Only the symbolic features need it, and importing it takes a noticeable
    part of the time to import findiff.
    """
    import sympy

    return sympy


def coefficients(
    deriv: int,
    acc: int | None = None,
    offsets: Sequence[float] | np.ndarray | None = None,
    symbolic: bool = False,
    analytic_inv: bool = False,
) -> dict:
    """
    Calculates the finite difference coefficients for given derivative order and accuracy order.

    If acc is given, the coefficients are calculated for central, forward and backward
    schemes resulting in the specified accuracy order.

    If offsets are given, the coefficients are calculated for the offsets as specified
    and the resulting accuracy order is computed.

    *Either* acc *or* offsets must be given.

    Assumes that the underlying grid is uniform. This function is available at the `findiff`
    package level.

    :param deriv: The derivative order. With ``deriv=0`` and `offsets`, the
        weights interpolate the function at the point of the offset 0, e.g.
        at a midpoint with half-integer offsets.
    :type deriv: int >= 0

    :param acc: The accuracy order.
    :type acc:  even int > 0:

    :param offsets: The offsets for which to calculate the coefficients, in
        units of the grid spacing. Half-integer offsets give the stencils at
        the midpoints of a staggered grid.
    :type offsets: list of numbers

    :raises ValueError: if invalid arguments are given

    :return: dict with the finite difference coefficients and corresponding offsets
    """

    _validate_deriv(deriv, allow_zero=True)
    if offsets is not None:
        offsets = list(offsets)

    if acc is not None and offsets:
        raise ValueError("acc and offsets cannot both be given")

    if deriv == 0 and not offsets:
        raise ValueError(
            "The weights for deriv=0 interpolate between grid points, so they "
            "need the offsets of the stencil, relative to the point of "
            "interpolation, e.g. offsets=[-1.5, -0.5, 0.5, 1.5] for the "
            "midpoint of four points. At a grid point itself, the value needs "
            "no stencil."
        )

    if offsets:
        if deriv == 0 and any(off == 0 for off in offsets):
            raise ValueError(
                "The offsets for deriv=0 contain 0, the point of interpolation "
                "itself, where the value needs no stencil: its weight is 1 and "
                "all others are 0."
            )
        if deriv >= len(offsets):
            raise ValueError(
                f"can not compute derivative of order {deriv} using {len(offsets)} offsets."
            )
        return calc_coefs(deriv, offsets, symbolic, analytic_inv)

    if acc is None:
        raise ValueError("either acc or offsets has to be given")

    _validate_acc(acc)
    ret = {}
    num_central_coefs = 2 * math.floor((deriv + 1) / 2) - 1 + acc
    num_side_coefs = num_central_coefs // 2

    # Determine central coefficients
    offsets = list(range(-num_side_coefs, num_side_coefs + 1))
    ret["center"] = calc_coefs(deriv, offsets, symbolic, analytic_inv)

    # Determine forward coefficients

    if deriv % 2 == 0:
        num_coef = num_central_coefs + 1
    else:
        num_coef = num_central_coefs

    offsets = list(range(num_coef))
    ret["forward"] = calc_coefs(deriv, offsets, symbolic, analytic_inv)

    # Determine backward coefficients

    offsets = list(range(-num_coef + 1, 1))
    ret["backward"] = calc_coefs(deriv, offsets, symbolic, analytic_inv)

    return ret


def optimized_coefficients(
    deriv: int,
    offsets: Sequence[float] | np.ndarray,
    acc: int,
    max_wavenumber: float = np.pi / 2,
) -> dict:
    r"""Dispersion-relation-preserving coefficients (Tam and Webb, 1993).

    A stencil with more points than its accuracy order needs has free
    weights. Instead of a higher order, they are chosen to minimize the error
    of the modified wavenumber over the wavenumbers :math:`k h` from 0 to
    `max_wavenumber`:

    .. math::

        \int_0^{\eta} \Big| \sum_j c_j e^{i j \theta} - (i\theta)^n
        \Big|^2 d\theta \to \min, \qquad \eta = \text{max\_wavenumber},

    subject to accuracy order `acc` (the Taylor conditions). Such stencils
    resolve short waves with fewer points per wavelength than the standard
    stencil of the same width, which has the highest order instead. For the
    first derivative on seven points with ``acc=4`` and
    :math:`\eta = \pi/2`, these are the weights of Tam and Webb:
    :math:`c_1 = 0.79926643`, :math:`c_2 = -0.18941314`,
    :math:`c_3 = 0.02651995` (and :math:`c_{-j} = -c_j`).

    .. versionadded:: 0.17.0

    :param deriv: The derivative order.
    :type deriv: int > 0

    :param offsets: The offsets of the stencil, in units of the grid spacing.
    :type offsets: list of numbers

    :param acc: The accuracy order to keep. The stencil needs more than
        ``deriv + acc`` points, so that weights are left to optimize.
    :type acc: int > 0

    :param max_wavenumber: The largest scaled wavenumber :math:`k h` of the
        optimization, in :math:`(0, \pi]`.
    :type max_wavenumber: float

    :return: dict with the coefficients, the offsets and the accuracy order,
        as :func:`coefficients` returns them for given offsets.

    **Example**:

    >>> import numpy as np
    >>> from findiff.coefs import optimized_coefficients
    >>> c = optimized_coefficients(1, [-3, -2, -1, 0, 1, 2, 3], acc=4)
    >>> np.round(c["coefficients"][4:], 8)
    array([ 0.79926643, -0.18941314,  0.02651995])
    """
    _validate_deriv(deriv)
    if isinstance(acc, bool) or not isinstance(acc, numbers.Integral) or acc < 1:
        raise ValueError("acc must be a positive integer, got %r." % (acc,))
    offsets = [float(o) for o in np.asarray(offsets, dtype=float).reshape(-1)]
    if len(set(offsets)) != len(offsets):
        raise ValueError("The offsets must be distinct.")
    num_conditions = deriv + acc
    if len(offsets) < num_conditions:
        raise ValueError(
            "A stencil of accuracy order %d for derivative order %d needs at "
            "least %d points, got %d." % (acc, deriv, num_conditions, len(offsets))
        )
    if not 0 < max_wavenumber <= np.pi:
        raise ValueError(
            "max_wavenumber must lie in (0, pi], got %r." % (max_wavenumber,)
        )

    off = np.array(offsets)
    # Taylor conditions: sum_j c_j off_j^m / m! = delta_{m, deriv}
    conditions = np.array([off**m / math.factorial(m) for m in range(num_conditions)])
    rhs = np.zeros(num_conditions)
    rhs[deriv] = 1.0

    # The integral of the squared error, by Gauss-Legendre quadrature, as a
    # least squares problem; the weights that satisfy the Taylor conditions
    # are c = c0 + N z with the null space N of the conditions.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    theta = (nodes + 1) * max_wavenumber / 2
    root = np.sqrt(weights * max_wavenumber / 2)
    basis = root[:, None] * np.exp(1j * np.outer(theta, off))
    target = root * (1j * theta) ** deriv
    particular = np.linalg.lstsq(conditions, rhs, rcond=None)[0]
    _, singular, vt = np.linalg.svd(conditions)
    null = vt[np.sum(singular > 1e-12 * singular[0]) :].T
    residual = target - basis @ particular
    matrix = basis @ null
    z = np.linalg.lstsq(
        np.vstack([matrix.real, matrix.imag]),
        np.concatenate([residual.real, residual.imag]),
        rcond=None,
    )[0]
    solution = particular + null @ z
    coefs = solution
    if np.allclose(np.sort(off), np.sort(-off)):
        # symmetric offsets: remove the rounding errors from the symmetry
        mirror = np.array([coefs[offsets.index(-o)] for o in offsets])
        sign = -1 if deriv % 2 else 1
        coefs = (coefs + sign * mirror) / 2
    accuracy = Solver().calc_accuracy(deriv, offsets, list(coefs), {0: 1})
    order = np.argsort(off)
    return {
        "coefficients": coefs[order],
        "offsets": off[order],
        "accuracy": accuracy,
    }


def least_squares_coefficients(
    deriv: int,
    offsets: Sequence[float] | np.ndarray,
    degree: int,
) -> dict:
    r"""Weights of a derivative of the least squares polynomial
    (Savitzky and Golay, 1964).

    The polynomial :math:`p` of degree `degree` that fits the values at the
    `offsets` best in the least squares sense is differentiated at the
    offset 0:

    .. math::

        f^{(n)}(0) \approx p^{(n)}(0) = \frac{1}{h^n} \sum_j c_j f(j h).

    With more offsets than ``degree + 1``, the weights average the data:
    they are exact for polynomials up to `degree`, like a finite difference
    of the same accuracy, but random noise in the data reaches the result
    damped. For uncorrelated noise of standard deviation :math:`\sigma`, the
    result has the standard deviation :math:`\sigma \sqrt{\sum_j c_j^2} / h^n`,
    much smaller than for the finite difference on ``deriv + acc`` points.
    With exactly ``degree + 1`` offsets, the weights are those of
    :func:`coefficients`.

    On symmetric offsets, the weights of ``degree = 2k`` and ``2k + 1``
    agree for even `deriv`, and those of ``2k - 1`` and ``2k`` for odd
    `deriv`, as for the filter of :func:`scipy.signal.savgol_filter`.

    .. versionadded:: 0.17.0

    :param deriv: The derivative order; 0 smooths the data.
    :type deriv: int >= 0

    :param offsets: The offsets of the points, in units of the grid
        spacing h, at least ``degree + 1`` distinct numbers.
    :type offsets: list of numbers

    :param degree: The degree of the polynomial, at least `deriv`.
    :type degree: int

    :return: dict with the coefficients, the offsets and the accuracy order,
        as :func:`coefficients` returns them for given offsets.

    **Example**: the first derivative from the parabola through five points,

    >>> from findiff.coefs import least_squares_coefficients
    >>> c = least_squares_coefficients(1, [-2, -1, 0, 1, 2], degree=2)
    >>> [round(float(w), 12) for w in c["coefficients"]]
    [-0.2, -0.1, 0.0, 0.1, 0.2]
    >>> c["accuracy"]
    2
    """
    _validate_deriv(deriv, allow_zero=True)
    if (
        isinstance(degree, bool)
        or not isinstance(degree, numbers.Integral)
        or degree < deriv
    ):
        raise ValueError(
            "The degree of the polynomial must be an integer of at least the "
            "derivative order %d, got %r." % (deriv, degree)
        )
    off = np.asarray(offsets, dtype=float).reshape(-1)
    if not np.all(np.isfinite(off)):
        raise ValueError("The offsets must be finite numbers.")
    if len(set(off.tolist())) != len(off):
        raise ValueError("The offsets must be distinct.")
    if len(off) < degree + 1:
        raise ValueError(
            "A polynomial of degree %d needs at least %d points, got %d."
            % (degree, degree + 1, len(off))
        )
    order = np.argsort(off)
    off = off[order]
    coefs = _least_squares_weights(deriv, off, degree)
    if np.allclose(off, -off[::-1]):
        # symmetric offsets: remove the rounding errors from the symmetry
        sign = -1 if deriv % 2 else 1
        coefs = (coefs + sign * coefs[::-1]) / 2
    accuracy = Solver().calc_accuracy(deriv, list(off), list(coefs), {0: 1})
    return {"coefficients": coefs, "offsets": off, "accuracy": accuracy}


def _least_squares_weights(deriv, offsets, degree):
    """The weights of the derivative of order `deriv` at 0 of the least
    squares polynomial of `degree` through the `offsets`, which may be a
    stack of shape (..., points): the row `deriv` of the pseudo-inverse of
    the Vandermonde matrix, times deriv!. The offsets are scaled to [-1, 1]
    for the conditioning."""
    offsets = np.asarray(offsets, dtype=float)
    scale = np.max(np.abs(offsets), axis=-1, keepdims=True)
    scaled = offsets / scale
    vandermonde = scaled[..., :, None] ** np.arange(degree + 1)
    inverse = np.linalg.pinv(vandermonde)
    return inverse[..., deriv, :] * math.factorial(deriv) / scale**deriv


def calc_coefs(deriv, offsets, symbolic=False, analytic_inv=False, alphas=None):
    """The working horse for calculating finite difference coefficients on equidistant grids.

    Args:
        deriv: int
            The order of the derivative.
        offsets: list of ints
            Which neighboring points to use.
        symbolic: bool
            Compute symbolically or numerically.
        analytic_inv: bool
            Use analytic inverse for Vandermonde matrix or numerical.
        alphas: dict
            Specifies the implicit scheme to use (the left hand side of the
            system equation in `CompactScheme`). If None, normal (explicit)
            finite differences will be used.

    Returns:
        A dict describing the finite difference scheme.
    """

    if alphas and analytic_inv:
        raise NotImplementedError(
            "compact finite differences for analytic inversion not yet implemented"
        )
    if not alphas:
        alphas = {0: 1}

    if symbolic:
        # exact offsets, so that half-integer ones give exact fractions
        offsets = [_exact(off) for off in offsets]

    if analytic_inv:
        if symbolic:
            solver = SymbolicAnalyticSolver()
        else:
            solver = AnalyticSolver()
    else:
        if symbolic:
            solver = SymbolicSolver()
        else:
            solver = Solver()

    calculator = CoefficientCalculator(deriv, offsets, alphas, solver)

    calculator.solve()
    coefs = list(calculator.sol.values())

    if not symbolic:
        offsets = np.array(offsets)

    return {"coefficients": coefs, "offsets": offsets, "accuracy": calculator.acc}


def coefficients_non_uni(deriv, acc, coords, idx):
    """
    Calculates the finite difference coefficients for given derivative order and accuracy order.
    Assumes that the underlying grid is non-uniform.

    :param deriv: int > 0: The derivative order.

    :param acc:  even int > 0: The accuracy order.

    :param coords:  1D numpy.ndarray: the coordinates of the axis for the partial derivative

    :param idx:  int: index of the grid position where to calculate the coefficients

    :return: dict with the finite difference coefficients and corresponding offsets
    """

    _validate_deriv(deriv)
    _validate_acc(acc)
    coords = _as_float(coords)

    num_central = 2 * math.floor((deriv + 1) / 2) - 1 + acc

    if deriv % 2 == 0:
        num_coef = num_central + 1
    else:
        num_coef = num_central

    # Non-uniform central stencils get no symmetry bonus, so size them like the
    # one-sided schemes (num_coef points) to reach the requested order `acc`.
    num_side = num_coef // 2

    # Points near the boundary use the num_coef points closest to the boundary,
    # which include the boundary point itself. This keeps time-dependent
    # problems stable (unlike one-sided stencils starting at the point itself).
    if idx < num_side:
        matrix = _build_matrix_non_uniform(idx, num_coef - 1 - idx, coords, idx)

        offsets = list(range(-idx, num_coef - idx))
        rhs = _build_rhs(offsets, deriv, alphas={0: 1})

        ret = {
            "coefficients": np.linalg.solve(matrix, rhs),
            "offsets": np.array(offsets),
        }

    elif idx >= len(coords) - num_side:
        k = len(coords) - 1 - idx  # distance from the right boundary
        matrix = _build_matrix_non_uniform(num_coef - 1 - k, k, coords, idx)

        offsets = list(range(-num_coef + 1 + k, k + 1))
        rhs = _build_rhs(offsets, deriv, alphas={0: 1})

        ret = {
            "coefficients": np.linalg.solve(matrix, rhs),
            "offsets": np.array(offsets),
        }

    else:
        matrix = _build_matrix_non_uniform(num_side, num_side, coords, idx)

        offsets = list(range(-num_side, num_side + 1))
        rhs = _build_rhs(offsets, deriv, alphas={0: 1})

        ret = {
            "coefficients": np.linalg.solve(matrix, rhs),
            "offsets": np.array([p for p in range(-num_side, num_side + 1)]),
        }

    return ret


def calc_coefs_non_uni_batched(deriv, acc, coords):
    """Compute FD coefficients for all points on a non-uniform grid using batched linear algebra.

    Instead of solving one linear system per grid point, this groups points by stencil type
    (forward/central/backward) and solves all systems in each group with a single batched
    ``np.linalg.solve`` call.

    :param deriv: int > 0: The derivative order.
    :param acc:  even int > 0: The accuracy order.
    :param coords: 1D numpy.ndarray: the coordinates of the axis.
    :return: dict with 'forward', 'backward', 'center' keys plus 'num_bndry'.
             Each scheme dict contains 'coefficients' (2D array) and 'offsets'. For
             'center', the offsets are a 1D array shared by all points. For 'forward'
             and 'backward' (the points near the boundary), they are a 2D array with
             one row per point: these points use the num_coef points closest to the
             boundary, which include the boundary point itself.
    """
    _validate_deriv(deriv)
    _validate_acc(acc)
    coords = _as_float(coords)

    num_central = 2 * math.floor((deriv + 1) / 2) - 1 + acc
    num_coef = num_central + 1 if deriv % 2 == 0 else num_central
    # Non-uniform central stencils get no symmetry bonus, so size them like the
    # one-sided schemes (num_coef points) to reach the requested order `acc`.
    num_side = num_coef // 2

    N = len(coords)

    fwd_indices = np.arange(min(num_side, N))
    fwd_rows = [
        _solve_non_uni_batched(coords, np.array([i]), i, num_coef - 1 - i, deriv)[0]
        for i in fwd_indices
    ]
    fwd_offsets = [np.arange(-i, num_coef - i) for i in fwd_indices]

    bwd_start = max(num_side, N - num_side)
    bwd_indices = np.arange(bwd_start, N)
    bwd_rows, bwd_offsets = [], []
    for idx in bwd_indices:
        k = N - 1 - idx  # distance from the right boundary
        bwd_rows.append(
            _solve_non_uni_batched(coords, np.array([idx]), num_coef - 1 - k, k, deriv)[
                0
            ]
        )
        bwd_offsets.append(np.arange(-num_coef + 1 + k, k + 1))

    ctr_indices = np.arange(num_side, max(num_side, N - num_side))
    ctr_weights = _solve_non_uni_batched(coords, ctr_indices, num_side, num_side, deriv)

    return {
        "forward": {
            "coefficients": np.array(fwd_rows).reshape(-1, num_coef),
            "offsets": np.array(fwd_offsets, dtype=int).reshape(-1, num_coef),
        },
        "backward": {
            "coefficients": np.array(bwd_rows).reshape(-1, num_coef),
            "offsets": np.array(bwd_offsets, dtype=int).reshape(-1, num_coef),
        },
        "center": {
            "coefficients": ctr_weights,
            "offsets": np.arange(-num_side, num_side + 1),
        },
        "num_bndry": num_side,
    }


def _as_float(coords):
    """Integer coordinates as floating point numbers: their powers in the
    equations for the weights overflow."""
    dtype = getattr(coords, "dtype", None)
    if dtype is None or np.dtype(dtype).kind in "iub":
        return np.asarray(coords, dtype=float)
    return coords


def _solve_non_uni_batched(coords, indices, p, q, deriv):
    """Solve for FD coefficients for multiple points with the same stencil structure.

    Builds all Vandermonde-like matrices at once and calls ``np.linalg.solve``
    with a 3-D array of matrices and a 2-D array of right-hand sides.

    :param coords: 1D coordinate array.
    :param indices: 1D integer array of grid-point indices to compute for.
    :param p: number of stencil points to the left.
    :param q: number of stencil points to the right.
    :param deriv: derivative order.
    :return: 2D array of shape (len(indices), stencil_size).
    """
    n = len(indices)
    stencil_size = p + q + 1

    if n == 0:
        return np.empty((0, stencil_size))

    j_offsets = np.arange(-p, q + 1)

    # Coordinate differences: shape (n, stencil_size)
    idx_matrix = indices[:, None] + j_offsets[None, :]
    coord_diffs = coords[idx_matrix] - coords[indices, None]

    # Build Vandermonde-like matrices: shape (n, stencil_size, stencil_size)
    # matrices[i, row, col] = coord_diffs[i, col] ** row
    powers = np.arange(stencil_size)
    matrices = coord_diffs[:, None, :] ** powers[None, :, None]

    # Build RHS: only position `deriv` is non-zero (= deriv!)
    rhs = _build_rhs(list(j_offsets), deriv, alphas={0: 1})
    # np.linalg.solve with 3D A expects b to have shape (..., m, k), not (..., m)
    rhs_col = rhs[:, np.newaxis]  # (stencil_size, 1)
    rhs_batch = np.broadcast_to(rhs_col, (n, stencil_size, 1)).copy()

    return np.linalg.solve(matrices, rhs_batch)[:, :, 0]


def vandermonde_matrix(values):
    A = [([1 for _ in values])]
    for i in range(1, len(values)):
        A.append([j**i for j in values])
    return A


def _build_rhs(
    offsets,
    deriv,
    alphas,
    symbolic=False,
):
    """The right hand side of the equation system matrix"""

    if symbolic:
        frac = lambda num, denom: _sympy().Rational(num, denom)  # noqa: E731
    else:
        frac = lambda num, denom: num / denom  # noqa: E731

    b = [0 for _ in offsets]
    for j in range(deriv, len(offsets)):
        b[j] = frac(math.factorial(j), math.factorial(j - deriv)) * sum(
            r ** (j - deriv) * alphas[r] for r in alphas
        )

    if symbolic:
        return _sympy().Matrix(b)
    else:
        return np.array(b, dtype="float")


def _build_matrix_non_uniform(p, q, coords, k):
    """Constructs the equation matrix for the finite difference coefficients of non-uniform grids at location k"""
    A = [[1] * (p + q + 1)]
    for i in range(1, p + q + 1):
        line = [(coords[k + j] - coords[k]) ** i for j in range(-p, q + 1)]
        A.append(line)
    return np.array(A, dtype="float")


def _validate_acc(acc):
    if (
        isinstance(acc, bool)
        or not isinstance(acc, numbers.Integral)
        or acc % 2 == 1
        or acc <= 0
    ):
        raise ValueError(
            "Accuracy order acc must be positive EVEN integer, got %r" % (acc,)
        )


def _validate_deriv(deriv, allow_zero=False):
    lowest = 0 if allow_zero else 1
    if (
        isinstance(deriv, bool)
        or not isinstance(deriv, numbers.Integral)
        or deriv < lowest
    ):
        if allow_zero:
            raise ValueError(
                "Derive degree must be a non-negative integer, got %r" % (deriv,)
            )
        raise ValueError("Derive degree must be positive integer, got %r" % (deriv,))


class InverseVandermondeColumn:
    def __init__(self, symbolic=False):

        self.symbolic = symbolic
        if symbolic:
            self.take = lambda arr, ids: [arr[idx] for idx in ids]  # noqa: E731
            self.prod = _sympy().prod
            self.minus = lambda x, arr: [x - val for val in arr]  # noqa: E731
            self.frac = lambda num, denom: _sympy().Rational(num, denom)  # noqa: E731
        else:
            self.take = lambda arr, ids: arr[ids]  # noqa: E731
            self.prod = np.prod
            self.minus = lambda x, arr: x - arr  # noqa: E731
            self.frac = lambda num, denom: num / denom  # noqa: E731

    def compute(self, column, offsets):
        """Computes a given column of the inverse of the Vandermonde matrix that
        belongs to given offsets, multiplied by the factorial of the column index.

        This code implements the first equation for b_kj under "Proof 1" in
        https://proofwiki.org/wiki/Inverse_of_Vandermonde_Matrix
        Note that the result has to be transposed because the original Vandermonde
        matrix is defined transposed as compared to _build_matrix.

        Also, we have 0-based indexing here, whereas the formulae in the wiki entry
        are 1-based.
        """

        if not self.symbolic:
            offsets = np.array(offsets)

        n = len(offsets)
        k = column + 1
        inv_vandermonde_column = []
        if k == n:
            # If the number of offsets matches the derivative order + 1, there is a special
            # case, compare the lower part of the bracket in the equation in proofwiki.
            for j in range(n):
                denom = self.prod(self.minus(offsets[j], offsets[:j])) * self.prod(
                    self.minus(offsets[j], offsets[j + 1 :])
                )
                inv_vandermonde_column.append(self.frac(1, denom))
        else:
            # This is the "regular" part of the bracket. First compute the sign that is the
            # same for all entries in the column that we compute
            sign = (-1) ** (n - k)
            for j in range(n):
                # All indices except j
                range_wo_j = list(range(j)) + list(range(j + 1, n))
                # Get all combinations of n-k indices that are ascending and do not contain j
                index_set = combinations(range_wo_j, r=n - k)
                enumerator = sum(
                    self.prod(self.take(offsets, list(m))) for m in index_set
                )
                denominator = self.prod(
                    self.minus(offsets[j], self.take(offsets, range_wo_j))
                )
                inv_vandermonde_column.append(sign * self.frac(enumerator, denominator))

        fact = math.factorial(column)

        result = [val * fact for val in inv_vandermonde_column]
        if self.symbolic:
            return result

        return np.array(result)


class CoefficientCalculator:
    def __init__(self, deriv, offsets, alphas, solver):
        self.deriv = deriv
        self.offsets = offsets
        self.alphas = alphas
        self.solver = solver
        self.sol = None
        self.acc = None

    def solve(self):
        coefs = self.solver.solve(self.deriv, self.offsets, self.alphas)
        self.sol = {off: coef for off, coef in zip(self.offsets, coefs)}
        self.acc = self.solver.acc
        return self.sol


class Solver:
    atol = 1.0e-6
    exact = False  # whether the coefficients are exact numbers and not floats

    def __init__(self, wrapper=None):
        self.wrapper = wrapper or NumericMatrixWrapper()
        self.acc = None

    def solve(self, deriv, offsets, alphas):
        sol = _solve_exactly(deriv, offsets, alphas)
        self.acc = self.calc_accuracy(deriv, offsets, sol, alphas)
        return sol

    def rhs(self, deriv, offsets, alphas):

        b = [0 for _ in offsets]
        for j in range(deriv, len(offsets)):
            b[j] = self.wrapper.frac(
                math.factorial(j), math.factorial(j - deriv)
            ) * sum(r ** (j - deriv) * alphas[r] for r in alphas)

        return self.wrapper(b)

    def lhs(self, deriv, offsets):
        return self.wrapper(vandermonde_matrix(offsets))

    def calc_accuracy(self, deriv, offsets, coefs, alphas):
        n_plus_s = deriv + 1
        max_n = 999

        while True:
            # b is the Taylor coefficient of the truncation error at this order;
            # compare it relative to the size of the terms that cancel in it, since
            # high-order schemes have genuinely small but non-zero error terms.
            b = 0
            scale = 0
            fac = self._inverse_factorial(n_plus_s)
            for o, coef in zip(offsets, coefs):
                term = coef * o**n_plus_s * fac
                b += term
                scale += abs(term)

            s = n_plus_s - deriv
            fac = self._inverse_factorial(s)
            for o, alpha in alphas.items():
                term = alpha * fac * o**s
                b -= term
                scale += abs(term)

            if abs(b) > self.atol * scale:
                break

            n_plus_s += 1
            if n_plus_s > max_n:
                raise Exception("Cannot compute accuracy.")

        return round(n_plus_s - deriv)

    def _inverse_factorial(self, n):
        if self.exact:
            # a float would turn the exact coefficients into floats, whose
            # rounding errors look like a truncation error
            return _sympy().Rational(1, math.factorial(n))
        return 1 / math.factorial(n)


def _solve_exactly(deriv, offsets, alphas):
    """Solves the equation system for the finite difference coefficients in
    rational arithmetic and returns the coefficients as floats.

    The matrix of the system is a Vandermonde matrix, which is extremely
    ill-conditioned for wide one-sided stencils: its condition number exceeds
    1e16 from about 13 points on, so that floating point elimination loses all
    digits. Rational arithmetic is exact for the given offsets and alphas.
    """
    nodes = tuple(_to_fraction(off) for off in offsets)
    weights = tuple((_to_fraction(r), _to_fraction(a)) for r, a in alphas.items())
    return np.array(_solve_exactly_cached(deriv, nodes, weights))


@lru_cache(maxsize=1024)
def _solve_exactly_cached(deriv, nodes, weights):
    n = len(nodes)
    if len(set(nodes)) < n:
        raise np.linalg.LinAlgError("Singular matrix")

    b = [Fraction(0)] * n
    for j in range(deriv, n):
        b[j] = (math.factorial(j) // math.factorial(j - deriv)) * sum(
            r ** (j - deriv) * alpha for r, alpha in weights
        )

    # Bjoerck-Pereyra algorithm for the system sum_j c_j x_j^i = b_i
    # (Golub, Van Loan: Matrix Computations, algorithm 4.6.2)
    for k in range(n - 1):
        for i in range(n - 1, k, -1):
            b[i] -= nodes[k] * b[i - 1]
    for k in range(n - 2, -1, -1):
        for i in range(k + 1, n):
            b[i] /= nodes[i] - nodes[i - k - 1]
        for i in range(k, n - 1):
            b[i] -= b[i + 1]

    return tuple(float(c) for c in b)


def _exact(value):
    """A float offset as a SymPy rational number, from its decimal
    representation (1.5 -> 3/2, 0.1 -> 1/10)."""
    if isinstance(value, (float, np.floating)):
        return _sympy().Rational(repr(float(value)))
    return value


def _to_fraction(value):
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    return Fraction(float(value))


class SymbolicSolver(Solver):
    atol = 0
    exact = True

    def __init__(self):
        super().__init__(SymbolicMatrixWrapper())

    def solve(self, deriv, offsets, alphas):
        sol = _sympy().linsolve(
            (self.lhs(deriv, offsets), self.rhs(deriv, offsets, alphas))
        )
        sol = list(tuple(sol)[0])
        self.acc = self.calc_accuracy(deriv, offsets, sol, alphas)
        return sol


class AnalyticSolver(Solver):
    symbolic = False

    def solve(self, deriv, offsets, alphas):
        sol = InverseVandermondeColumn(symbolic=self.symbolic).compute(deriv, offsets)
        self.acc = self.calc_accuracy(deriv, offsets, sol, alphas)
        return sol


class SymbolicAnalyticSolver(AnalyticSolver):
    symbolic = True
    atol = 0
    exact = True


class SymbolicMatrixWrapper:
    def __call__(self, arr):
        return _sympy().Matrix(arr)

    def frac(self, num, denom):
        return _sympy().Rational(num, denom)


class NumericMatrixWrapper:
    def __call__(self, arr):
        return np.array(arr, dtype=np.float64)

    def frac(self, num, denom):
        return num / denom
