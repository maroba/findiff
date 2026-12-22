"""Differentiators that are given row by row.

Each output point along the axis has its own stencil: the indices of the
input points it uses and their weights. This covers staggered grids, upwind
stencils and other operators whose stencils vary from point to point. The
operators apply the stencils along one axis of arrays of any dimension and
build their (possibly rectangular) sparse matrices.
"""

from __future__ import annotations

import math
import numbers
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy import sparse

from findiff.backend import get_namespace
from findiff.coefs import _solve_exactly_cached
from findiff.grids import EquidistantAxis, NonEquidistantAxis


def check_acc(acc, even=True):
    """Checks an accuracy order: a positive (even) integer."""
    if (
        isinstance(acc, bool)
        or not isinstance(acc, numbers.Integral)
        or acc <= 0
        or (even and acc % 2)
    ):
        what = "positive even integer" if even else "positive integer"
        raise ValueError("Accuracy order acc must be a %s." % what)


def check_grid_axis(grid_axis):
    """Returns the coordinates of a non-uniform axis, or None for a uniform
    one."""
    if grid_axis is None:
        raise TypeError(
            "No grid has been set for this derivative. Pass the grid spacing "
            "or the coordinates when creating the operator, or call set_grid."
        )
    if isinstance(grid_axis, NonEquidistantAxis):
        return np.asarray(grid_axis.coords, dtype=float)
    if isinstance(grid_axis, EquidistantAxis):
        return None
    raise TypeError("Unknown axis type.")


def axis_period(grid_axis, n_in):
    """The period of a periodic axis in the units of the positions: the
    number of points on an equidistant axis (positions in units of the
    spacing), the period of the coordinates on a non-uniform one. None for
    a non-periodic axis."""
    if not grid_axis.periodic:
        return None
    if isinstance(grid_axis, NonEquidistantAxis):
        return grid_axis.period
    return n_in


def check_num_coords(coords, n_in, axis):
    """Checks that an array fits to the coordinates of a non-uniform axis."""
    if n_in != len(coords):
        raise ValueError(
            "The array has %d points along axis %d, but the coordinates of that "
            "axis have %d." % (n_in, axis, len(coords))
        )


class RowDifferentiator:
    """Base class: subclasses implement `_build_rows(n_in)`, which returns a
    list with the indices of the input points and the weights for each
    output point, and `output_length(n_in)`."""

    def __init__(self, axis):
        self.axis = axis
        self._cache = {}

    def _check_axis(self, ndim):
        if self.axis >= ndim:
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d dimension%s."
                % (self.axis, ndim, "" if ndim == 1 else "s")
            )

    def output_length(self, n_in):
        return n_in

    def rows(self, n_in):
        """The indices and the weights for each output point.

        Returns two arrays of shape (n_out, width): output point i is the sum
        of weights[i, k] * f[indices[i, k]] over k. Shorter stencils are
        padded with zero weights.
        """
        if n_in in self._cache:
            return self._cache[n_in]
        rows = self._build_rows(n_in)
        width = max(len(idx) for idx, _ in rows)
        indices = np.zeros((len(rows), width), dtype=np.intp)
        weights = np.zeros((len(rows), width))
        for i, (idx, w) in enumerate(rows):
            indices[i, : len(idx)] = idx
            indices[i, len(idx) :] = idx[-1]
            weights[i, : len(w)] = w
        if len(self._cache) >= 8:
            self._cache.clear()
        self._cache[n_in] = indices, weights
        return indices, weights

    def __call__(self, f):
        if not hasattr(f, "shape"):
            raise ValueError(
                "Diff objects can only be applied to arrays or evaluated(!) "
                "functions returning arrays"
            )
        self._check_axis(f.ndim)
        if np.issubdtype(f.dtype, np.integer) or f.dtype == bool:
            f = f.astype(np.float64)
        xp = get_namespace(f)
        indices, weights = self.rows(f.shape[self.axis])
        shape = [1] * f.ndim
        shape[self.axis] = len(indices)
        result = 0
        for k in range(indices.shape[1]):
            values = xp.take(f, xp.asarray(indices[:, k]), axis=self.axis)
            result = result + xp.asarray(weights[:, k].reshape(shape)) * values
        return result

    def output_shape(self, shape):
        shape = list(shape)
        self._check_axis(len(shape))
        shape[self.axis] = self.output_length(shape[self.axis])
        return tuple(shape)

    def matrix_1d(self, n_in):
        indices, weights = self.rows(n_in)
        rows = np.repeat(np.arange(len(indices)), indices.shape[1])
        mat = sparse.coo_matrix(
            (weights.ravel(), (rows, indices.ravel())),
            shape=(len(indices), n_in),
        )
        mat = sparse.csr_matrix(mat)
        mat.eliminate_zeros()
        return mat

    def matrix(self, shape):
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check_axis(len(shape))
        return kron_along_axis(self.matrix_1d(shape[self.axis]), shape, self.axis)


def kron_along_axis(mat, shape, axis):
    """The matrix that applies the 1D matrix `mat` along `axis` of arrays of
    the given shape (flattened in C order)."""
    before = int(np.prod(shape[:axis]))
    after = int(np.prod(shape[axis + 1 :]))
    return sparse.csr_matrix(
        sparse.kron(sparse.kron(sparse.identity(before), mat), sparse.identity(after))
    )


def grid_size_error(axis, npts, order, acc, required, where=""):
    from findiff.findiff import GridSizeError

    what = "interpolation" if order == 0 else "derivative of order %d" % order
    return GridSizeError(
        "The array has only %d points along axis %d, but the %s with accuracy "
        "order %d%s needs at least %d. Use more grid points or a lower accuracy "
        "order." % (npts, axis, what, acc, where, required)
    )


def window(src, src_float, t, n, period, shift=0):
    """The indices and positions of the n source points around position t.

    The window is centered about t as well as possible and then moved by
    `shift` points (negative: to the left). Along a non-periodic axis it is
    moved to fit into the grid; along a periodic axis it wraps around
    (positions beyond the grid are shifted by the period).
    """
    n_src = len(src)
    decreasing = n_src > 1 and src_float[0] > src_float[-1]
    if decreasing:
        # count the points from the other end, where they increase
        src_float = src_float[::-1]
    # index of the first source point at or to the right of t
    right = int(np.searchsorted(src_float, float(t)))
    if right < n_src and src_float[right] == float(t):
        start = right - (n - 1) // 2
    else:
        start = right - n // 2
    start += shift
    if period is None:
        start = min(max(start, 0), n_src - n)
        idx = list(range(start, start + n))
        if decreasing:
            idx = [n_src - 1 - i for i in idx]
        return idx, [src[i] for i in idx]
    idx, pos = [], []
    for i in range(start, start + n):
        wrap, j = divmod(i, n_src)
        idx.append(j)
        pos.append(src[j] + wrap * period)
    return idx, pos


def is_symmetric(pos, t):
    """Whether the positions are symmetric about t."""
    pos = [float(p) for p in pos]
    width = pos[-1] - pos[0]
    return all(
        abs(a + b - 2 * float(t)) <= 1.0e-10 * width for a, b in zip(pos, pos[::-1])
    )


def weights_for(deriv, pos, t, spacing=None):
    """The weights of the derivative of order `deriv` at t from the values at
    the positions `pos`. With `spacing`, the positions are exact fractions
    in units of the spacing (equidistant grids)."""
    if spacing is not None:
        offsets = tuple(Fraction(p) - Fraction(t) for p in pos)
        return uniform_weights(deriv, offsets) / spacing**deriv
    return nonuniform_weights(deriv, np.asarray(pos, dtype=float) - float(t))


@lru_cache(maxsize=256)
def uniform_weights(deriv, offsets):
    """Exact weights for offsets in units of the grid spacing."""
    weights = _solve_exactly_cached(deriv, offsets, ((Fraction(0), Fraction(1)),))
    return np.array(weights)


def nonuniform_weights(deriv, offsets):
    """Weights for the given (float) offsets of the source points."""
    scale = np.max(np.abs(offsets))
    x = offsets / scale
    n = len(x)
    matrix = np.vander(x, n, increasing=True).T
    rhs = np.zeros(n)
    rhs[deriv] = math.factorial(deriv)
    return np.linalg.solve(matrix, rhs) / scale**deriv
