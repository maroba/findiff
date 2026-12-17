"""Finite differences on staggered grids.

A staggered grid has two sets of points along an axis: the *nodes*, given by
the grid spacing or the coordinates of the axis, and the *midpoints* halfway
between neighboring nodes. The operators in this module take values on one
set of points and return derivatives (or interpolated values) on the other.

Along a non-periodic axis with N nodes there are N - 1 midpoints; along a
periodic axis there are as many midpoints as nodes, the last one between the
last node and the first node of the next period.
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

LOCATIONS = ("midpoints", "nodes")


def check_location(to):
    """Checks the `to` argument of a staggered operator."""
    if to is not None and to not in LOCATIONS:
        raise ValueError(
            "`to` must be 'midpoints' or 'nodes' (or None for derivatives on "
            "the grid points themselves), got %r." % (to,)
        )


def stencil_sizes(deriv, acc):
    """The number of points of a stencil for a derivative of order `deriv`
    with accuracy order `acc`.

    Returns the sizes of a stencil that is symmetric about the point where
    the derivative is taken, and of any other stencil. A symmetric stencil
    with an even number of points (as on a staggered grid) gains one order
    for odd derivatives.
    """
    return acc + deriv - deriv % 2, acc + deriv


def num_targets(n_in, to, periodic):
    """The number of points along the axis after the operator was applied."""
    if periodic:
        return n_in
    return n_in - 1 if to == "midpoints" else n_in + 1


def num_sources(n_out, to, periodic):
    """The inverse of `num_targets`."""
    if periodic:
        return n_out
    return n_out + 1 if to == "midpoints" else n_out - 1


class StaggeredDifferentiator:
    """Applies a derivative of order `order` (0 for interpolation) that maps
    values on the nodes of an axis to its midpoints or vice versa."""

    def __init__(self, axis, order, grid_axis, acc, to):
        if grid_axis is None:
            raise TypeError(
                "No grid has been set for this derivative. Pass the grid spacing "
                "or the coordinates when creating the operator, or call set_grid."
            )
        if (
            isinstance(acc, bool)
            or not isinstance(acc, numbers.Integral)
            or acc <= 0
            or acc % 2
        ):
            raise ValueError("Accuracy order acc must be a positive even integer.")
        check_location(to)
        self.axis = axis
        self.order = order
        self.acc = acc
        self.to = to
        self.grid_axis = grid_axis
        self.periodic = grid_axis.periodic
        if isinstance(grid_axis, NonEquidistantAxis):
            if self.periodic:
                raise NotImplementedError(
                    "Periodic nonuniform axes not yet implemented"
                )
            self.coords = np.asarray(grid_axis.coords, dtype=float)
        elif isinstance(grid_axis, EquidistantAxis):
            self.coords = None
        else:
            raise TypeError("Unknown axis type.")
        self._cache = {}

    def _check_axis(self, ndim):
        if self.axis >= ndim:
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d dimension%s."
                % (self.axis, ndim, "" if ndim == 1 else "s")
            )

    def output_length(self, n_in):
        return num_targets(n_in, self.to, self.periodic)

    def _positions(self, n_in):
        """The positions of the input and the output points along the axis.

        On an equidistant axis, the positions are in units of the spacing
        and exact fractions (nodes at integers, midpoints at half integers).
        """
        if self.coords is not None:
            nodes = self.coords
            expected = len(nodes) if self.to == "midpoints" else len(nodes) - 1
            if n_in != expected:
                where = "nodes" if self.to == "midpoints" else "midpoints"
                raise ValueError(
                    "The array has %d points along axis %d, but the axis has %d "
                    "%s." % (n_in, self.axis, expected, where)
                )
            midpoints = 0.5 * (nodes[:-1] + nodes[1:])
        else:
            if self.to == "midpoints":
                n_nodes = n_in
            else:
                n_nodes = num_targets(n_in, "nodes", self.periodic)
            nodes = [Fraction(i) for i in range(n_nodes)]
            n_mid = n_nodes if self.periodic else n_nodes - 1
            midpoints = [Fraction(2 * i + 1, 2) for i in range(n_mid)]
        if self.to == "midpoints":
            return nodes, midpoints
        return midpoints, nodes

    def _rows(self, n_in):
        """The source indices and the weights for each output point.

        Returns two arrays of shape (n_out, n): row i of the result is the sum
        of weights[i, k] * f[indices[i, k]] over k. Rows near a boundary have
        trailing zero weights if their stencil is shorter.
        """
        if n_in in self._cache:
            return self._cache[n_in]
        n_center, n_side = stencil_sizes(self.order, self.acc)
        if n_in < n_side and not (self.periodic and n_in >= n_center):
            raise _grid_size_error(self.axis, n_in, self.order, self.acc, n_side)
        src, tgt = self._positions(n_in)
        uniform = self.coords is None
        period = n_in if self.periodic else None
        src_float = np.asarray([float(s) for s in src])
        rows = []
        for t in tgt:
            idx, pos = _window(src, src_float, t, n_center, period)
            if idx is None or not _is_symmetric(pos, t):
                idx, pos = _window(src, src_float, t, n_side, period)
            if uniform:
                offsets = tuple(p - t for p in pos)
                weights = _uniform_weights(self.order, offsets)
            else:
                weights = _nonuniform_weights(self.order, np.asarray(pos) - t)
            rows.append((idx, weights))
        width = max(len(idx) for idx, _ in rows)
        indices = np.zeros((len(rows), width), dtype=np.intp)
        weights = np.zeros((len(rows), width))
        for i, (idx, w) in enumerate(rows):
            indices[i, : len(idx)] = idx
            indices[i, len(idx) :] = idx[-1]
            weights[i, : len(w)] = w
        if uniform:
            weights /= self.grid_axis.spacing**self.order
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
        indices, weights = self._rows(f.shape[self.axis])
        shape = [1] * f.ndim
        shape[self.axis] = len(indices)
        result = 0
        for k in range(indices.shape[1]):
            w = weights[:, k]
            if not np.any(w):
                continue
            values = xp.take(f, xp.asarray(indices[:, k]), axis=self.axis)
            result = result + xp.asarray(w.reshape(shape)) * values
        if np.ndim(result) == 0:
            result = xp.zeros(self.output_shape(f.shape), dtype=float)
        return result

    def output_shape(self, shape):
        shape = list(shape)
        self._check_axis(len(shape))
        shape[self.axis] = self.output_length(shape[self.axis])
        return tuple(shape)

    def matrix_1d(self, n_in):
        indices, weights = self._rows(n_in)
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
        before = int(np.prod(shape[: self.axis]))
        after = int(np.prod(shape[self.axis + 1 :]))
        mat = self.matrix_1d(shape[self.axis])
        return sparse.csr_matrix(
            sparse.kron(
                sparse.kron(sparse.identity(before), mat), sparse.identity(after)
            )
        )


def _grid_size_error(axis, npts, order, acc, required):
    from findiff.findiff import GridSizeError

    what = "interpolation" if order == 0 else "derivative of order %d" % order
    return GridSizeError(
        "The array has only %d points along axis %d, but the %s with accuracy "
        "order %d on a staggered grid needs at least %d. Use more grid points "
        "or a lower accuracy order." % (npts, axis, what, acc, required)
    )


def _window(src, src_float, t, n, period):
    """The indices and positions of the n source points around position t.

    The window is centered about t as well as possible. Along a non-periodic
    axis it is shifted to fit into the grid; along a periodic axis it wraps
    around (positions beyond the grid are shifted by the period).
    """
    n_src = len(src)
    # index of the first source point to the right of t
    right = int(np.searchsorted(src_float, float(t)))
    if right < n_src and src[right] == t:
        start = right - (n - 1) // 2
    else:
        start = right - n // 2
    if period is None:
        if n > n_src:
            return None, None
        start = min(max(start, 0), n_src - n)
        idx = list(range(start, start + n))
        return idx, [src[i] for i in idx]
    if n > n_src:
        return None, None
    idx, pos = [], []
    for i in range(start, start + n):
        shift, j = divmod(i, n_src)
        idx.append(j)
        pos.append(src[j] + shift * period)
    return idx, pos


def _is_symmetric(pos, t):
    """Whether the positions are symmetric about t."""
    if pos is None:
        return False
    pos = [float(p) for p in pos]
    width = pos[-1] - pos[0]
    return all(
        abs(a + b - 2 * float(t)) <= 1.0e-10 * width for a, b in zip(pos, pos[::-1])
    )


@lru_cache(maxsize=256)
def _uniform_weights(deriv, offsets):
    """Exact weights for offsets in units of the grid spacing."""
    weights = _solve_exactly_cached(deriv, offsets, ((Fraction(0), Fraction(1)),))
    return np.array(weights)


def _nonuniform_weights(deriv, offsets):
    """Weights for the given (float) offsets of the source points."""
    scale = np.max(np.abs(offsets))
    x = offsets / scale
    n = len(x)
    matrix = np.vander(x, n, increasing=True).T
    rhs = np.zeros(n)
    rhs[deriv] = math.factorial(deriv)
    return np.linalg.solve(matrix, rhs) / scale**deriv
