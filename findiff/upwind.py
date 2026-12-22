"""Upwind finite differences.

An upwind stencil for the first derivative takes more points from the side
the flow comes from (upstream) than from the other side: one more for odd
orders, two more for even ones. For a velocity c > 0 and order p, it uses
the points i - p//2 - 1, ..., i + (p - 1)//2:

- order 1: f_i - f_{i-1}
- order 2: 3 f_i - 4 f_{i-1} + f_{i-2}, divided by 2
- order 3: 2 f_{i+1} + 3 f_i - 6 f_{i-1} + f_{i-2}, divided by 6

For c < 0 the stencils are mirrored. Upwind stencils damp short waves,
which keeps explicit time steps of advection problems stable.
"""

from __future__ import annotations

import numbers
from fractions import Fraction

import numpy as np
from scipy import sparse

from findiff.backend import get_namespace, is_array
from findiff.rowwise import (
    RowDifferentiator,
    axis_period,
    check_acc,
    check_grid_axis,
    check_num_coords,
    grid_size_error,
    weights_for,
    window,
)


def _is_real_scalar(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating, numbers.Real)
    )


def check_velocity(upwind):
    """Checks the `upwind` argument: a number or an array of velocities."""
    if upwind is None:
        return
    if _is_real_scalar(upwind):
        try:
            finite = bool(np.isfinite(upwind))
        except TypeError:
            finite = bool(np.isfinite(float(upwind)))
        if not finite:
            raise ValueError("`upwind` must be finite, got %r." % (upwind,))
        return
    if not is_array(upwind) or isinstance(upwind, np.generic):
        raise TypeError(
            "`upwind` must be a number or an array: the velocity (or its "
            "sign) that decides the side of the stencil, got %r." % (upwind,)
        )
    velocity = np.asarray(upwind)
    if velocity.dtype.kind not in "iuf":
        raise TypeError(
            "`upwind` must be a number or an array: the velocity (or its "
            "sign) that decides the side of the stencil, got %r." % (upwind,)
        )
    if not np.all(np.isfinite(velocity)):
        raise ValueError("`upwind` must be finite, got %r." % (upwind,))


class _BiasedDifferentiator(RowDifferentiator):
    """The first derivative with stencils biased to one side: `side` is +1
    for stencils that reach further to the left (for positive velocities),
    -1 for the mirror image."""

    def __init__(self, axis, grid_axis, acc, side):
        super().__init__(axis)
        self.coords = check_grid_axis(grid_axis)
        self.grid_axis = grid_axis
        self.acc = acc
        self.side = side
        self.periodic = grid_axis.periodic

    def _build_rows(self, n_in):
        n = self.acc + 1
        if n_in < n:
            raise grid_size_error(self.axis, n_in, 1, self.acc, n, " (upwind)")
        if self.coords is not None:
            check_num_coords(self.coords, n_in, self.axis)
            src = list(self.coords)
            spacing = None
        else:
            src = [Fraction(i) for i in range(n_in)]
            spacing = self.grid_axis.spacing
        # the centered window of n points about a grid point starts at
        # i - (n - 1) // 2; move it one point upstream where it is centered
        if self.side > 0:
            shift = -1
        else:
            shift = 0 if self.acc % 2 else 1
        src_float = np.asarray([float(s) for s in src])
        period = axis_period(self.grid_axis, n_in)
        rows = []
        for t in src:
            idx, pos = window(src, src_float, t, n, period, shift)
            rows.append((idx, weights_for(1, pos, t, spacing)))
        return rows


class UpwindDifferentiator:
    """The first derivative with upwind stencils of order `acc`, chosen at
    each point by the sign of the velocity `upwind` (a number or an array
    that broadcasts to the shape of the arrays)."""

    def __init__(self, axis, grid_axis, acc, upwind):
        check_acc(acc, even=False)
        check_velocity(upwind)
        self.axis = axis
        self.acc = acc
        self.upwind = upwind
        self.positive = _BiasedDifferentiator(axis, grid_axis, acc, +1)
        self.negative = _BiasedDifferentiator(axis, grid_axis, acc, -1)

    def _mask(self, shape):
        """True where the velocity is not negative, broadcast to `shape`."""
        velocity = np.asarray(self.upwind)
        try:
            return np.broadcast_to(velocity >= 0, shape)
        except ValueError:
            raise ValueError(
                "The velocity array of shape %r does not fit the grid shape %r."
                % (velocity.shape, tuple(shape))
            ) from None

    def _scalar_side(self):
        return self.positive if self.upwind >= 0 else self.negative

    def __call__(self, f):
        if _is_real_scalar(self.upwind):
            return self._scalar_side()(f)
        if not hasattr(f, "shape"):
            raise ValueError(
                "Diff objects can only be applied to arrays or evaluated(!) "
                "functions returning arrays"
            )
        xp = get_namespace(f)
        mask = self._mask(f.shape)
        return xp.where(xp.asarray(mask), self.positive(f), self.negative(f))

    def matrix(self, shape):
        if _is_real_scalar(self.upwind):
            return self._scalar_side().matrix(shape)
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        mask = self._mask(shape).reshape(-1).astype(float)
        return sparse.csr_matrix(
            sparse.diags(mask) @ self.positive.matrix(shape)
            + sparse.diags(1 - mask) @ self.negative.matrix(shape)
        )
