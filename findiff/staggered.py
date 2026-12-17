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

from fractions import Fraction

import numpy as np

from findiff.rowwise import (
    RowDifferentiator,
    axis_period,
    check_acc,
    check_grid_axis,
    grid_size_error,
    is_symmetric,
    weights_for,
    window,
)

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


class StaggeredDifferentiator(RowDifferentiator):
    """Applies a derivative of order `order` (0 for interpolation) that maps
    values on the nodes of an axis to its midpoints or vice versa."""

    def __init__(self, axis, order, grid_axis, acc, to):
        super().__init__(axis)
        self.coords = check_grid_axis(grid_axis)
        check_acc(acc)
        check_location(to)
        self.order = order
        self.acc = acc
        self.to = to
        self.grid_axis = grid_axis
        self.periodic = grid_axis.periodic

    def output_length(self, n_in):
        return num_targets(n_in, self.to, self.periodic)

    def _positions(self, n_in):
        """The positions of the input and the output points along the axis.

        On an equidistant axis, the positions are in units of the spacing
        and exact fractions (nodes at integers, midpoints at half integers).
        """
        if self.coords is not None:
            nodes = self.coords
            n_mid = len(nodes) if self.periodic else len(nodes) - 1
            expected = len(nodes) if self.to == "midpoints" else n_mid
            if n_in != expected:
                where = "nodes" if self.to == "midpoints" else "midpoints"
                raise ValueError(
                    "The array has %d points along axis %d, but the axis has %d "
                    "%s." % (n_in, self.axis, expected, where)
                )
            ends = np.append(nodes[1:], nodes[0] + (self.grid_axis.period or 0.0))
            midpoints = (0.5 * (nodes + ends))[:n_mid]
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

    def _build_rows(self, n_in):
        n_center, n_side = stencil_sizes(self.order, self.acc)
        if n_in < n_side and not (self.periodic and n_in >= n_center):
            raise grid_size_error(
                self.axis, n_in, self.order, self.acc, n_side, " on a staggered grid"
            )
        src, tgt = self._positions(n_in)
        spacing = None if self.coords is not None else self.grid_axis.spacing
        period = axis_period(self.grid_axis, len(src))
        src_float = np.asarray([float(s) for s in src])
        rows = []
        for t in tgt:
            idx, pos = window(src, src_float, t, n_center, period)
            if not is_symmetric(pos, t):
                idx, pos = window(src, src_float, t, n_side, period)
            rows.append((idx, weights_for(self.order, pos, t, spacing)))
        return rows
