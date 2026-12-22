from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np

from .utils import to_index_tuple, to_long_index

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class StencilSet:
    """
    Represent the finite difference stencil for a given differential operator.
    """

    def __init__(self, diff_op, shape, old_stl=None):
        """
        Constructor for StencilSet objects.

        :param diff_op: Expression
            The differential operator, e.g. a :class:`~findiff.Diff`.

        :param shape: tuple of ints
            Shape of the grid on which the stencil should be applied.

        On a staggered grid (operators with ``to``), the result lies on other
        points than the input: the offsets of the stencils are counted from
        the point of the result and are half-integers along the staggered
        axis, e.g. ``(-0.5,)`` and ``(0.5,)`` for the first derivative at the
        midpoints.
        """

        if isinstance(shape, numbers.Integral):
            shape = (shape,)
        self.shape = tuple(int(n) for n in shape)
        self.diff_op = diff_op
        self.output_shape = tuple(diff_op.output_shape(self.shape))
        self._shift = tuple(diff_op._output_shift(self.shape))
        self.char_pts = self._det_characteristic_points()

        self.data = {}

        self._create_stencil()

    def __str__(self):
        return str(self.data)

    def __repr__(self):
        return str(self.data)

    def apply(self, u: ArrayLike, idx0: int | Sequence[int]) -> Any:
        """Applies the stencil to a point in an equidistant grid.

        :param u: ndarray
            An array with the function to differentiate.

        :param idx0: int or tuple of ints
            The index of the grid point where to differentiate the function
            (on a staggered grid, the index of the point of the result).

        :return:
            The derivative at the given point.
        """

        if not hasattr(idx0, "__len__"):
            idx0 = (idx0,)
        if len(idx0) != len(self.shape):
            raise ValueError(
                "Index %r does not match the %d-dimensional grid."
                % (tuple(idx0), len(self.shape))
            )

        index = []
        for axis, i in enumerate(idx0):
            n = self.output_shape[axis]
            if not -n <= i < n:
                raise IndexError(
                    "Index %d is out of bounds for axis %d with size %d." % (i, axis, n)
                )
            index.append(int(i) % n)

        # The characteristic stencils in ``self.data`` only describe the
        # corners, edges and the interior. Points close to the boundary
        # have stencils of their own, so use the row of the operator matrix
        # that belongs to this very grid point.
        row = self._matrix[to_long_index(tuple(index), self.output_shape), :]
        return (row @ np.asarray(u).reshape(-1))[0]

    def apply_all(self, u: ArrayLike) -> np.ndarray:
        """Applies the stencil to all grid points.

        :param u: ndarray
            An array with the function to differentiate.

        :return:
            An array with the derivative (on a staggered grid, with the shape
            of the result, see :meth:`~findiff.Diff.output_shape`).
        """

        u = np.asarray(u)
        if tuple(self.shape) != u.shape:
            raise ValueError(
                "Array of shape %r does not match the grid shape %r of the stencil set."
                % (u.shape, tuple(self.shape))
            )

        return (self._matrix @ u.reshape(-1)).reshape(self.output_shape)

    def _create_stencil(self):

        matrix = self.diff_op.matrix(self.shape).tocsr()
        self._matrix = matrix

        for pt in self.char_pts:
            char_point_stencil = {}
            self.data[pt] = char_point_stencil

            index_tuple_for_char_pt = self._typical_index_tuple_for_char_point(pt)
            long_index_for_char_pt = to_long_index(
                index_tuple_for_char_pt, self.output_shape
            )

            row = matrix[long_index_for_char_pt, :]
            long_row_inds, long_col_inds = row.nonzero()

            for long_offset_ind in sorted(long_col_inds):
                col_index = to_index_tuple(long_offset_ind, self.shape)
                # Offsets from the point of the result; half-integers along
                # the axes where it lies between the points of the input.
                # Plain Python numbers print without NumPy type names.
                offset = tuple(
                    int(j) - i - shift if shift else int(j) - i
                    for j, i, shift in zip(
                        col_index, index_tuple_for_char_pt, self._shift
                    )
                )
                char_point_stencil[offset] = row[0, long_offset_ind].item()

    def _typical_index_tuple_for_char_point(self, pt):
        index_tuple_for_char_pt = []
        for axis, key in enumerate(pt):
            if key == "L":
                index_tuple_for_char_pt.append(0)
            elif key == "C":
                index_tuple_for_char_pt.append(self.output_shape[axis] // 2)
            else:
                index_tuple_for_char_pt.append(self.output_shape[axis] - 1)
        return tuple(index_tuple_for_char_pt)

    def _det_characteristic_points(self):
        shape = self.shape
        ndim = len(shape)
        typ = [("L", "C", "H")] * ndim
        return product(*typ)


class Stencil:
    r"""A finite difference stencil on user-defined grid points.

    The stencil approximates a linear combination of partial derivatives
    using the grid points at the given offsets around a point. The
    coefficients are determined from the Taylor expansion, so any set of
    offsets can be used as long as it can represent the derivatives.

    :param offsets: list of ints (1D) or list of tuples of ints
        The positions of the stencil points relative to the point of
        evaluation, in units of the grid spacing, e.g. ``[-1, 0, 1]`` or
        ``[(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]``.

    :param partials: dict
        The derivative to approximate. Each key is a tuple with the
        derivative order along each axis, each value is the weight of that
        term. ``{(2, 0): 1, (0, 2): 1}`` is the 2D Laplacian
        :math:`\partial_x^2 + \partial_y^2`, and ``{(1, 1): 2}`` is
        :math:`2\,\partial_x \partial_y`.

    :param spacings: float or list of floats
        The grid spacing, either one value for all axes or one value per
        axis. Default is 1.

    **Example**:

    >>> stencil = Stencil([-1, 0, 1], {(2,): 1}, spacings=0.1)
    >>> stencil.values      # doctest: +SKIP
    {(-1,): 100.0, (0,): -200.0, (1,): 100.0}
    >>> stencil.accuracy
    2

    Apply the stencil by calling it with the array and exactly one of the
    parameters *at* and *on*, see :meth:`__call__`.
    """

    def __init__(
        self,
        offsets: Sequence,
        partials: dict,
        spacings: float | Sequence[float] | None = None,
    ) -> None:

        self.partials = partials
        self.max_order = 100
        if not hasattr(offsets[0], "__len__"):
            ndims = 1
            self.offsets = [(off,) for off in offsets]
        else:
            ndims = len(offsets[0])
            self.offsets = offsets
        for off in self.offsets:
            if len(off) != ndims or any(o != int(o) for o in off):
                raise ValueError(
                    "The offsets of a stencil must be integers, the positions "
                    "of grid points relative to the point of evaluation, with "
                    "one entry per axis; got %r." % (tuple(off),)
                )

        if spacings is None:
            spacings = [1] * ndims
        elif not hasattr(spacings, "__len__"):
            spacings = [spacings] * ndims
        assert len(spacings) == ndims
        self.spacings = spacings
        self.ndims = ndims
        self.sol, self.sol_as_dict = self._make_stencil()

    def __call__(self, f: np.ndarray, at: Any = None, on: Any = None) -> Any:
        """Applies the stencil to an array.

        Exactly one of *at* and *on* must be given.

        :param f: ``numpy.ndarray``
            The array to apply the stencil to.

        :param at: int or tuple of ints
            Index of a single grid point. The result is the value at that
            point.

        :param on: slice, tuple of slices or boolean ``numpy.ndarray``
            Several grid points at once: either one slice per axis (without
            step), e.g. ``(slice(1, -1), slice(1, -1))`` for the interior of
            a 2D grid, or a boolean mask with the shape of *f*. The result
            is an array with the shape of *f* that holds the values at the
            selected points and zeros elsewhere.

        :return: a number (for *at*) or a ``numpy.ndarray`` (for *on*).

        :raises IndexError: if the stencil reaches outside of the grid at
            one of the selected points.
        """
        if (at is None) == (on is None):
            raise ValueError("Specify exactly one of the parameters *at* and *on*.")
        if at is not None:
            return self._apply_at_single_point(f, at)
        if isinstance(on, slice):
            on = (on,)
        if isinstance(on, (tuple, list)) and all(isinstance(sl, slice) for sl in on):
            return self._apply_on_multi_slice(f, tuple(on))
        return self._apply_on_mask(f, on)

    def __str__(self):
        return str(self.values)

    def __repr__(self):
        return str(self.values)

    def _apply_on_mask(self, f, mask):
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != f.shape:
            raise ValueError(
                "*on* must be a tuple of slices or a boolean mask with the shape "
                "%r of the array." % (f.shape,)
            )
        result = np.zeros_like(f, dtype=np.result_type(f, float))
        num_points = np.count_nonzero(mask)
        for offset, coeff in self.values.items():
            offset_mask = self._make_offset_mask(mask, offset)
            if np.count_nonzero(offset_mask) != num_points:
                raise IndexError("Cannot evaluate outside of grid.")
            result[mask] += coeff * f[offset_mask]
        return result

    def _apply_on_multi_slice(self, f, on):
        if len(on) != f.ndim:
            raise ValueError(
                "*on* needs one slice for each of the %d axes of the array." % f.ndim
            )
        result = np.zeros_like(f, dtype=np.result_type(f, float))
        base_mslice = [
            self._canonic_slice(sl, f.shape[axis]) for axis, sl in enumerate(on)
        ]
        for off, coeff in self.values.items():
            off_mslice = list(base_mslice)
            for axis, off_ in enumerate(off):
                start = base_mslice[axis].start + off_
                stop = base_mslice[axis].stop + off_
                if start < 0 or stop > f.shape[axis]:
                    raise IndexError("Cannot evaluate outside of grid.")
                off_mslice[axis] = slice(start, stop)
            result[tuple(base_mslice)] += coeff * f[tuple(off_mslice)]
        return result

    def _apply_at_single_point(self, f, at):
        result = 0.0
        at = np.atleast_1d(np.array(at))
        if len(at) != f.ndim:
            raise ValueError(
                "*at* needs one index for each of the %d axes of the array." % f.ndim
            )
        for off, coeff in self.values.items():
            off = np.array(off)
            eval_at = at + off
            if np.any(eval_at < 0) or not np.all(eval_at < f.shape):
                raise IndexError("Cannot evaluate outside of grid.")
            result += coeff * f[tuple(eval_at)]
        return result

    def _make_offset_mask(self, mask, offset):
        """Returns the mask shifted by the offset.

        Mask points whose shifted position is outside of the grid are dropped.
        """
        offset_mask = np.zeros_like(mask, dtype=bool)
        mslice_shifted = []
        mslice_base = []
        for off_ in offset:
            if off_ == 0:
                sl_shifted = slice(None, None)
                sl_base = slice(None, None)
            elif off_ > 0:
                sl_shifted = slice(off_, None)
                sl_base = slice(None, -off_)
            else:
                sl_shifted = slice(None, off_)
                sl_base = slice(-off_, None)
            mslice_shifted.append(sl_shifted)
            mslice_base.append(sl_base)
        offset_mask[tuple(mslice_shifted)] = mask[tuple(mslice_base)]
        return offset_mask

    def _canonic_slice(self, sl, length):
        if sl.step not in (None, 1):
            raise ValueError("Slices with a step are not supported.")
        start = sl.start
        if start is None:
            start = 0
        if start < 0:
            start = length + start
        stop = sl.stop
        if stop is None:
            stop = length
        if stop < 0:
            stop = length + stop
        return slice(start, stop)

    @property
    def values(self) -> dict:
        """The coefficients of the stencil as a dict ``{offset: coefficient}``."""
        return self.sol_as_dict

    @property
    def accuracy(self) -> int:
        """The accuracy order of the stencil."""
        return self._calc_accuracy()

    def _calc_accuracy(self):
        tol = 1.0e-6
        deriv_order = 0
        for pows in self.partials.keys():
            order = sum(pows)
            if order > deriv_order:
                deriv_order = order
        for order in range(deriv_order, deriv_order + 10):
            terms = self._multinomial_powers(order)
            for term in terms:
                # The weights carry the inverse powers of the spacings, so
                # the residual is compared with the size of its terms.
                products = np.array(self.sol) * np.array(self._system_matrix_row(term))
                if (
                    abs(np.sum(products)) > tol * np.sum(np.abs(products))
                    and term not in self.partials
                ):
                    return order - deriv_order

    def _make_stencil(self):
        for term in self.partials:
            if len(term) != self.ndims:
                raise ValueError(
                    "The derivative %r needs one order per axis of the "
                    "%d-dimensional offsets." % (tuple(term), self.ndims)
                )
        sys_matrix, taylor_terms = self._system_matrix()
        rhs = [self._wanted(term) for term in taylor_terms]

        self._check_representation(sys_matrix, taylor_terms, rhs)
        sol = np.linalg.solve(sys_matrix, rhs)
        assert len(sol) == len(self.offsets)
        # plain Python numbers print without NumPy type names
        return sol, {
            tuple(int(o) for o in off): coef.item()
            for off, coef in zip(self.offsets, sol)
            if coef != 0
        }

    def _wanted(self, term):
        """The right hand side of the equation for a term of the Taylor
        expansion: the weight of the derivative, or zero."""
        weight = self.partials.get(term, 0)
        if weight == 0:
            return 0
        multiplicity = np.prod([math.factorial(a) for a in term])
        vol = np.prod([self.spacings[j] ** term[j] for j in range(self.ndims)])
        return weight * multiplicity / vol

    def _check_representation(self, sys_matrix, taylor_terms, rhs):
        """Makes sure that the stencil is the wanted derivative.

        The equation system holds the linearly independent equations only.
        An equation that depends on them must be satisfied all the same:
        on the points -1, 0, 1, the third derivative has the equation of the
        first one, and cannot be told from it.
        """
        rhs = np.asarray(rhs, dtype=float)
        highest = max(sum(term) for term in self.partials)
        for order in range(highest + 1):
            for term in self._multinomial_powers(order):
                if term in taylor_terms:
                    continue
                # the equation of the term in terms of those of the system
                row = np.array(self._system_matrix_row(term), dtype=float)
                parts = np.linalg.solve(sys_matrix.T, row)
                parts[np.abs(parts) < 1.0e-8 * max(np.abs(parts).max(), 1)] = 0
                implied = parts @ rhs
                wanted = self._wanted(term)
                size = np.sum(np.abs(parts * rhs)) + abs(wanted)
                if abs(implied - wanted) > 1.0e-6 * size:
                    raise ValueError(
                        "The offsets %r cannot represent the derivative %r: "
                        "on these points, the equation of the derivative %r "
                        "follows from those of other derivatives and "
                        "contradicts them. Use more or other points."
                        % (
                            [tuple(off) for off in self.offsets],
                            self.partials,
                            tuple(term),
                        )
                    )

    def _system_matrix(self):
        rows = []
        used_taylor_terms = []
        # Orthonormal basis of the accepted rows. A new row is linearly
        # independent if it has a significant component orthogonal to it.
        basis = np.empty((len(self.offsets), len(self.offsets)))
        tol = len(self.offsets) * np.finfo(float).eps * 10
        for order in range(self.max_order):
            taylor_terms = self._multinomial_powers(order)
            for term in taylor_terms:
                row = self._system_matrix_row(term)
                v = np.array(row, dtype=float)
                norm = np.linalg.norm(v)
                accepted = basis[: len(rows)]
                # Orthogonalize twice for numerical stability.
                for _ in range(2):
                    v -= accepted.T @ (accepted @ v)
                residual = np.linalg.norm(v)
                if residual > tol * norm:
                    basis[len(rows)] = v / residual
                    rows.append(row)
                    used_taylor_terms.append(term)
                if len(rows) == len(self.offsets):
                    return np.array(rows, dtype=float), used_taylor_terms
        raise Exception("Not enough terms. Try to increase max_order.")

    def _system_matrix_row(self, powers):
        row = []
        for a in self.offsets:
            value = 1
            for i, power in enumerate(powers):
                value *= a[i] ** power
            row.append(value)
        return row

    def _multinomial_powers(self, the_sum):
        """Returns all tuples of a given dimension that add up to the_sum."""
        all_combs = list(product(range(the_sum + 1), repeat=self.ndims))
        return list(filter(lambda tpl: sum(tpl) == the_sum, all_combs))
