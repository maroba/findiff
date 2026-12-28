"""Operators applied to xarray DataArrays and to dask arrays.

An operator applied to an ``xarray.DataArray`` finds the axis of each
``Diff("name")`` by the name of the dimension and its grid in the
coordinate of that dimension, and returns a DataArray with the same
dimensions and coordinates. An operator applied to a dask array (also inside
a DataArray) works chunk by chunk: each chunk is extended by the points its
stencils reach into the neighboring chunks, differentiated with NumPy and
trimmed again, so that the result equals the one for the whole array, also
at the borders between chunks, and nothing is computed before
``.compute()``. One-sided stencils are used only at the real boundaries.

Neither xarray nor dask is a dependency of findiff; this module imports
them only when such an array is passed.
"""

from __future__ import annotations

import copy
import numbers
from typing import Any

import numpy as np

from findiff.grids import EquidistantAxis, NonEquidistantAxis, make_axis


def is_labeled(f: Any) -> bool:
    """Whether `f` is an xarray DataArray or a dask array (checked without
    importing either package)."""
    module = type(f).__module__
    return module.startswith("xarray.") or module.startswith("dask.")


def apply(expr, f, args, kwargs):
    """Applies the operator `expr` to a DataArray or a dask array."""
    module = type(f).__module__
    if module.startswith("xarray."):
        import xarray

        if isinstance(f, xarray.Dataset):
            raise TypeError(
                "findiff operators apply to an xarray.DataArray, not to a "
                "Dataset; apply them to each of its variables."
            )
        if not isinstance(f, xarray.DataArray):
            raise TypeError(
                "findiff operators apply to an xarray.DataArray, got %s."
                % type(f).__name__
            )
        resolved = _resolve_names(expr, f)
        data = f.data
        if type(data).__module__.startswith("dask."):
            result = _apply_dask(resolved, data, args, kwargs)
        else:
            result = resolved(np.asarray(data), *args, **kwargs)
        return xarray.DataArray(result, dims=f.dims, coords=f.coords)
    _check_unnamed(expr)
    return _apply_dask(expr, f, args, kwargs)


# --- names of dimensions ------------------------------------------------------


def _leaves(expr):
    """The operators at the leaves of an expression tree."""
    children = getattr(expr, "children", [])
    if not children:
        yield expr
    for child in children:
        yield from _leaves(child)


def _rebuild(expr, replace):
    """A copy of the expression tree with each Diff leaf replaced by
    replace(leaf); the other leaves are shared."""
    from findiff.operators import Diff

    if isinstance(expr, Diff):
        return replace(expr)
    children = getattr(expr, "children", [])
    if not children:
        return expr
    new = copy.copy(expr)
    new.children = [_rebuild(child, replace) for child in children]
    return new


def _with_axis(diff, dim, axis):
    """A copy of the Diff for the axis index `dim` and the grid axis."""
    new = copy.copy(diff)
    new.__dict__.pop("_other_differentiators", None)
    new.__dict__.pop("_named", None)
    new.dim = dim
    new.set_axis(axis)
    return new


def _check_unnamed(expr):
    from findiff.operators import Diff

    for leaf in _leaves(expr):
        if isinstance(leaf, Diff) and isinstance(leaf.dim, str):
            raise TypeError(
                "Diff(%r) refers to a dimension by its name; apply it to an "
                "xarray.DataArray, or use the index of the axis." % (leaf.dim,)
            )


def _coordinate_grid(data_array, name, period=None):
    """The grid of a dimension from its coordinate: the spacing if it is
    uniform, else the coordinates. With a `period`, the coordinate also
    counts as non-uniform if the step from the last point to the first one
    of the next period differs from the others."""
    if name not in data_array.coords:
        raise ValueError(
            "The dimension %r has no coordinate; assign one, or pass the grid "
            "to Diff(%r, grid)." % (name, name)
        )
    coords = np.asarray(data_array.coords[name].values)
    if coords.dtype.kind not in "iuf":
        raise TypeError(
            "The coordinate of the dimension %r is not numeric (%s); pass the "
            "grid to Diff(%r, grid)." % (name, coords.dtype, name)
        )
    if (
        coords.dtype.kind in "iu"
        and coords.size
        and (int(coords.min()) < -(2**53) or int(coords.max()) > 2**53)
    ):
        # Derivatives depend on coordinate differences, not their origin.
        # For large integer coordinates (e.g. epoch nanoseconds), casting
        # before subtracting can round distinct coordinates to the same float.
        # Use Python integers to avoid overflow, including for uint64 grids.
        origin = int(coords[0])
        coords = np.array([int(value) - origin for value in coords], dtype=float)
    else:
        coords = coords.astype(float)
    if coords.size >= 2:
        steps = np.diff(coords)
        if steps[0] > 0 and np.allclose(steps, steps[0], rtol=1e-10, atol=0):
            spacing = float(np.mean(steps))
            if period is None:
                return spacing
            if (
                isinstance(period, numbers.Real)
                and not isinstance(period, bool)
                and np.isclose(period, coords.size * spacing, rtol=1e-9, atol=0)
            ):
                return spacing
    return coords


def _resolve_names(expr, data_array):
    """A copy of the expression in which each Diff("name") refers to the
    index of the dimension, with the grid from its coordinate unless the
    Diff has its own."""
    from findiff.interface import _cell_axis

    dims = list(data_array.dims)

    def replace(diff):
        named = getattr(diff, "_named", None)
        if named is None:
            return diff
        name = diff.dim
        if name not in dims:
            raise ValueError(
                "The DataArray has no dimension %r; its dimensions are %s."
                % (name, ", ".join(repr(d) for d in dims))
            )
        dim = dims.index(name)
        grid = named["grid"]
        periodic, period = named["periodic"], named["period"]
        if grid is None:
            grid = _coordinate_grid(data_array, name, period)
            if period is not None and np.ndim(grid) == 0:
                # a uniform coordinate that fills the period: the periodic
                # uniform grid, which has no use for the period
                periodic, period = True, None
        if named["location"] == "cells" and named["grid"] is not None:
            axis = _cell_axis(dim, grid, periodic, period)
        else:
            axis = make_axis(dim, grid, periodic, period)
            if named["location"] == "cells":
                # the coordinates are those of the cell centers
                axis.location = "cells"
                axis.faces = None
        return _with_axis(diff, dim, axis)

    return _rebuild(expr, replace)


# --- dask ---------------------------------------------------------------------


def _halo(diff, acc):
    """How far the interior stencil of the Diff reaches."""
    from findiff.coefs import coefficients

    order = diff.order
    if order == 0:
        return 1
    if diff.upwind is not None:
        return acc + 1
    if diff.optimized is not None:
        return max(diff.optimized // 2, 1)
    if isinstance(diff.axis, NonEquidistantAxis):
        # non-uniform stencils get no bonus from symmetry and take
        # order + acc points, one more for the centered ones of even
        # derivatives
        return (order + acc) // 2
    offsets = coefficients(order, acc=acc)["center"]["offsets"]
    return int(np.max(np.abs(offsets)))


def _depths(expr, ndim, acc):
    """For each axis, how many points of the neighbors a chunk needs."""
    from findiff.operators import Add, Diff, FieldOperator, Mul

    if isinstance(expr, Diff):
        depth = [0] * ndim
        if expr.scheme is not None:
            raise NotImplementedError(
                "Compact schemes couple all points of an axis and cannot be "
                "applied to a dask array chunk by chunk; compute the array "
                "first, or rechunk it to a single chunk along the axis and use "
                "dask's map_blocks."
            )
        if expr.to is not None:
            raise NotImplementedError(
                "Derivatives on staggered grids (`to`) cannot be applied to a "
                "dask array chunk by chunk."
            )
        if expr.upwind is not None and np.ndim(expr.upwind) > 0:
            raise NotImplementedError(
                "Upwind stencils with an array of velocities cannot be applied "
                "to a dask array chunk by chunk; pass a number."
            )
        if expr.axis is None:
            raise TypeError(
                "No grid has been set for this derivative. Pass the grid "
                "spacing or the coordinates when creating the Diff object."
            )
        dim = expr.dim + ndim if expr.dim < 0 else expr.dim
        if not 0 <= dim < ndim:
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d "
                "dimension%s." % (expr.dim, ndim, "" if ndim == 1 else "s")
            )
        depth[dim] = _halo(expr, expr.acc if acc is None else acc)
        return depth
    if isinstance(expr, Mul):
        left = _depths(expr.left, ndim, acc)
        right = _depths(expr.right, ndim, acc)
        return [a + b for a, b in zip(left, right)]
    if isinstance(expr, Add):
        left = _depths(expr.left, ndim, acc)
        right = _depths(expr.right, ndim, acc)
        return [max(a, b) for a, b in zip(left, right)]
    if isinstance(expr, FieldOperator):
        if np.ndim(expr.value) > 0:
            raise NotImplementedError(
                "Operators with array coefficients cannot be applied to a dask "
                "array chunk by chunk; use numbers as coefficients, or multiply "
                "by the coefficient array after differentiating."
            )
        return [0] * ndim
    raise NotImplementedError(
        "%s cannot be applied to a dask array chunk by chunk; compute the "
        "array first." % type(expr).__name__
    )


def _result_dtype(expr, dtype):
    """The dtype of the result for a NumPy array of the given dtype."""
    from findiff.operators import Add, Diff, FieldOperator, Mul

    if isinstance(expr, Diff):
        # single precision stays, integers become floating point numbers
        return dtype if dtype.kind in "fc" else np.dtype(float)
    if isinstance(expr, Mul):
        return _result_dtype(expr.left, _result_dtype(expr.right, dtype))
    if isinstance(expr, Add):
        return np.result_type(
            _result_dtype(expr.left, dtype), _result_dtype(expr.right, dtype)
        )
    if isinstance(expr, FieldOperator):
        # as NumPy combines the coefficient with an array of this dtype
        return (expr.value * np.empty(0, dtype=dtype)).dtype
    raise TypeError(  # pragma: no cover - _depths refuses other operators
        "Unsupported operator %s." % type(expr).__name__
    )


def _points(expr, ndim, acc):
    """For each axis, the number of points of the widest one-sided stencil,
    which the chunks at the boundary need."""
    from findiff.operators import Diff

    points = [0] * ndim
    for leaf in _leaves(expr):
        if isinstance(leaf, Diff):
            dim = leaf.dim + ndim if leaf.dim < 0 else leaf.dim
            width = leaf.order + (leaf.acc if acc is None else acc) + 1
            if leaf.optimized is not None:
                width = max(width, leaf.optimized)
            points[dim] = max(points[dim], width)
    return points


def _merge_small(chunks, minimum):
    """The chunks, with those smaller than `minimum` merged into a neighbor."""
    merged = []
    for size in chunks:
        if merged and merged[-1] < minimum:
            merged[-1] += size
        else:
            merged.append(size)
    if len(merged) > 1 and merged[-1] < minimum:
        last = merged.pop()
        merged[-1] += last
    return tuple(merged)


def _apply_dask(expr, x, args, kwargs):
    import dask.array as da

    if args or set(kwargs) - {"acc"}:
        raise TypeError("Only the keyword `acc` can be passed with a dask array.")
    acc = kwargs.get("acc")
    ndim = x.ndim
    depths = _depths(expr, ndim, acc)
    periodic = [False] * ndim
    for leaf in _leaves(expr):
        if getattr(leaf, "axis", None) is not None and leaf.axis.periodic:
            dim = leaf.dim + ndim if leaf.dim < 0 else leaf.dim
            periodic[dim] = True
    # chunks too small for the stencils are merged with their neighbors
    points = _points(expr, ndim, acc)
    chunks = tuple(
        _merge_small(c, max(d, p)) if d else c
        for c, d, p in zip(x.chunks, depths, points)
    )
    if chunks != x.chunks:
        x = x.rechunk(chunks)
    starts = [np.concatenate([[0], np.cumsum(c)]) for c in x.chunks]
    dtype = _result_dtype(expr, x.dtype)

    def block(values, block_info=None):
        location = block_info[0]["chunk-location"]

        def replace(diff):
            dim = diff.dim + ndim if diff.dim < 0 else diff.dim
            axis = diff.axis
            depth = depths[dim]
            i = location[dim]
            begin, end = starts[dim][i], starts[dim][i + 1]
            left = depth if (i > 0 or periodic[dim]) else 0
            right = depth if (i < len(starts[dim]) - 2 or periodic[dim]) else 0
            if isinstance(axis, NonEquidistantAxis):
                coords = np.asarray(axis.coords, dtype=float)
                index = np.arange(begin - left, end + right)
                n = coords.size
                shift = np.floor_divide(index, n) * (axis.period or 0.0)
                new_axis = NonEquidistantAxis(
                    dim, coords[index % n] + shift, periodic=False
                )
            elif isinstance(axis, EquidistantAxis):
                new_axis = EquidistantAxis(dim, axis.spacing, periodic=False)
            else:  # pragma: no cover - other axes are rejected before
                raise TypeError("Unsupported grid axis %r." % (axis,))
            for name in ("location", "faces"):
                if hasattr(axis, name):
                    setattr(new_axis, name, getattr(axis, name))
            new = _with_axis(diff, dim, new_axis)
            if (
                isinstance(axis, NonEquidistantAxis)
                and axis.periodic
                and diff.order > 0
                and diff.upwind is None
            ):
                # the stencils of the periodic axis, which differ from those
                # of a non-periodic one
                from findiff.findiff import _FinDiffNonUniformPeriodic

                if acc is not None:
                    new.acc = acc
                new._differentiator = _FinDiffNonUniformPeriodic(
                    new_axis, diff.order, new.acc
                )
            return new

        local = _rebuild(expr, replace)
        return np.asarray(local(values, **kwargs), dtype=dtype)

    depth = {axis: d for axis, d in enumerate(depths)}
    boundary = {
        axis: ("periodic" if periodic[axis] else "none") for axis in range(ndim)
    }
    return da.map_overlap(
        block,
        x,
        depth=depth,
        boundary=boundary,
        trim=True,
        dtype=dtype,
        meta=np.empty((0,) * ndim, dtype=dtype),
    )
