r"""Cell-centered grids and boundary conditions by ghost cells.

On a cell-centered grid, the values live at the centers of the cells, and the
boundary of the domain runs along the faces of the outer cells, half a cell
away from the nearest values. A boundary condition is imposed through
**ghost cells** outside the domain: their values are extrapolated from the
values inside and the condition on the face, so that the operator can use its
centered stencils in every cell. The equations stay in all cells; no row is
replaced, and the operator in conservative form of second order keeps its
conservation up to the boundary: the sum over the cells is the flux through
the boundary faces, up to rounding. For higher accuracy orders, the sum
equals the flux through the boundary up to the order h^2 of the midpoint
rule only.

.. versionadded:: 0.17.0
"""

from __future__ import annotations

import copy
import numbers
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from findiff.grids import NonEquidistantAxis
from findiff.operators import Add, Diff, Expression, FieldOperator, Mul, _as_shape

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["CellBoundaryConditions"]

_KINDS = ("dirichlet", "neumann")


class CellBoundaryConditions:
    r"""Boundary conditions on the faces of a cell-centered grid.

    The values of the solution live at the centers of the cells; a condition
    holds on a face of the domain, half a cell outside the outermost values.
    The conditions are imposed by ghost cells beyond the face, whose values
    are extrapolated with a polynomial through the values of the nearest
    cells and the condition, of a degree that keeps the accuracy order of
    the operator. Unlike :class:`~findiff.BoundaryConditions`, the equation
    holds in every cell.

    Use it with :class:`~findiff.PDE` like
    :class:`~findiff.BoundaryConditions`, or apply an operator with the
    conditions by :meth:`apply`.

    Parameters
    ----------
    shape : int or tuple of ints
        The number of cells along each axis.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import PDE, CellBoundaryConditions, Diff
    >>> n = 50
    >>> x = (np.arange(n) + 0.5) / n          # the cell centers on [0, 1]
    >>> bc = CellBoundaryConditions(n)
    >>> bc.dirichlet(0, 0, 0.0)               # u(0) = 0
    >>> bc.neumann(0, -1, 1.0)                # u'(1) = 1
    >>> u = PDE(Diff(0, 1 / n) ** 2, np.zeros(n), bc).solve()
    >>> bool(np.allclose(u, x))
    True

    .. versionadded:: 0.17.0
    """

    def __init__(self, shape: int | tuple[int, ...]) -> None:
        self.shape = _as_shape(shape)
        if any(n < 1 for n in self.shape):
            raise ValueError("The shape must have positive entries, got %r." % (shape,))
        self._conditions: dict[tuple[int, int], tuple[str, np.ndarray]] = {}

    def dirichlet(self, axis: int, side: int, value: ArrayLike) -> None:
        """Sets the value of the solution on a face of the domain.

        Parameters
        ----------
        axis : int
            The axis that the face is normal to.
        side : int
            0 for the face at the lower end of the axis, -1 for the one at
            the upper end.
        value : number or array
            The value on the face: a number, or an array with the shape of
            the grid without `axis` (one value per cell along the face).
        """
        self._set(axis, side, "dirichlet", value)

    def neumann(self, axis: int, side: int, value: ArrayLike) -> None:
        """Sets the derivative of the solution along `axis` on a face.

        The value is the derivative with respect to the coordinate of
        `axis`, :math:`\\partial u / \\partial x_k`, not the outward normal
        derivative: at the lower end, the outward derivative is its negative.

        Parameters
        ----------
        axis : int
            The axis that the face is normal to.
        side : int
            0 for the face at the lower end of the axis, -1 for the one at
            the upper end.
        value : number or array
            The derivative on the face: a number, or an array with the shape
            of the grid without `axis`.
        """
        self._set(axis, side, "neumann", value)

    def _set(self, axis, side, kind, value):
        ndim = len(self.shape)
        if (
            isinstance(axis, bool)
            or not isinstance(axis, numbers.Integral)
            or not -ndim <= axis < ndim
        ):
            raise ValueError(
                "The axis must be an integer between %d and %d, got %r."
                % (-ndim, ndim - 1, axis)
            )
        if isinstance(side, bool) or side not in (0, -1):
            raise ValueError(
                "The side must be 0 (the lower end of the axis) or -1 (the upper "
                "end), got %r." % (side,)
            )
        axis = int(axis) % ndim
        face_shape = self.shape[:axis] + self.shape[axis + 1 :]
        values = np.asarray(value)
        if values.dtype.kind not in "biufc":
            raise ValueError("The value must be a number or an array of numbers.")
        try:
            values = np.broadcast_to(values, face_shape)
        except ValueError:
            raise ValueError(
                "The value on a face normal to axis %d must be a number or an "
                "array of shape %r, got shape %r." % (axis, face_shape, values.shape)
            ) from None
        dtype = np.result_type(values.dtype, float)
        self._conditions[axis, int(side)] = (kind, np.array(values, dtype=dtype))

    def __repr__(self) -> str:
        parts = [
            "%s on axis %d at side %d" % (kind, axis, side)
            for (axis, side), (kind, _) in sorted(self._conditions.items())
        ]
        return "CellBoundaryConditions(%r%s)" % (
            self.shape,
            ": " + ", ".join(parts) if parts else "",
        )

    def apply(self, operator: Expression, f: ArrayLike) -> np.ndarray:
        """Applies the operator to the cell values `f` with the conditions.

        Equivalent to applying the operator to `f` extended by ghost cells
        that satisfy the conditions; the result is at the cell centers.
        """
        f = np.asarray(f)
        if f.shape != self.shape:
            raise ValueError(
                "The array has shape %r, but the grid has shape %r."
                % (f.shape, self.shape)
            )
        matrix, offset = self.matrix(operator)
        return (matrix @ f.reshape(-1) + offset).reshape(self.shape)

    def matrix(self, operator: Expression) -> tuple[sparse.csr_matrix, np.ndarray]:
        """The operator with the conditions as an affine map.

        Returns
        -------
        tuple
            ``(A, b)``, a sparse matrix and a vector, such that the operator
            applied with the conditions to the cell values ``u`` is
            ``A @ u.ravel() + b``. ``A`` holds the operator with the ghost
            cells eliminated, ``b`` the contribution of the boundary values.
        """
        from findiff.nonlinear import _is_linear_operator

        if not isinstance(operator, Expression):
            raise TypeError("Expected an operator (Expression), got %r." % (operator,))
        if not _is_linear_operator(operator):
            raise ValueError(
                "Cell boundary conditions need a linear operator, but %s is not one."
                % (operator,)
            )
        shape = self.shape
        ndim = len(shape)
        layers = _ghost_layers(operator, ndim)
        geometry = [_geometry(operator, k, shape[k], ndim) for k in range(ndim)]
        for (axis, _), _ in self._conditions.items():
            if geometry[axis] is None:
                raise ValueError(
                    "There is a condition on a face normal to axis %d, but the "
                    "operator has no derivative along that axis." % axis
                )
            if geometry[axis].periodic:
                raise ValueError(
                    "Axis %d is periodic and has no boundary; remove its "
                    "conditions." % axis
                )
        pads = [
            (
                layers[k] if (k, 0) in self._conditions else 0,
                layers[k] if (k, -1) in self._conditions else 0,
            )
            for k in range(ndim)
        ]
        extended_shape = tuple(n + lo + hi for n, (lo, hi) in zip(shape, pads))

        extension, offset = self._extension(shape, pads, extended_shape, geometry)
        extended = _extended_operator(operator, shape, pads, geometry)
        try:
            full = sparse.csr_matrix(extended.matrix(extended_shape))
        except ValueError as error:
            raise ValueError(
                "The operator cannot be extended by ghost cells: %s" % error
            ) from None

        inner = np.zeros(extended_shape, dtype=bool)
        inner[tuple(slice(lo, lo + n) for n, (lo, _) in zip(shape, pads))] = True
        rows = np.flatnonzero(inner)
        A_rows = full[rows]

        used = np.asarray(abs(A_rows).sum(axis=0)).ravel() != 0
        covered = np.asarray(abs(extension).sum(axis=1)).ravel() != 0
        if np.any(used & ~covered):
            raise ValueError(
                "The operator reaches ghost cells beyond two faces at once (a "
                "mixed derivative near a corner), which the conditions on the "
                "faces do not determine."
            )
        matrix = sparse.csr_matrix(A_rows @ extension)
        dtype = np.result_type(matrix.dtype, offset.dtype)
        return matrix, np.asarray(A_rows @ offset, dtype=dtype)

    def _extension(self, shape, pads, extended_shape, geometry):
        """The map from the cell values to the extended array, as a matrix
        and an offset from the boundary values; the corners stay zero."""
        ndim = len(shape)
        size = int(np.prod(shape))
        ext_index = np.arange(int(np.prod(extended_shape))).reshape(extended_shape)
        real = ext_index[tuple(slice(lo, lo + n) for n, (lo, _) in zip(shape, pads))]
        cell_index = np.arange(size).reshape(shape)

        rows = [real.reshape(-1)]
        cols = [cell_index.reshape(-1)]
        weights = [np.ones(size)]
        dtype = np.result_type(
            float, *[values.dtype for _, values in self._conditions.values()]
        )
        offset = np.zeros(ext_index.size, dtype=dtype)

        for (axis, side), (kind, values) in self._conditions.items():
            count = pads[axis][0] if side == 0 else pads[axis][1]
            ghost_weights, data_weights, used = _ghost_formula(
                geometry[axis], side, kind, count
            )
            n = shape[axis]
            for layer in range(count):
                ghost_position = (
                    pads[axis][0] - 1 - layer
                    if side == 0
                    else pads[axis][0] + n + layer
                )
                selector = [slice(lo, lo + m) for m, (lo, _) in zip(shape, pads)]
                selector[axis] = slice(ghost_position, ghost_position + 1)
                ghost_rows = np.moveaxis(ext_index[tuple(selector)], axis, -1)[
                    ..., 0
                ].reshape(-1)
                for j, cell in enumerate(used):
                    take = [slice(None)] * ndim
                    take[axis] = slice(cell, cell + 1)
                    source = np.moveaxis(cell_index[tuple(take)], axis, -1)[..., 0]
                    rows.append(ghost_rows)
                    cols.append(source.reshape(-1))
                    weights.append(np.full(ghost_rows.size, ghost_weights[layer, j]))
                offset[ghost_rows] = data_weights[layer] * values.reshape(-1)

        extension = sparse.csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(ext_index.size, size),
        )
        return extension, offset


class _AxisGeometry:
    """The cells along one axis: their centers and the two boundary faces."""

    def __init__(self, centers, low, high, periodic):
        self.centers = np.asarray(centers, dtype=float)
        self.low = float(low)
        self.high = float(high)
        self.periodic = periodic
        self.acc = 2


def _geometry(operator, axis, n, ndim):
    """The cell geometry along `axis` from the derivatives of the operator,
    or None if it has none along that axis."""
    result = None
    for leaf in _leaves(operator):
        if not isinstance(leaf, Diff) or leaf.dim % ndim != axis:
            continue
        grid = leaf.axis
        if grid is None:
            raise ValueError(
                "The derivative %s has no grid; give the spacing or the "
                "coordinates." % leaf
            )
        periodic = bool(getattr(grid, "periodic", False))
        faces = getattr(grid, "faces", None)
        if faces is not None:
            centers = (faces[:-1] + faces[1:]) / 2
            low, high = faces[0], faces[-1]
        elif isinstance(grid, NonEquidistantAxis):
            coords = np.asarray(grid.coords, dtype=float)
            if len(coords) == n + 1:  # the faces of a staggered derivative
                centers = (coords[:-1] + coords[1:]) / 2
                low, high = coords[0], coords[-1]
            else:
                centers = coords
                low = centers[0] - (centers[1] - centers[0]) / 2
                high = centers[-1] + (centers[-1] - centers[-2]) / 2
        else:
            h = float(grid.spacing)
            centers = (np.arange(n) + 0.5) * h
            low, high = 0.0, n * h
        geometry = _AxisGeometry(centers, low, high, periodic)
        if result is None:
            result = geometry
        elif not np.allclose(
            np.diff(result.centers), np.diff(geometry.centers), rtol=1e-10
        ):
            raise ValueError(
                "The derivatives along axis %d have different grids." % axis
            )
        result.acc = max(result.acc, int(getattr(leaf, "acc", 2)))
        result.periodic = result.periodic or periodic
    return result


def _ghost_formula(geometry, side, kind, count):
    """The weights of the ghost values: for each of `count` ghost cells, the
    weights of the nearest cells and of the boundary value, from the
    polynomial through these cells that satisfies the condition on the
    face. Its degree is the accuracy order minus one (at least 1), which
    keeps the accuracy order of the operator."""
    centers = geometry.centers
    n = len(centers)
    # Dirichlet: degree acc - 1, so that the ghost values are accurate to
    # order acc + 2 relative to h^2. A Neumann condition passes errors at the
    # boundary on to the solution with a factor 1/h more, so its polynomial
    # has one degree more from acc 4 on; for acc 2, the linear ghost value is
    # the centered difference at the face, which is of second order already.
    degree = max(1, geometry.acc - 1)
    if kind == "neumann" and geometry.acc > 2:
        degree += 1
    if n < degree:
        raise ValueError(
            "The grid has %d cells along an axis, but the conditions of accuracy "
            "order %d need at least %d." % (n, geometry.acc, degree)
        )
    if count > n:
        raise ValueError(
            "The grid has %d cells along an axis, but the operator needs %d ghost "
            "cells." % (n, count)
        )
    if side == 0:
        face = geometry.low
        used = np.arange(degree)
        ghosts = [2 * face - centers[k] for k in range(count)]
    else:
        face = geometry.high
        used = n - 1 - np.arange(degree)
        ghosts = [2 * face - centers[n - 1 - k] for k in range(count)]
    scale = abs(centers[used[0]] - face) * 2
    s = (centers[used] - face) / scale
    powers = np.arange(degree + 1)
    system = np.zeros((degree + 1, degree + 1))
    system[:degree] = s[:, None] ** powers
    if kind == "dirichlet":
        system[degree] = 0.0**powers
        data_scale = 1.0
    else:
        system[degree] = np.where(powers == 1, 1.0, 0.0)
        data_scale = scale  # d/ds = scale * d/dx
    inverse = np.linalg.inv(system)
    ghost_weights = np.zeros((count, degree))
    data_weights = np.zeros(count)
    for layer, position in enumerate(ghosts):
        row = (((position - face) / scale) ** powers) @ inverse
        ghost_weights[layer] = row[:degree]
        data_weights[layer] = row[degree] * data_scale
    return ghost_weights, data_weights, used


def _leaves(operator):
    """The derivatives and coefficients of the operator; raises for parts
    that cannot be extended by ghost cells."""
    if isinstance(operator, (Add, Mul)):
        return _leaves(operator.left) + _leaves(operator.right)
    if isinstance(operator, Diff):
        if operator.scheme is not None:
            raise ValueError(
                "Compact schemes are not available with cell boundary conditions."
            )
        return [operator]
    if isinstance(operator, FieldOperator):
        return [operator]
    inner = getattr(operator, "_expression", None)
    if isinstance(inner, Expression):
        return _leaves(inner)
    parts = getattr(operator, "_parts", None)
    if isinstance(parts, list) and parts:
        result = []
        for part in parts:
            result += _leaves(part)
        return result
    raise ValueError(
        "%s is not available with cell boundary conditions; use derivatives "
        "(Diff), coefficients and their sums and products." % (operator,)
    )


def _ghost_layers(operator, ndim):
    """The number of ghost cells the operator needs on each side, per axis."""
    if isinstance(operator, Add):
        return [
            max(a, b)
            for a, b in zip(
                _ghost_layers(operator.left, ndim), _ghost_layers(operator.right, ndim)
            )
        ]
    if isinstance(operator, Mul):
        return [
            a + b
            for a, b in zip(
                _ghost_layers(operator.left, ndim), _ghost_layers(operator.right, ndim)
            )
        ]
    if isinstance(operator, Diff):
        layers = [0] * ndim
        acc = int(operator.acc)
        order = int(operator.order)
        if operator.to == "midpoints":
            width = max(acc // 2 - 1, 0)
        elif operator.to == "nodes":
            width = acc // 2
        else:
            width = (acc + 1) // 2 + max(order - 1, 0) // 2
            if operator.upwind is not None:
                width += 1
            if operator.optimized is not None:
                width = max(width, (operator.optimized - 1) // 2)
        layers[operator.dim % ndim] = max(width, 1 if order > 0 else 0)
        return layers
    if isinstance(operator, FieldOperator):
        return [0] * ndim
    inner = getattr(operator, "_expression", None)
    if isinstance(inner, Expression):
        return _ghost_layers(inner, ndim)
    parts = getattr(operator, "_parts", None)
    result = [0] * ndim
    for part in parts or []:
        result = [max(a, b) for a, b in zip(result, _ghost_layers(part, ndim))]
    return result


# A polynomial through points is taken for resolved if their differences of
# its degree are at most this fraction of their largest first difference. For
# a function that the grid resolves, the differences fall with their order;
# across a jump they are at least as large as the jump.
_RESOLVED = 0.5


def _pad_polynomial(values, axis, low, high, degree=1):
    """Extends an array along `axis` by extrapolation with the polynomial of
    the given degree through its first and its last points.

    A polynomial of degree 2 and above through points with a jump among them
    leaves the range of the values by a multiple of the jump: the cubic
    through 1, 1, 1, 100 continues with 397, 991 and 1981, and with -98,
    -395 and -989 on the other side. Where the points are not resolved, the
    array is extended by its value at the boundary instead.
    """
    if low == 0 and high == 0:
        return values
    n = values.shape[axis]
    degree = max(1, min(int(degree), n - 1))
    nodes = np.arange(degree + 1)

    def extrapolate(block, positions, edge):
        # the Lagrange weights of the points 0, ..., degree at the positions
        weights = np.ones((len(positions), degree + 1))
        for j in nodes:
            for m in nodes:
                if m != j:
                    weights[:, j] *= (positions - m) / (j - m)
        result = np.tensordot(weights, block, axes=([1], [axis]))
        result = np.moveaxis(result, 0, axis)
        if degree > 1:
            steps = np.abs(np.diff(block, axis=axis)).max(axis=axis, keepdims=True)
            highest = np.abs(np.diff(block, n=degree, axis=axis))
            unresolved = highest > _RESOLVED * steps
            result = np.where(unresolved, np.take(block, [edge], axis=axis), result)
        return result

    parts = []
    if low:
        block = np.take(values, nodes, axis=axis)
        parts.append(extrapolate(block, -np.arange(low, 0, -1.0), 0))
    parts.append(values)
    if high:
        block = np.take(values, n - 1 - degree + nodes, axis=axis)
        parts.append(extrapolate(block, degree + np.arange(1.0, high + 1), degree))
    return np.concatenate(parts, axis=axis)


def _extended_operator(operator, shape, pads, geometry):
    """A copy of the operator for the grid extended by the ghost cells.
    Coefficient arrays are extended by polynomials that keep the accuracy
    order of the derivatives on uniform axes (by their value at the boundary
    where they are not resolved there, as next to a jump) and by straight
    lines on the others, coordinates by mirroring them at the boundary."""
    extended = copy.deepcopy(operator)
    ndim = len(shape)
    leaves = list(_leaves(extended))
    degree = [1] * ndim
    uniform = [True] * ndim
    acc = 2
    for leaf in leaves:
        if isinstance(leaf, Diff):
            acc = max(acc, int(leaf.acc))
            if isinstance(leaf.axis, NonEquidistantAxis):
                uniform[leaf.dim % ndim] = False
    degree = [acc - 1 if uniform[k] else 1 for k in range(ndim)]

    def pad(value):
        for k, (lo, hi) in enumerate(pads):
            if value.shape[k] > 1:
                value = _pad_polynomial(value, k, lo, hi, degree[k])
        return value

    for leaf in leaves:
        if isinstance(leaf, FieldOperator):
            value = leaf.value
            if isinstance(value, np.ndarray) and value.ndim == ndim:
                leaf.value = pad(value)
        elif isinstance(leaf, Diff):
            velocity = getattr(leaf, "upwind", None)
            if isinstance(velocity, np.ndarray) and velocity.ndim == ndim:
                # the velocity of an upwind derivative, which decides the
                # side of the stencil
                leaf.upwind = pad(velocity)
            axis = leaf.dim % ndim
            lo, hi = pads[axis]
            grid = leaf.axis
            if (lo or hi) and isinstance(grid, NonEquidistantAxis):
                coords = np.asarray(grid.coords, dtype=float)
                new = _pad_coordinates(coords, lo, hi, geometry[axis])
                new_axis = NonEquidistantAxis(grid.dim, coords=new, periodic=False)
                faces = getattr(grid, "faces", None)
                if faces is not None:
                    new_axis.faces = _pad_coordinates(
                        np.asarray(faces), lo, hi, geometry[axis]
                    )
                    new_axis.location = "cells"
                leaf.set_axis(new_axis)
    return extended


def _pad_coordinates(coords, low, high, geometry):
    """Extends the coordinates of cell centers or faces by mirroring them at
    the boundary faces."""
    parts = []
    if low:
        mirrored = 2 * geometry.low - coords
        inside = mirrored[
            mirrored < geometry.low - 1e-12 * abs(geometry.high - geometry.low)
        ]
        parts.append(np.sort(inside)[-low:])
    parts.append(coords)
    if high:
        mirrored = 2 * geometry.high - coords
        inside = mirrored[
            mirrored > geometry.high + 1e-12 * abs(geometry.high - geometry.low)
        ]
        parts.append(np.sort(inside)[:high])
    return np.concatenate(parts)


def _reject_cell_conditions(bcs: Any, name: str) -> None:
    """Raises for CellBoundaryConditions where only grids of nodes work."""
    items = bcs if isinstance(bcs, (list, tuple)) else [bcs]
    if any(isinstance(item, CellBoundaryConditions) for item in items):
        raise ValueError(
            "%s does not take CellBoundaryConditions yet; use PDE, or build the "
            "operator with its conditions as A @ u + b with "
            "CellBoundaryConditions.matrix." % name
        )
