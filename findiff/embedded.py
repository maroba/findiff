"""Domains with curved boundaries embedded in a rectangular grid.

The domain is given by a level set function: negative inside, positive
outside. Grid points inside the domain whose neighbor along an axis lies
outside use the point where the grid line crosses the boundary instead of
that neighbor, at its actual distance (Shortley and Weller, 1938). The
derivatives there are the three-point formulas for unequal spacings, which
keeps the Laplacian of second order up to the curved boundary, unlike
cutting the domain out of the grid in steps.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from scipy import sparse

from findiff.operators import Expression
from findiff.pde import PDE, BoundaryConditions
from findiff.rowwise import nonuniform_weights

_BISECTIONS = 60
# A grid point closer to the boundary than this fraction of the spacing
# counts as a point on the boundary: its value is the boundary value there.
# Otherwise the coefficients next to it would grow without bound, like the
# inverse of its distance to the boundary, and ruin the condition of the
# matrix; for points that lie on the boundary up to roundoff, by 1e16.
_MIN_FRACTION = 1e-6


def _as_axes(coords):
    if isinstance(coords, np.ndarray) and coords.ndim == 1:
        coords = [coords]
    try:
        axes = [np.asarray(c, dtype=float) for c in coords]
    except (TypeError, ValueError):
        raise TypeError(
            "`coords` must be a list of 1D coordinate arrays, one for each axis."
        ) from None
    for c in axes:
        if c.ndim != 1 or len(c) < 3 or not np.all(np.diff(c) > 0):
            raise ValueError(
                "Each axis needs increasing 1D coordinates with at least three points."
            )
    return axes


class EmbeddedDomain:
    r"""A domain with a curved boundary, embedded in a rectangular grid.

    The domain is the set where the level set function :math:`\phi` is
    negative. Its boundary :math:`\phi = 0` does not have to pass through
    grid points: where a grid line crosses it between two grid points, the
    crossing point becomes a boundary point at its exact distance, and the
    derivatives at the neighboring grid point use it with the formulas for
    unequal spacings (the method of Shortley and Weller). The Laplacian is
    then of second order up to the boundary.

    Parameters
    ----------
    coords : list of 1D arrays
        The coordinates of the grid along each axis (uniform or not).
    level_set : callable or array
        :math:`\phi`, negative inside the domain and positive outside. A
        callable is called with the meshed coordinates (like
        ``np.meshgrid(*coords, indexing="ij")``) and also with the
        coordinates of points between grid points, to find the crossings
        to machine precision. An array of values at the grid points gives
        crossings by linear interpolation, which is enough for second order
        if :math:`\phi` is smooth.
    boundary : callable or number
        The Dirichlet values on the boundary: a number, or a callable that
        is called with the coordinates of the boundary points.

    The domain, with its boundary, must lie inside the grid: :math:`\phi`
    must be positive at the edges of the grid. A grid point closer to the
    boundary than :math:`10^{-6}` of the spacing counts as a point on the
    boundary, not inside, with the boundary value there.

    Examples
    --------
    The Poisson equation :math:`\nabla^2 u = 4` on the unit disk with
    :math:`u = 1` on the circle, whose solution is :math:`u = x^2 + y^2`:

        >>> import numpy as np
        >>> from findiff import EmbeddedDomain
        >>> x = y = np.linspace(-1.2, 1.2, 49)
        >>> disk = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1, boundary=1)
        >>> u = disk.solve(disk.laplacian(), 4)
        >>> X, Y = np.meshgrid(x, y, indexing="ij")
        >>> bool(np.nanmax(np.abs(u - X**2 - Y**2)) < 1e-12)
        True
    """

    def __init__(
        self,
        coords: Sequence[Any],
        level_set: Callable[..., Any] | Any,
        boundary: float | Callable[..., Any] = 0.0,
    ) -> None:
        self.coords = _as_axes(coords)
        self.ndim = len(self.coords)
        self.shape = tuple(len(c) for c in self.coords)
        self._mesh = np.meshgrid(*self.coords, indexing="ij")
        if callable(level_set):
            phi = np.asarray(level_set(*self._mesh), dtype=float)
            self._level_set = level_set
        else:
            phi = np.asarray(level_set, dtype=float)
            self._level_set = None
        if phi.shape != self.shape:
            raise ValueError(
                "The level set has shape %r, but the grid has shape %r."
                % (phi.shape, self.shape)
            )
        if not np.all(np.isfinite(phi)):
            raise ValueError("The level set must be finite at all grid points.")
        if not (callable(boundary) or isinstance(boundary, numbers.Number)):
            raise TypeError(
                "`boundary` must be a number or a callable, got %r." % (boundary,)
            )
        self._phi = phi
        self._on_boundary = np.zeros(self.shape, dtype=bool)
        self.inside = phi < 0
        """Boolean array: which grid points lie inside the domain."""
        if self.inside.any():
            self._on_boundary = self._points_on_boundary()
            self.inside &= ~self._on_boundary
        if not self.inside.any():
            raise ValueError("No grid point lies inside the domain (phi < 0).")
        for axis in range(self.ndim):
            edges = np.take(self.inside, [0, -1], axis=axis)
            if edges.any():
                raise ValueError(
                    "The domain reaches the edge of the grid along axis %d. "
                    "Use a grid that contains the whole domain, with phi > 0 at "
                    "its edges." % axis
                )
        self._boundary = boundary
        self._apply_boundary = False
        # for each axis and side: distances to the neighbors (grid point or
        # boundary point) and the boundary values where the neighbor is a
        # boundary point
        self._neighbors = [self._axis_neighbors(axis) for axis in range(self.ndim)]

    # --- geometry ------------------------------------------------------------

    def _crossing(self, axis, start, side):
        """The fractions of the way to the neighbor at which the grid lines
        from the points `start` (flat indices inside) cross the boundary."""
        idx = np.unravel_index(start, self.shape)
        neighbor = list(idx)
        neighbor[axis] = idx[axis] + side
        neighbor = tuple(neighbor)
        phi_a = self._phi[idx]
        phi_b = self._phi[neighbor]
        if self._level_set is None:
            return phi_a / (phi_a - phi_b)
        a = self.coords[axis][idx[axis]]
        b = self.coords[axis][neighbor[axis]]
        points = [m[idx] for m in self._mesh]
        low = np.zeros(len(start))
        high = np.ones(len(start))
        for _ in range(_BISECTIONS):
            mid = 0.5 * (low + high)
            points[axis] = a + mid * (b - a)
            value = np.asarray(self._level_set(*points), dtype=float)
            outside = value >= 0
            high = np.where(outside, mid, high)
            low = np.where(outside, low, mid)
        return high

    def _points_on_boundary(self):
        """The points inside that lie closer to the boundary than
        `_MIN_FRACTION` times the spacing along some axis."""
        close = np.zeros(self.inside.size, dtype=bool)
        flat = np.flatnonzero(self.inside)
        idx = np.unravel_index(flat, self.shape)
        for axis in range(self.ndim):
            for side in (-1, 1):
                neighbor = list(idx)
                neighbor[axis] = np.clip(idx[axis] + side, 0, self.shape[axis] - 1)
                neighbor_flat = np.ravel_multi_index(tuple(neighbor), self.shape)
                cut = ~self.inside.ravel()[neighbor_flat]
                if cut.any():
                    fraction = self._crossing(axis, flat[cut], side)
                    close[flat[cut][fraction < _MIN_FRACTION]] = True
        return close.reshape(self.shape)

    def _axis_neighbors(self, axis):
        flat = np.flatnonzero(self.inside)
        idx = np.unravel_index(flat, self.shape)
        coords = self.coords[axis]
        result = {}
        for side in (-1, 1):
            neighbor = list(idx)
            neighbor[axis] = idx[axis] + side
            neighbor_flat = np.ravel_multi_index(tuple(neighbor), self.shape)
            spacing = np.abs(coords[neighbor[axis]] - coords[idx[axis]])
            cut = ~self.inside.ravel()[neighbor_flat]
            fraction = np.ones(len(flat))
            if cut.any():
                # a neighbor on the boundary is a boundary point at its own place
                crossing = cut & ~self._on_boundary.ravel()[neighbor_flat]
                if crossing.any():
                    fraction[crossing] = self._crossing(axis, flat[crossing], side)
            distance = spacing * fraction
            values = np.zeros(len(flat))
            if cut.any():
                points = [m.ravel()[flat[cut]] for m in self._mesh]
                points[axis] = points[axis] + side * distance[cut]
                at_boundary = self._boundary_values(points)
                values = values.astype(at_boundary.dtype)
                values[cut] = at_boundary
            result[side] = (neighbor_flat, distance, cut, values)
        return flat, result

    def _boundary_values(self, points):
        if callable(self._boundary):
            values = np.broadcast_to(
                _as_numbers(self._boundary(*points)), points[0].shape
            )
            return np.array(values)
        return np.full(points[0].shape, _as_numbers(self._boundary)[()])

    def boundary_points(self) -> list[np.ndarray]:
        """The coordinates of the points where grid lines cross the
        boundary, one array for each axis."""
        result: list[list[np.ndarray]] = [[] for _ in range(self.ndim)]
        for axis, (flat, sides) in enumerate(self._neighbors):
            for side, (_, distance, cut, _) in sides.items():
                points = [m.ravel()[flat[cut]] for m in self._mesh]
                points[axis] = points[axis] + side * distance[cut]
                for k in range(self.ndim):
                    result[k].append(points[k])
        return [np.concatenate(parts) for parts in result]

    # --- operators -----------------------------------------------------------

    def diff(self, axis: int, order: int = 1) -> Expression:
        """The derivative of order 1 or 2 along `axis`, with the boundary
        points of the domain as neighbors where the grid line crosses the
        boundary. The operator is zero at the points outside the domain."""
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an integer, got %r." % (axis,))
        if not -self.ndim <= axis < self.ndim:
            raise ValueError("The grid has %d axes, got axis %d." % (self.ndim, axis))
        if order not in (1, 2) or isinstance(order, bool):
            raise ValueError(
                "Only derivatives of order 1 and 2 are available, got %r." % (order,)
            )
        return EmbeddedDiff(self, axis % self.ndim, order)

    def laplacian(self) -> Expression:
        """The Laplacian: the sum of the second derivatives along all axes
        (the Shortley-Weller discretization)."""
        result = self.diff(0, 2)
        for axis in range(1, self.ndim):
            result = result + self.diff(axis, 2)
        return result

    @contextmanager
    def _with_boundary(self):
        self._apply_boundary = True
        try:
            yield
        finally:
            self._apply_boundary = False

    def boundary_terms(self, operator: Expression) -> np.ndarray:
        """The contribution of the boundary values to `operator`, a linear
        combination of the operators of this domain.

        Applied to an array, the operators of the domain treat the boundary
        values as zero, so that they agree with their matrices. The
        discrete operator with the boundary values is
        ``operator(u) + boundary_terms(operator)``."""
        self._check_operator(operator)
        with self._with_boundary():
            return np.asarray(operator(np.zeros(self.shape)))

    def _check_operator(self, operator):
        """Raises for an operator with a derivative of another domain, whose
        boundary values this domain cannot supply."""
        seen = set()

        def check(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            if isinstance(node, EmbeddedDiff) and node.domain is not self:
                raise ValueError(
                    "The operator %s belongs to another EmbeddedDomain. Build "
                    "the operator from the derivatives of the domain it is "
                    "used with (domain.diff, domain.laplacian)." % (node,)
                )
            for child in getattr(node, "children", ()):
                check(child)

        check(operator)

    def boundary_conditions(self) -> BoundaryConditions:
        """Boundary conditions that set the points outside the domain to
        zero, for :class:`~findiff.PDE`, :class:`~findiff.TimeDependentPDE`
        and eigenvalue problems."""
        bc = BoundaryConditions(self.shape)
        bc[~self.inside] = 0.0
        return bc

    def solve(self, operator: Expression, rhs: Any, **kwargs: Any) -> np.ndarray:
        """Solves ``operator(u) = rhs`` inside the domain, with the boundary
        values of the domain. Returns `u` with NaN outside the domain.
        Keyword arguments are passed to :meth:`findiff.PDE.solve`."""
        rhs = np.broadcast_to(_as_numbers(rhs), self.shape)
        rhs = np.where(self.inside, rhs - self.boundary_terms(operator), 0.0)
        u = PDE(operator, rhs, self.boundary_conditions()).solve(**kwargs)
        return np.where(self.inside, u, np.nan)


def _as_numbers(values):
    """The values as an array of real or complex floating point numbers."""
    values = np.asarray(values)
    if values.dtype.kind not in "fc":
        values = values.astype(float)
    return values


class EmbeddedDiff(Expression):
    """A derivative along one axis of an :class:`EmbeddedDomain`; created
    with :meth:`EmbeddedDomain.diff`."""

    def __init__(self, domain: EmbeddedDomain, axis: int, order: int) -> None:
        super().__init__()
        self.domain = domain
        self.axis = axis
        self.order = order
        flat, sides = domain._neighbors[axis]
        size = int(np.prod(domain.shape))
        left_index, left_distance, left_cut, left_values = sides[-1]
        right_index, right_distance, right_cut, right_values = sides[1]
        offsets = np.stack([-left_distance, np.zeros(len(flat)), right_distance])
        weights = np.array(
            [nonuniform_weights(order, offsets[:, k]) for k in range(len(flat))]
        ).reshape(len(flat), 3)
        rows = [flat]
        cols = [flat]
        data = [weights[:, 1]]
        for k, index, cut in ((0, left_index, left_cut), (2, right_index, right_cut)):
            rows.append(flat[~cut])
            cols.append(index[~cut])
            data.append(weights[~cut, k])
        self._matrix = sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(size, size),
        )
        terms = np.zeros(size, dtype=np.result_type(left_values, right_values))
        terms[flat] = np.where(left_cut, weights[:, 0] * left_values, 0.0) + np.where(
            right_cut, weights[:, 2] * right_values, 0.0
        )
        self._boundary_terms = terms.reshape(domain.shape)

    def __str__(self):
        return "d%s/dx%d%s[embedded]" % (
            "" if self.order == 1 else str(self.order),
            self.axis,
            "" if self.order == 1 else str(self.order),
        )

    def _check_shape(self, shape):
        if tuple(shape) != self.domain.shape:
            raise ValueError(
                "The operator belongs to a domain on a grid of shape %r, but "
                "the array has shape %r." % (self.domain.shape, tuple(shape))
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        self._check_shape(f.shape)
        result = (self._matrix @ f.reshape(-1)).reshape(self.domain.shape)
        if self.domain._apply_boundary:
            result = result + self._boundary_terms
        return result

    def matrix(self, shape: Any) -> Any:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check_shape(shape)
        return self._matrix.copy()

    def set_grid(self, grid: Any) -> None:
        raise TypeError(
            "The operators of an embedded domain have the grid of the domain."
        )
