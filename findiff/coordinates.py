r"""Polar, cylindrical and spherical coordinates.

The grids are tensor grids in :math:`(r, \varphi)`, :math:`(r, \varphi, z)`
and :math:`(r, \theta, \varphi)`. The vector operators are written in the
orthonormal basis of the coordinates, and the singular points are handled
as by Mohseni and Colonius (2000): no grid point lies at the origin or on
the axis, the radial points of a grid that contains the origin start half a
step away from it, and the stencils of radial derivatives run through the
origin to the point opposite, where the values continue the line
:math:`f(-r, \varphi) = f(r, \varphi + \pi)`. In the same way, the stencils
of polar-angle derivatives on a sphere run over the poles.

The stencils of the derivatives with respect to the angles are scaled so
that they are exact for :math:`\cos\varphi` and :math:`\sin\varphi`, the
angular dependence of smooth fields next to the origin and the axis, where
the operators divide these derivatives by :math:`r` or :math:`\sin\theta`.
The scaling changes the stencils by the order of their error.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sparse

from findiff.interface import Diff
from findiff.operators import Expression


class GridOperator(Expression):
    """A linear operator on a grid of polar, cylindrical or spherical
    coordinates, stored as a sparse matrix.

    It is applied to arrays of the shape of the grid, and works with
    :class:`~findiff.PDE`, ``eigs`` and ``eigsh`` like the other operators.
    Sums, differences and products with numbers or arrays are operators of
    this kind again.

    .. versionadded:: 0.17.0
    """

    def __init__(self, matrix: Any, shape: tuple[int, ...], name: str = "") -> None:
        super().__init__()
        self._matrix = sparse.csr_matrix(matrix)
        self.shape = tuple(shape)
        self._name = name or "GridOperator"

    def __str__(self) -> str:
        return self._name

    def _check_shape(self, shape: Any) -> None:
        if tuple(shape) != self.shape:
            raise ValueError(
                "The operator belongs to a grid of shape %r, but the array has "
                "shape %r." % (self.shape, tuple(shape))
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        self._check_shape(f.shape)
        return (self._matrix @ f.reshape(-1)).reshape(self.shape)

    def matrix(self, shape: Any) -> Any:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check_shape(shape)
        return self._matrix.copy()

    def _combine(self, other: Any, sign: float) -> Any:
        if isinstance(other, GridOperator):
            self._check_shape(other.shape)
            return GridOperator(
                self._matrix + sign * other._matrix,
                self.shape,
                "(%s %s %s)" % (self, "+" if sign > 0 else "-", other),
            )
        if isinstance(other, numbers.Number):
            identity = sparse.identity(self._matrix.shape[0], format="csr")
            return GridOperator(
                self._matrix + sign * other * identity,
                self.shape,
                "(%s %s %r)" % (self, "+" if sign > 0 else "-", other),
            )
        return super().__add__(other) if sign > 0 else super().__sub__(other)

    def __add__(self, other: Any) -> Any:
        return self._combine(other, 1.0)

    def __radd__(self, other: Any) -> Any:
        return self._combine(other, 1.0)

    def __sub__(self, other: Any) -> Any:
        return self._combine(other, -1.0)

    def __rsub__(self, other: Any) -> Any:
        return (-1.0 * self)._combine(other, 1.0)

    def __neg__(self) -> Any:
        return GridOperator(-self._matrix, self.shape, "-%s" % self)

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, GridOperator):
            self._check_shape(other.shape)
            return GridOperator(
                self._matrix @ other._matrix, self.shape, "%s %s" % (self, other)
            )
        return super().__mul__(other)

    def __rmul__(self, other: Any) -> Any:
        if isinstance(other, numbers.Number) or np.shape(other) in (
            (),
            self.shape,
        ):
            value = np.asarray(other)
            if not np.iscomplexobj(value):
                value = value.astype(float)
            value = np.broadcast_to(value, self.shape).reshape(-1)
            return GridOperator(
                sparse.diags(value) @ self._matrix, self.shape, "c * %s" % self
            )
        return super().__rmul__(other)

    def set_grid(self, grid: Any) -> None:
        raise TypeError("The operators of a coordinate grid have the grid built in.")

    def set_accuracy(self, acc: int) -> None:
        raise NotImplementedError(
            "The accuracy order of a coordinate grid is fixed when the grid is "
            "created; create a new grid with `acc`."
        )


def _line_matrix(coords, order, acc, periodic=False):
    """The matrix of d^order/dx^order on a line of points (dense rows)."""
    coords = np.asarray(coords, dtype=float)
    steps = np.diff(coords)
    if periodic or np.allclose(steps, steps[0], rtol=1e-12, atol=0):
        grid: Any = float(steps[0])
    else:
        grid = coords
    return sparse.csr_matrix(
        (Diff(0, grid, acc=acc, periodic=periodic) ** order).matrix((len(coords),))
    )


def _circle_matrix(n, order, acc):
    """The matrix of d^order/dphi^order on n equidistant angles of a full
    circle, scaled so that it is exact for cos(phi) and sin(phi).

    Next to the origin and the axis, smooth scalar fields vary with the
    angle like a + r (b cos(phi) + c sin(phi)), and the components of
    smooth vector fields like b cos(phi) + c sin(phi), and the operators
    divide the angular derivatives by r or sin(theta). The error of a plain
    stencil for this first Fourier mode, of the relative size step^acc,
    would be divided by a distance of the size of the step, in a ball next
    to the origin and the axis by two of them. The factor differs from 1 by
    the order step^acc, so it does not change the accuracy order.
    """
    step = 2 * np.pi / n
    line = _line_matrix(step * np.arange(n), order, acc, periodic=True)
    # the centered stencil multiplies exp(i phi) by a number with the phase
    # of i^order, the factor of the exact derivative
    symbol = (line[0] @ np.exp(1j * step * np.arange(n)))[0]
    # on two points, the first derivative of this mode vanishes: no factor
    resolved = abs(symbol) > 1e-8 * abs(line[0]).sum()
    factor = np.real(1j**order / symbol) if resolved else 1.0
    return sparse.csr_matrix(line * float(factor))


def _along_axis(line, shape, axis):
    """The matrix of an operator that acts with `line` along `axis`."""
    factors = [sparse.identity(n, format="csr") for n in shape]
    factors[axis] = line
    result = factors[0]
    for factor in factors[1:]:
        result = sparse.kron(result, factor, format="csr")
    return sparse.csr_matrix(result)


def _folded(line, rows, positions, flipped, shape, axis, partner, parity):
    """The matrix of an operator whose stencils along `axis` continue on
    the other side of a singular point.

    `line` acts on an extended line of points; its rows `rows` belong to the
    grid points 0, 1, ... along `axis`. Position c of the extended line is
    the grid point `positions[c]` along `axis`, of the same line if
    `flipped[c]` is false, and of the partner line otherwise, where the
    values are multiplied by `parity`.
    """
    size = int(np.prod(shape))
    index = np.moveaxis(np.arange(size).reshape(shape), axis, 0)
    other = np.moveaxis(partner, axis, 0)
    n = shape[axis]
    index = index.reshape(n, -1)
    other = other.reshape(n, -1)
    block = sparse.coo_matrix(line[rows])
    columns = np.where(
        flipped[block.col][:, None],
        other[positions[block.col]],
        index[positions[block.col]],
    )
    values = np.where(flipped[block.col], parity, 1.0) * block.data
    result = sparse.coo_matrix(
        (
            np.repeat(values, index.shape[1]),
            (index[block.row].reshape(-1), columns.reshape(-1)),
        ),
        shape=(size, size),
    )
    return sparse.csr_matrix(result)


def _check_acc(acc):
    if isinstance(acc, bool) or not isinstance(acc, numbers.Integral):
        raise TypeError("`acc` must be a positive even integer, got %r." % (acc,))
    if acc <= 0 or acc % 2:
        raise ValueError("`acc` must be a positive even integer, got %r." % (acc,))


def _check_count(n, name, minimum=2):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError("`%s` must be an integer, got %r." % (name, n))
    if n < minimum:
        raise ValueError("`%s` must be at least %d, got %r." % (name, minimum, n))


def _radii(r, origin):
    try:
        r = np.asarray(r, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("`r` must be a 1D array of radii.") from None
    if r.ndim != 1 or len(r) < 2:
        raise ValueError("`r` must be a 1D array of at least two radii.")
    if not np.all(np.isfinite(r)) or not np.all(np.diff(r) > 0):
        raise ValueError("The radii must be finite and strictly increasing.")
    if not r[0] > 0:
        raise ValueError(
            "The radii must be positive: no grid point may lie at the origin. "
            "For a grid that contains the origin, start half a step away from "
            "it and pass origin=True (see the class methods for whole disks, "
            "cylinders and balls)."
        )
    if not isinstance(origin, (bool, np.bool_)):
        raise TypeError("`origin` must be True or False, got %r." % (origin,))
    return r


def _origin_radii(radius, n):
    """n radii from half a step to `radius`, for grids through the origin."""
    if not np.ndim(radius) == 0 or not radius > 0:
        raise ValueError("`radius` must be a positive number, got %r." % (radius,))
    _check_count(n, "n_r")
    step = radius / (n - 0.5)
    return (np.arange(n) + 0.5) * step


def _check_vector(components, n, shape):
    try:
        components = [np.asarray(c) for c in components]
    except TypeError:
        raise TypeError(
            "A vector field is a list of %d arrays, one per component." % n
        ) from None
    if len(components) != n:
        raise ValueError(
            "The vector field needs %d components, got %d." % (n, len(components))
        )
    for c in components:
        if c.shape != shape:
            raise ValueError(
                "The components have shape %r, but the grid has shape %r."
                % (c.shape, shape)
            )
    return components


class _CoordinateGrid:
    """Shared parts of the grids in curved coordinates."""

    shape: tuple[int, ...]
    acc: int
    _names: tuple[str, ...]

    def _check_scalar(self, f):
        f = np.asarray(f)
        if f.shape != self.shape:
            raise ValueError(
                "The array has shape %r, but the grid has shape %r."
                % (f.shape, self.shape)
            )
        return f

    def _axis(self, coordinate):
        if isinstance(coordinate, str):
            if coordinate not in self._names:
                raise ValueError(
                    "Unknown coordinate %r; the coordinates are %s."
                    % (coordinate, ", ".join(repr(n) for n in self._names))
                )
            return self._names.index(coordinate)
        if isinstance(coordinate, bool) or not isinstance(coordinate, numbers.Integral):
            raise TypeError(
                "The coordinate must be its name or the index of its axis, got %r."
                % (coordinate,)
            )
        if not 0 <= coordinate < len(self._names):
            raise ValueError(
                "The grid has %d axes, got %r." % (len(self._names), coordinate)
            )
        return int(coordinate)

    def _matrix(self, axis, order, parity=1.0):  # pragma: no cover
        raise NotImplementedError

    def diff(self, coordinate: int | str, order: int = 1) -> GridOperator:
        """The partial derivative with respect to one coordinate, of a scalar
        field, as an operator.

        The derivatives with respect to the angles are exact for the cosine
        and the sine of the angle (see the notes of the module).

        Parameters
        ----------
        coordinate : str or int
            The name of the coordinate (``"r"``, ``"phi"``, ``"z"``,
            ``"theta"``) or the index of its axis.
        order : int
            The order of the derivative.
        """
        axis = self._axis(coordinate)
        _check_count(order, "order", 1)
        return GridOperator(
            self._matrix(axis, order),
            self.shape,
            "d^%d/d%s^%d" % (order, self._names[axis], order)
            if order > 1
            else "d/d%s" % self._names[axis],
        )

    def _apply(self, axis, f, parity=1.0):
        return (self._matrix(axis, 1, parity) @ f.reshape(-1)).reshape(self.shape)


class PolarGrid(_CoordinateGrid):
    r"""A grid in polar coordinates :math:`(r, \varphi)`.

    The arrays on the grid have the shape ``(len(r), n_phi)``: the radius
    along the first axis, the angle :math:`\varphi_k = 2\pi k / n_\varphi`
    along the second. Vector fields are given by their components in the
    basis :math:`(e_r, e_\varphi)`.

    Parameters
    ----------
    r : array
        The radii, positive and increasing, uniform or not.
    n_phi : int
        The number of angles.
    acc : int
        The accuracy order of all derivatives.
    origin : bool
        Whether the grid contains the origin. The radial stencils then run
        through the origin to the opposite angle, which needs an even
        `n_phi`; the first radius should be half the distance between the
        first two (:meth:`disk` creates such a grid). Otherwise the grid is
        an annulus, with one-sided stencils at the inner radius.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import PolarGrid
    >>> grid = PolarGrid.disk(1.0, n_r=40, n_phi=80, acc=4)
    >>> f = np.exp(grid.X) * np.sin(grid.Y)  # harmonic
    >>> bool(np.abs(grid.laplacian()(f)).max() < 1e-3)
    True

    .. versionadded:: 0.17.0
    """

    _names = ("r", "phi")

    def __init__(self, r: Any, n_phi: int, acc: int = 2, origin: bool = False) -> None:
        self.r = _radii(r, origin)
        _check_count(n_phi, "n_phi", 4)
        _check_acc(acc)
        if origin and n_phi % 2:
            raise ValueError(
                "A grid through the origin needs an even number of angles, so "
                "that each angle has its opposite; got n_phi=%d." % n_phi
            )
        self.acc = acc
        self.origin = bool(origin)
        self.phi = 2 * np.pi * np.arange(n_phi) / n_phi
        self.shape = (len(self.r), n_phi)
        self.R, self.Phi = np.meshgrid(self.r, self.phi, indexing="ij")
        self.X = self.R * np.cos(self.Phi)
        self.Y = self.R * np.sin(self.Phi)
        self._cache: dict[Any, Any] = {}

    @classmethod
    def disk(cls, radius: float, n_r: int, n_phi: int, acc: int = 2) -> PolarGrid:
        """A grid of the whole disk of radius `radius`, origin included.

        The radii are :math:`r_j = (j + 1/2)\\,\\Delta r` with
        :math:`\\Delta r = R / (n_r - 1/2)`, so the last one lies on the
        circle :math:`r = R`."""
        return cls(_origin_radii(radius, n_r), n_phi, acc=acc, origin=True)

    def __repr__(self) -> str:
        return "PolarGrid(r=[%g, ..., %g] (%d), n_phi=%d, acc=%d, origin=%s)" % (
            self.r[0],
            self.r[-1],
            len(self.r),
            self.shape[1],
            self.acc,
            self.origin,
        )

    def _partner(self):
        n = self.shape[1]
        index = np.arange(int(np.prod(self.shape))).reshape(self.shape)
        return np.roll(index, -(n // 2), axis=1)

    def _matrix(self, axis, order, parity=1.0):
        key = (axis, order, parity)
        if key not in self._cache:
            if axis == 0:
                self._cache[key] = _radial(self, order, parity, self._partner())
            else:
                line = _circle_matrix(self.shape[1], order, self.acc)
                self._cache[key] = _along_axis(line, self.shape, 1)
        return self._cache[key]

    def gradient(self, f: Any) -> np.ndarray:
        r"""The gradient :math:`(\partial_r f, \frac1r \partial_\varphi f)`,
        with the components along the first axis."""
        f = self._check_scalar(f)
        return np.array([self._apply(0, f), self._apply(1, f) / self.R])

    def divergence(self, components: Sequence[Any]) -> np.ndarray:
        r"""The divergence :math:`\frac1r \partial_r (r F_r) + \frac1r
        \partial_\varphi F_\varphi` of a vector field."""
        F_r, F_phi = _check_vector(components, 2, self.shape)
        return self._apply(0, F_r, -1.0) + F_r / self.R + self._apply(1, F_phi) / self.R

    def curl(self, components: Sequence[Any]) -> np.ndarray:
        r"""The curl :math:`\frac1r \partial_r (r F_\varphi) - \frac1r
        \partial_\varphi F_r` of a vector field in the plane, a scalar
        field (the component perpendicular to the plane)."""
        F_r, F_phi = _check_vector(components, 2, self.shape)
        return (
            self._apply(0, F_phi, -1.0) + F_phi / self.R - self._apply(1, F_r) / self.R
        )

    def laplacian(self) -> GridOperator:
        r"""The Laplacian :math:`\partial_r^2 + \frac1r \partial_r +
        \frac{1}{r^2} \partial_\varphi^2` as an operator."""
        R = self.R.reshape(-1)
        matrix = (
            self._matrix(0, 2)
            + sparse.diags(1 / R) @ self._matrix(0, 1)
            + sparse.diags(1 / R**2) @ self._matrix(1, 2)
        )
        return GridOperator(matrix, self.shape, "PolarGrid.laplacian()")


class CylindricalGrid(_CoordinateGrid):
    r"""A grid in cylindrical coordinates :math:`(r, \varphi, z)`.

    The arrays on the grid have the shape ``(len(r), n_phi, len(z))``.
    Vector fields are given by their components in the basis
    :math:`(e_r, e_\varphi, e_z)`. The radius and the angle are as in
    :class:`PolarGrid`; `z` is any increasing array, uniform or not.

    Parameters
    ----------
    r : array
        The radii, positive and increasing.
    n_phi : int
        The number of angles.
    z : array
        The coordinates along the axis.
    acc : int
        The accuracy order of all derivatives.
    origin : bool
        Whether the grid contains the axis :math:`r = 0` (see
        :class:`PolarGrid`).

    .. versionadded:: 0.17.0
    """

    _names = ("r", "phi", "z")

    def __init__(
        self, r: Any, n_phi: int, z: Any, acc: int = 2, origin: bool = False
    ) -> None:
        self._polar = PolarGrid(r, n_phi, acc=acc, origin=origin)
        try:
            z = np.asarray(z, dtype=float)
        except (TypeError, ValueError):
            raise TypeError("`z` must be a 1D array of coordinates.") from None
        if z.ndim != 1 or len(z) < 2 or not np.all(np.diff(z) > 0):
            raise ValueError("`z` must be a 1D array of increasing coordinates.")
        self.r = self._polar.r
        self.phi = self._polar.phi
        self.z = z
        self.acc = acc
        self.origin = bool(origin)
        self.shape = (len(self.r), n_phi, len(z))
        self.R, self.Phi, self.Z = np.meshgrid(self.r, self.phi, z, indexing="ij")
        self.X = self.R * np.cos(self.Phi)
        self.Y = self.R * np.sin(self.Phi)
        self._cache: dict[Any, Any] = {}

    @classmethod
    def cylinder(
        cls, radius: float, n_r: int, n_phi: int, z: Any, acc: int = 2
    ) -> CylindricalGrid:
        """A grid of the whole cylinder of radius `radius`, axis included
        (the radii as in :meth:`PolarGrid.disk`)."""
        return cls(_origin_radii(radius, n_r), n_phi, z, acc=acc, origin=True)

    def __repr__(self) -> str:
        return "CylindricalGrid(shape=%r, acc=%d, origin=%s)" % (
            self.shape,
            self.acc,
            self.origin,
        )

    def _matrix(self, axis, order, parity=1.0):
        key = (axis, order, parity)
        if key not in self._cache:
            if axis == 0:
                n = self.shape[1]
                index = np.arange(int(np.prod(self.shape))).reshape(self.shape)
                partner = np.roll(index, -(n // 2), axis=1)
                self._cache[key] = _radial(self, order, parity, partner)
            elif axis == 1:
                line = _circle_matrix(self.shape[1], order, self.acc)
                self._cache[key] = _along_axis(line, self.shape, 1)
            else:
                line = _line_matrix(self.z, order, self.acc)
                self._cache[key] = _along_axis(line, self.shape, 2)
        return self._cache[key]

    def gradient(self, f: Any) -> np.ndarray:
        r"""The gradient :math:`(\partial_r f, \frac1r \partial_\varphi f,
        \partial_z f)`, with the components along the first axis."""
        f = self._check_scalar(f)
        return np.array(
            [self._apply(0, f), self._apply(1, f) / self.R, self._apply(2, f)]
        )

    def divergence(self, components: Sequence[Any]) -> np.ndarray:
        r"""The divergence :math:`\frac1r \partial_r (r F_r) + \frac1r
        \partial_\varphi F_\varphi + \partial_z F_z` of a vector field."""
        F_r, F_phi, F_z = _check_vector(components, 3, self.shape)
        return (
            self._apply(0, F_r, -1.0)
            + F_r / self.R
            + self._apply(1, F_phi) / self.R
            + self._apply(2, F_z)
        )

    def curl(self, components: Sequence[Any]) -> np.ndarray:
        r"""The curl of a vector field, with the components
        :math:`(e_r, e_\varphi, e_z)` along the first axis."""
        F_r, F_phi, F_z = _check_vector(components, 3, self.shape)
        R = self.R
        return np.array(
            [
                self._apply(1, F_z) / R - self._apply(2, F_phi),
                self._apply(2, F_r) - self._apply(0, F_z),
                self._apply(0, F_phi, -1.0) + F_phi / R - self._apply(1, F_r) / R,
            ]
        )

    def laplacian(self) -> GridOperator:
        r"""The Laplacian :math:`\partial_r^2 + \frac1r \partial_r +
        \frac{1}{r^2} \partial_\varphi^2 + \partial_z^2` as an operator."""
        R = self.R.reshape(-1)
        matrix = (
            self._matrix(0, 2)
            + sparse.diags(1 / R) @ self._matrix(0, 1)
            + sparse.diags(1 / R**2) @ self._matrix(1, 2)
            + self._matrix(2, 2)
        )
        return GridOperator(matrix, self.shape, "CylindricalGrid.laplacian()")


class SphericalGrid(_CoordinateGrid):
    r"""A grid in spherical coordinates :math:`(r, \theta, \varphi)`.

    The arrays on the grid have the shape ``(len(r), n_theta, n_phi)``:
    the radius, the polar angle :math:`\theta_j = (j + 1/2)\,\pi /
    n_\theta`, which keeps the grid points off the poles, and the azimuth
    :math:`\varphi_k = 2\pi k / n_\varphi`. Vector fields are given by their
    components in the basis :math:`(e_r, e_\theta, e_\varphi)`. The stencils
    of :math:`\theta`-derivatives run over the poles to the opposite
    azimuth, so `n_phi` must be even.

    Parameters
    ----------
    r : array
        The radii, positive and increasing.
    n_theta : int
        The number of polar angles.
    n_phi : int
        The number of azimuths, even.
    acc : int
        The accuracy order of all derivatives.
    origin : bool
        Whether the grid contains the origin; the radial stencils then run
        through it to the antipodal point (see :meth:`ball`).

    Examples
    --------
    The spherical harmonics are eigenfunctions of the Laplacian on the
    sphere:

    >>> import numpy as np
    >>> from findiff import SphericalGrid
    >>> grid = SphericalGrid(np.linspace(1, 2, 9), n_theta=32, n_phi=64, acc=4)
    >>> Y = np.sin(grid.Theta) * np.cos(grid.Theta) * np.cos(grid.Phi)  # l = 2
    >>> error = grid.laplacian()(Y) + 6 * Y / grid.R**2
    >>> bool(np.abs(error).max() < 1e-3)
    True

    .. versionadded:: 0.17.0
    """

    _names = ("r", "theta", "phi")

    def __init__(
        self,
        r: Any,
        n_theta: int,
        n_phi: int,
        acc: int = 2,
        origin: bool = False,
    ) -> None:
        self.r = _radii(r, origin)
        _check_count(n_theta, "n_theta", 2)
        _check_count(n_phi, "n_phi", 4)
        _check_acc(acc)
        if n_phi % 2:
            raise ValueError(
                "The stencils over the poles need an even number of azimuths, so "
                "that each has its opposite; got n_phi=%d." % n_phi
            )
        self.acc = acc
        self.origin = bool(origin)
        self.theta = (np.arange(n_theta) + 0.5) * np.pi / n_theta
        self.phi = 2 * np.pi * np.arange(n_phi) / n_phi
        self.shape = (len(self.r), n_theta, n_phi)
        self.R, self.Theta, self.Phi = np.meshgrid(
            self.r, self.theta, self.phi, indexing="ij"
        )
        self.X = self.R * np.sin(self.Theta) * np.cos(self.Phi)
        self.Y = self.R * np.sin(self.Theta) * np.sin(self.Phi)
        self.Z = self.R * np.cos(self.Theta)
        self._cache: dict[Any, Any] = {}

    @classmethod
    def ball(
        cls, radius: float, n_r: int, n_theta: int, n_phi: int, acc: int = 2
    ) -> SphericalGrid:
        """A grid of the whole ball of radius `radius`, origin included (the
        radii as in :meth:`PolarGrid.disk`)."""
        return cls(_origin_radii(radius, n_r), n_theta, n_phi, acc=acc, origin=True)

    def __repr__(self) -> str:
        return "SphericalGrid(shape=%r, acc=%d, origin=%s)" % (
            self.shape,
            self.acc,
            self.origin,
        )

    def _matrix(self, axis, order, parity=1.0):
        # parity: (radial, polar) signs of the continued values, or one sign
        key = (axis, order, parity)
        if key not in self._cache:
            n_theta, n_phi = self.shape[1], self.shape[2]
            index = np.arange(int(np.prod(self.shape))).reshape(self.shape)
            opposite = np.roll(index, -(n_phi // 2), axis=2)
            if axis == 0:
                antipode = opposite[:, ::-1, :]
                self._cache[key] = _radial(self, order, parity, antipode)
            elif axis == 1:
                line = _circle_matrix(2 * n_theta, order, self.acc)
                positions = np.concatenate(
                    [np.arange(n_theta), np.arange(n_theta)[::-1]]
                )
                flipped = np.arange(2 * n_theta) >= n_theta
                self._cache[key] = _folded(
                    line,
                    np.arange(n_theta),
                    positions,
                    flipped,
                    self.shape,
                    1,
                    opposite,
                    parity,
                )
            else:
                line = _circle_matrix(n_phi, order, self.acc)
                self._cache[key] = _along_axis(line, self.shape, 2)
        return self._cache[key]

    def gradient(self, f: Any) -> np.ndarray:
        r"""The gradient :math:`(\partial_r f, \frac1r \partial_\theta f,
        \frac{1}{r \sin\theta} \partial_\varphi f)`, with the components
        along the first axis."""
        f = self._check_scalar(f)
        return np.array(
            [
                self._apply(0, f),
                self._apply(1, f) / self.R,
                self._apply(2, f) / (self.R * np.sin(self.Theta)),
            ]
        )

    def divergence(self, components: Sequence[Any]) -> np.ndarray:
        r"""The divergence :math:`\frac{1}{r^2} \partial_r (r^2 F_r) +
        \frac{1}{r \sin\theta} \partial_\theta (\sin\theta\, F_\theta) +
        \frac{1}{r \sin\theta} \partial_\varphi F_\varphi` of a vector
        field."""
        F_r, F_theta, F_phi = _check_vector(components, 3, self.shape)
        R, sin, cot = self.R, np.sin(self.Theta), 1 / np.tan(self.Theta)
        return (
            self._apply(0, F_r, -1.0)
            + 2 * F_r / R
            + (self._apply(1, F_theta, -1.0) + cot * F_theta) / R
            + self._apply(2, F_phi) / (R * sin)
        )

    def curl(self, components: Sequence[Any]) -> np.ndarray:
        r"""The curl of a vector field, with the components
        :math:`(e_r, e_\theta, e_\varphi)` along the first axis."""
        F_r, F_theta, F_phi = _check_vector(components, 3, self.shape)
        R, sin, cot = self.R, np.sin(self.Theta), 1 / np.tan(self.Theta)
        return np.array(
            [
                (self._apply(1, F_phi, -1.0) + cot * F_phi) / R
                - self._apply(2, F_theta) / (R * sin),
                self._apply(2, F_r) / (R * sin)
                - self._apply(0, F_phi, -1.0)
                - F_phi / R,
                self._apply(0, F_theta, 1.0) + F_theta / R - self._apply(1, F_r) / R,
            ]
        )

    def laplacian(self) -> GridOperator:
        r"""The Laplacian :math:`\frac{1}{r^2} \partial_r (r^2 \partial_r) +
        \frac{1}{r^2 \sin\theta} \partial_\theta (\sin\theta\,
        \partial_\theta) + \frac{1}{r^2 \sin^2\theta} \partial_\varphi^2` as
        an operator."""
        R = self.R.reshape(-1)
        Theta = self.Theta.reshape(-1)
        matrix = (
            self._matrix(0, 2)
            + sparse.diags(2 / R) @ self._matrix(0, 1)
            + sparse.diags(1 / R**2)
            @ (
                self._matrix(1, 2)
                + sparse.diags(1 / np.tan(Theta)) @ self._matrix(1, 1)
                + sparse.diags(1 / np.sin(Theta) ** 2) @ self._matrix(2, 2)
            )
        )
        return GridOperator(matrix, self.shape, "SphericalGrid.laplacian()")


def _radial(grid, order, parity, partner):
    """The radial derivative on a grid, through the origin if it has one."""
    r = grid.r
    n = len(r)
    if not grid.origin:
        return _along_axis(_line_matrix(r, order, grid.acc), grid.shape, 0)
    line = _line_matrix(np.concatenate([-r[::-1], r]), order, grid.acc)
    positions = np.concatenate([np.arange(n)[::-1], np.arange(n)])
    flipped = np.arange(2 * n) < n
    return _folded(
        line, np.arange(n, 2 * n), positions, flipped, grid.shape, 0, partner, parity
    )
