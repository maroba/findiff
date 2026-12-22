"""Derivatives on curvilinear grids.

A curvilinear (body-fitted) grid is the image of a uniform grid under a
smooth mapping: each grid point has computational coordinates (the indices,
times a spacing) and physical coordinates x_i(xi). Derivatives with respect
to the physical coordinates follow from the chain rule with the metric terms
d xi_j / d x_i, which are computed from the grid itself with finite
differences.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np

from findiff.findiff import GridSizeError
from findiff.interface import Diff, Interpolation
from findiff.operators import Expression


def _per_axis(value, ndim, name, check):
    if isinstance(value, (list, tuple)):
        values = list(value)
        if len(values) != ndim:
            raise ValueError(
                "`%s` must have one entry for each of the %d axes, got %r."
                % (name, ndim, value)
            )
    else:
        values = [value] * ndim
    for v in values:
        check(v)
    return values


def _check_spacing(h):
    if isinstance(h, bool) or not isinstance(h, numbers.Real) or not h > 0:
        raise ValueError("The spacings must be positive numbers, got %r." % (h,))


def _check_periodic(p):
    if not isinstance(p, (bool, np.bool_)):
        raise TypeError("`periodic` must be True or False, got %r." % (p,))


class CurvilinearGrid:
    r"""A grid that is the image of a uniform grid under a smooth mapping.

    The grid points have computational coordinates
    :math:`\xi_j` (uniform, along the axes of the arrays) and physical
    coordinates :math:`x_i(\xi)`, given as arrays. Derivatives with respect
    to the physical coordinates follow from the chain rule,

    .. math::

        \frac{\partial}{\partial x_i}
        = \sum_j \frac{\partial \xi_j}{\partial x_i} \frac{\partial}{\partial \xi_j},

    where the metric terms :math:`\partial \xi_j / \partial x_i` are the
    inverse of the Jacobian matrix :math:`\partial x_i / \partial \xi_j`,
    which is computed from the coordinate arrays with finite differences
    of the same accuracy order.

    Parameters
    ----------
    coords : list of arrays
        The physical coordinates of the grid points, one array for each
        dimension, all of the shape of the grid (for example ``[X, Y]``
        with ``X = R * np.cos(Phi)``, ``Y = R * np.sin(Phi)`` for a polar
        grid).
    h : float or list of float
        The spacings of the computational coordinates. They cancel out in
        all results, so the default 1 (the indices) is fine; other values
        only change :attr:`jacobian`.
    acc : int
        The accuracy order of all derivatives, including the metric terms.
        From ``acc=4`` on, :meth:`laplacian` is one order less accurate on
        the ``acc - 1`` grid lines next to a boundary that is not periodic.
    periodic : bool or list of bool
        Whether the grid is periodic along each computational axis, like the
        angle of a polar grid. The physical coordinates must then be
        periodic functions along that axis.

    Examples
    --------
    An annulus in polar coordinates:

        >>> import numpy as np
        >>> from findiff import CurvilinearGrid
        >>> r = np.linspace(1, 2, 41)
        >>> phi = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        >>> R, Phi = np.meshgrid(r, phi, indexing="ij")
        >>> grid = CurvilinearGrid([R * np.cos(Phi), R * np.sin(Phi)],
        ...                        acc=4, periodic=[False, True])
        >>> X, Y = grid.coords
        >>> f = X**2 * Y
        >>> d_dx = grid.diff(0)
        >>> bool(np.abs(d_dx(f) - 2 * X * Y).max() < 1e-3)
        True
    """

    def __init__(
        self,
        coords: Sequence[Any],
        h: float | Sequence[float] = 1.0,
        acc: int = 2,
        periodic: bool | Sequence[bool] = False,
    ) -> None:
        try:
            arrays = [np.asarray(c, dtype=float) for c in coords]
        except (TypeError, ValueError):
            raise TypeError(
                "`coords` must be a list of arrays with the physical "
                "coordinates, one for each dimension."
            ) from None
        ndim = len(arrays)
        if ndim == 0 or any(a.shape != arrays[0].shape for a in arrays):
            raise ValueError(
                "`coords` must be a list of arrays of the same shape, one for "
                "each dimension."
            )
        if arrays[0].ndim != ndim:
            raise ValueError(
                "A grid in %d dimensions needs coordinate arrays with %d axes, "
                "got arrays of shape %r." % (ndim, ndim, arrays[0].shape)
            )
        self.coords = arrays
        self.shape = arrays[0].shape
        self.ndim = ndim
        self.h = _per_axis(h, ndim, "h", _check_spacing)
        self.periodic = [
            bool(p) for p in _per_axis(periodic, ndim, "periodic", _check_periodic)
        ]
        self.acc = acc
        self._d_xi = [
            Diff(j, self.h[j], acc=acc, periodic=self.periodic[j]) for j in range(ndim)
        ]

        # the Jacobian matrix dx_i/dxi_j at each point
        jac = np.empty(self.shape + (ndim, ndim))
        for i in range(ndim):
            for j in range(ndim):
                jac[..., i, j] = self._d_xi[j](arrays[i])
        det = np.linalg.det(jac)
        if not np.all(np.isfinite(det)) or np.any(det == 0):
            raise ValueError(
                "The mapping is singular at some grid points (the Jacobian "
                "determinant vanishes): grid lines cross or collapse there."
            )
        if not (np.all(det > 0) or np.all(det < 0)):
            raise ValueError(
                "The Jacobian determinant changes sign: the grid folds over itself."
            )
        self._flux_terms: Any = None
        self.jacobian_matrix = jac
        """The matrix :math:`\\partial x_i / \\partial \\xi_j` at each point,
        an array of the shape of the grid plus (ndim, ndim)."""
        self.jacobian = det
        """The determinant of :attr:`jacobian_matrix`: the volume of a grid
        cell divided by the volume of a computational cell."""
        self.metric = np.linalg.inv(jac)
        """The metric terms :math:`\\partial \\xi_j / \\partial x_i`, as
        ``metric[..., j, i]``."""

    def _flux_metric(self):
        """The Jacobian determinant and the metric terms for the coefficients
        :math:`J g^{jk}` inside the outer derivatives of the Laplacian,
        from differences of the order ``acc + 2``.

        The error of the metric terms of order `acc` is not smooth next to
        a boundary, where the one-sided stencils take over from the centered
        ones. The outer derivative divides this change by the spacing, which
        would cost the Laplacian one order on the lines next to the
        boundary. On a grid too small for the wider stencils, the metric
        terms of order `acc` are used.
        """
        if self._flux_terms is None:
            self._flux_terms = (self.jacobian, self.metric)
            try:
                d_xi = [
                    Diff(j, self.h[j], acc=self.acc + 2, periodic=self.periodic[j])
                    for j in range(self.ndim)
                ]
                jac = np.empty(self.shape + (self.ndim, self.ndim))
                for i in range(self.ndim):
                    for j in range(self.ndim):
                        jac[..., i, j] = d_xi[j](self.coords[i])
            except GridSizeError:
                return self._flux_terms
            det = np.linalg.det(jac)
            # the same demands as on the metric terms of the grid
            if np.all(np.isfinite(det)) and (np.all(det > 0) or np.all(det < 0)):
                self._flux_terms = (det, np.linalg.inv(jac))
        return self._flux_terms

    def _check_shape(self, f):
        if np.shape(f) != self.shape:
            raise ValueError(
                "The array has shape %r, but the grid has shape %r."
                % (np.shape(f), self.shape)
            )

    def diff(self, i: int) -> Expression:
        r"""The first derivative :math:`\partial / \partial x_i` with respect
        to the physical coordinate `i`, as an operator."""
        if isinstance(i, bool) or not isinstance(i, numbers.Integral):
            raise TypeError("The coordinate index must be an integer, got %r." % (i,))
        if not -self.ndim <= i < self.ndim:
            raise ValueError(
                "The grid has %d coordinates, got index %d." % (self.ndim, i)
            )
        result = None
        for j in range(self.ndim):
            term = self.metric[..., j, i] * self._d_xi[j]
            result = term if result is None else result + term
        return result

    def gradient(self, f: Any) -> np.ndarray:
        """The gradient of `f`, an array with the components along the first
        axis."""
        self._check_shape(f)
        return np.array([self.diff(i)(f) for i in range(self.ndim)])

    def divergence(self, components: Sequence[Any]) -> np.ndarray:
        r"""The divergence of a vector field, in conservation form,

        .. math::

            \nabla \cdot F = \frac{1}{J} \sum_j \frac{\partial}{\partial \xi_j}
            \Big( J \sum_i \frac{\partial \xi_j}{\partial x_i} F_i \Big).
        """
        components = [np.asarray(c) for c in components]
        if len(components) != self.ndim:
            raise ValueError(
                "The vector field needs %d components, got %d."
                % (self.ndim, len(components))
            )
        for c in components:
            self._check_shape(c)
        result = np.zeros(self.shape)
        for j in range(self.ndim):
            flux = sum(self.metric[..., j, i] * components[i] for i in range(self.ndim))
            result = result + self._d_xi[j](self.jacobian * flux)
        return result / self.jacobian

    def curl(self, components: Sequence[Any]) -> np.ndarray:
        r"""The curl of a vector field given by its Cartesian components.

        In 2D, the scalar :math:`\partial_x F_y - \partial_y F_x`; in 3D,
        the vector :math:`\nabla \times F` with the components along the
        first axis. The derivatives are those of :meth:`diff`.

        .. versionadded:: 0.17.0
        """
        if self.ndim not in (2, 3):
            raise ValueError(
                "The curl is defined in 2 and 3 dimensions, but the grid has %d."
                % self.ndim
            )
        components = [np.asarray(c) for c in components]
        if len(components) != self.ndim:
            raise ValueError(
                "The vector field needs %d components, got %d."
                % (self.ndim, len(components))
            )
        for c in components:
            self._check_shape(c)
        d = [self.diff(i) for i in range(self.ndim)]
        if self.ndim == 2:
            return d[0](components[1]) - d[1](components[0])
        F_x, F_y, F_z = components
        return np.array(
            [
                d[1](F_z) - d[2](F_y),
                d[2](F_x) - d[0](F_z),
                d[0](F_y) - d[1](F_x),
            ]
        )

    def laplacian(self) -> Expression:
        r"""The Laplacian as an operator, in conservation form,

        .. math::

            \nabla^2 = \frac{1}{J} \sum_{j,k} \frac{\partial}{\partial \xi_j}
            \Big( J g^{jk} \frac{\partial}{\partial \xi_k} \Big),
            \qquad
            g^{jk} = \sum_i \frac{\partial \xi_j}{\partial x_i}
            \frac{\partial \xi_k}{\partial x_i}.

        The terms with :math:`j = k` use differences to the midpoints between
        grid points and back, which gives compact stencils (three points
        along each axis for ``acc=2``) like those of the standard Laplacian;
        the mixed terms use central first derivatives.

        The coefficients :math:`J g^{jk}` are computed with differences of
        the order ``acc + 2`` where the grid has enough points, since the
        outer derivative would turn the error of the metric terms of order
        `acc` into one of order ``acc - 1`` next to a boundary. With
        ``acc=2`` the Laplacian is of second order at all grid points. From
        ``acc=4`` on, the stencils at the first midpoints are one-sided,
        and it is one order less accurate on the ``acc - 1`` grid lines next
        to a boundary that is not periodic; solutions of boundary value
        problems keep the order `acc`.
        """
        n = self.ndim
        jacobian, metric = self._flux_metric()
        result = None
        for j in range(n):
            for k in range(n):
                coef = jacobian * sum(
                    metric[..., j, i] * metric[..., k, i] for i in range(n)
                )
                if j == k:
                    kwargs = {"acc": self.acc, "periodic": self.periodic[j]}
                    to_mid = Interpolation(j, self.h[j], to="midpoints", **kwargs)
                    term = Diff(j, self.h[j], to="nodes", **kwargs) * (
                        to_mid(coef) * Diff(j, self.h[j], to="midpoints", **kwargs)
                    )
                else:
                    term = self._d_xi[j] * (coef * self._d_xi[k])
                result = term if result is None else result + term
        return (1 / self.jacobian) * result
