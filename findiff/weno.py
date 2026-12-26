"""Non-oscillatory derivatives for advection: WENO, ENO and TVD schemes.

All three reconstruct the values of a function halfway between grid points
from the upwind side and differentiate in conservation form: the derivative
at a grid point is the difference of the reconstructed values on both sides,
divided by the grid spacing. They differ in how they avoid oscillations at
jumps:

- WENO (Jiang and Shu, 1996) weights three candidate stencils of three
  points by their smoothness; of fifth order where the function is smooth.
- ENO (Harten, Engquist, Osher and Chakravarthy, 1987) picks the smoothest
  candidate stencil, by comparing divided differences; of third order, or
  with two points per stencil of second order except at extrema.
- TVD schemes (van Leer, Sweby) limit the slope of a linear reconstruction
  with a flux limiter, so that no new maxima or minima appear; of second
  order except at extrema.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Any

import numpy as np

from findiff.backend import get_namespace
from findiff.grids import EquidistantAxis, make_axis
from findiff.operators import Expression

# the optimal weights of the three candidate stencils
_IDEAL = (0.1, 0.6, 0.3)


class _Reconstruction(Expression):
    """The common part of WENO, ENO and TVD derivatives: the grid, the
    direction of the flow, flux splitting for conservation laws, the
    boundary and the conservation form. Subclasses reconstruct the values at
    the interfaces in `_interface`."""

    _kind = ""

    def __init__(
        self,
        axis: int = 0,
        grid: Any = None,
        periodic: bool = False,
        upwind: float = 1,
        flux: Callable[[Any], Any] | None = None,
        speed: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        grid_axis = make_axis(axis, grid, periodic)
        if grid_axis is not None and not isinstance(grid_axis, EquidistantAxis):
            raise NotImplementedError(
                "%s derivatives need an equidistant grid." % self._kind
            )
        if (flux is None) != (speed is None):
            raise ValueError("`flux` and `speed` must be given together.")
        if isinstance(upwind, bool) or not np.isscalar(upwind) or upwind == 0:
            raise ValueError(
                "`upwind` must be a positive or negative number, got %r." % (upwind,)
            )
        self.dim = axis
        self._axis = grid_axis
        self.upwind = upwind
        self.flux = flux
        self.speed = speed

    def __str__(self):
        return "%s(d/dx%d)" % (self._kind, self.dim)

    def set_grid(self, grid: Any) -> None:
        super().set_grid(grid)
        axis = self.grid.get_axis(self.dim)
        if not isinstance(axis, EquidistantAxis):
            raise NotImplementedError(
                "%s derivatives need an equidistant grid." % self._kind
            )
        self._axis = axis

    def _is_linear(self):
        # without a flux, the reconstruction depends on the function, but
        # scaling the function does not change it; the eigenvalues of the
        # linearization are a fair estimate for the stability of time steps
        return self.flux is None

    def matrix(self, shape: Any) -> Any:
        raise TypeError(
            "%s derivatives are nonlinear and have no matrix. Use them with "
            "an explicit method of TimeDependentPDE, or use upwind stencils, "
            "Diff(..., upwind=...), for a linear operator." % self._kind
        )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        if self._axis is None:
            raise TypeError(
                "No grid has been set for this derivative. Pass the grid "
                "spacing when creating the %s object, or call set_grid." % self._kind
            )
        xp = get_namespace(f)
        f = xp.asarray(f)
        if f.dtype.kind in "biu":
            f = f.astype(float)
        axis = self.dim if self.dim >= 0 else self.dim + f.ndim
        if not 0 <= axis < f.ndim:
            raise ValueError(
                "Cannot differentiate along axis %d of an array with %d "
                "dimension%s." % (self.dim, f.ndim, "" if f.ndim == 1 else "s")
            )
        n = f.shape[axis]
        if n < 3 or (self._axis.periodic and n < 5):
            raise ValueError(
                "%s derivatives need at least %d points along the axis, got %d."
                % (self._kind, 5 if self._axis.periodic else 3, n)
            )
        f = xp.moveaxis(f, axis, 0)
        if self.flux is None:
            result = self._derivative(f, 1 if self.upwind > 0 else -1)
        else:
            flux = self.flux(f)
            alpha = xp.max(xp.abs(self.speed(f)))
            result = self._derivative(0.5 * (flux + alpha * f), 1) + self._derivative(
                0.5 * (flux - alpha * f), -1
            )
        return xp.moveaxis(result, 0, axis)

    def _derivative(self, f, side):
        """The derivative along axis 0 with stencils from the left
        (side = 1) or from the right (side = -1)."""
        xp = get_namespace(f)
        h = self._axis.spacing
        if side < 0:
            # the mirror image: reverse the axis, differentiate, reverse back
            return -xp.flip(self._derivative(xp.flip(f, axis=0), 1), axis=0)
        scale = _variation(f, xp)
        if self._axis.periodic:
            # interface i + 1/2 for i = 0, ..., n - 1
            values = [xp.roll(f, -k, axis=0) for k in (-2, -1, 0, 1, 2)]
            flux = self._interface(values, None, scale, xp)
            return (flux - xp.roll(flux, 1, axis=0)) / h
        n = f.shape[0]
        # interfaces i + 1/2 for i = 0, ..., n - 2; values outside the grid
        # are replaced by the nearest one and marked as missing
        index = np.arange(n - 1)
        values = [
            xp.take(f, xp.asarray(np.clip(index + k, 0, n - 1)), axis=0)
            for k in (-2, -1, 0, 1, 2)
        ]
        shape = (-1,) + (1,) * (f.ndim - 1)
        exists = {k: (index + k >= 0) & (index + k <= n - 1) for k in (-2, -1, 1, 2)}
        exists = {k: v.reshape(shape) for k, v in exists.items()}
        flux = self._interface(values, exists, scale, xp)
        interior = (flux[1:] - flux[:-1]) / h
        first = (-3 * f[0] + 4 * f[1] - f[2]) / (2 * h)
        last = (3 * f[-1] - 4 * f[-2] + f[-3]) / (2 * h)
        return xp.concatenate([first[None], interior, last[None]], axis=0)

    def _interface(self, values, exists, scale, xp):  # pragma: no cover
        """The values at the interfaces i + 1/2 from the values at
        i - 2, ..., i + 2 (for a flow from the left). `exists` tells for the
        offsets -2, -1, 1, 2 whether the point lies on the grid (None on
        periodic grids)."""
        raise NotImplementedError


def _variation(f, xp):
    """The size of the variation of the data: the largest minus the
    smallest value, which does not change if a constant is added to the
    data. Variations at the level of rounding errors, 1e-10 times the
    largest absolute value, count as none."""
    if not f.size:
        return 0
    parts = (xp.real(f), xp.imag(f)) if f.dtype.kind == "c" else (f,)
    spread = xp.max(parts[0]) - xp.min(parts[0])
    for part in parts[1:]:
        spread = xp.maximum(spread, xp.max(part) - xp.min(part))
    return xp.maximum(spread, 1e-10 * xp.max(xp.abs(f)))


class WENO(_Reconstruction):
    """The first derivative with the fifth order WENO scheme.

    WENO derivatives are made for advection problems with steep fronts and
    shocks: they are of fifth order where the function is smooth and do not
    oscillate at jumps. Unlike other operators, they are nonlinear, so they
    have no matrix; they can be applied to arrays and used with the explicit
    methods of :class:`~findiff.TimeDependentPDE`.

    Parameters
    ----------
    axis : int
        The axis along which to differentiate.
    grid : float or GridAxis
        The grid spacing (WENO needs an equidistant grid).
    periodic : bool
        Whether the grid is periodic along `axis`.
    upwind : number
        The direction of the flow: positive (default) if it comes from
        smaller coordinates. Only its sign matters. Ignored with `flux`.
    flux : callable, optional
        For conservation laws u_t + F(u)_x = 0: the flux F. The operator
        then returns the derivative of F(u), with the flux split into parts
        that move to the right and to the left (Lax-Friedrichs splitting).
        Requires `speed`.
    speed : callable, optional
        The derivative F' of the flux; its largest absolute value over the
        array is the speed in the flux splitting.
    eps : float
        Keeps the weights finite where the function is constant, relative
        to the square of the variation of the function: its largest minus
        its smallest value over the array. Adding a constant to the
        function does not change the weights. Must be positive and finite.

    Near a non-periodic boundary, only the candidate stencils that fit into
    the grid are used, and at the boundary points themselves the derivative
    is a one-sided formula of second order.

    See also :class:`ENO` and :class:`TVD`.

    Examples
    --------
        >>> import numpy as np
        >>> from findiff import WENO
        >>> x = np.linspace(0, 1, 101)
        >>> step = np.where(x < 0.5, 1.0, 0.0)
        >>> d_dx = WENO(0, x[1] - x[0])
        >>> bool(np.abs(d_dx(step)[:45]).max() < 1e-12)  # no wiggles
        True
    """

    _kind = "WENO"

    def __init__(
        self,
        axis: int = 0,
        grid: Any = None,
        periodic: bool = False,
        upwind: float = 1,
        flux: Callable[[Any], Any] | None = None,
        speed: Callable[[Any], Any] | None = None,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__(axis, grid, periodic, upwind, flux, speed)
        if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, numbers.Real):
            raise ValueError("`eps` must be a positive finite number, got %r." % (eps,))
        try:
            eps_value = float(eps)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "`eps` must be a positive finite number, got %r." % (eps,)
            ) from None
        if not math.isfinite(eps_value) or eps_value <= 0:
            raise ValueError("`eps` must be a positive finite number, got %r." % (eps,))
        self.eps = eps_value

    def _interface(self, values, exists, scale, xp):
        valid = None if exists is None else (exists[-2], exists[-1], exists[2])
        return _reconstruct(values, valid, self.eps, xp, scale)


def _candidates(values):
    """The three reconstructions of third order at i + 1/2 from the stencils
    i-2..i, i-1..i+1 and i..i+2."""
    fm2, fm1, f0, fp1, fp2 = values
    return (
        (2 * fm2 - 7 * fm1 + 11 * f0) / 6,
        (-fm1 + 5 * f0 + 2 * fp1) / 6,
        (2 * f0 + 5 * fp1 - fp2) / 6,
    )


def _reconstruct(values, valid, eps, xp, scale=1.0):
    """The WENO5 value at the interfaces i + 1/2 from the values at
    i - 2, ..., i + 2, with candidate stencils masked by `valid`.

    The smoothness is measured in units of `scale`, the size of the
    variation of the data, so that `eps` is relative to it and the squares
    of small data do not underflow; data that vanish have the scale 0."""
    candidates = _candidates(values)
    unit = xp.where(scale > 0, scale, 1.0)
    fm2, fm1, f0, fp1, fp2 = [value / unit for value in values]
    smoothness = (
        13 / 12 * (fm2 - 2 * fm1 + f0) ** 2 + 1 / 4 * (fm2 - 4 * fm1 + 3 * f0) ** 2,
        13 / 12 * (fm1 - 2 * f0 + fp1) ** 2 + 1 / 4 * (fm1 - fp1) ** 2,
        13 / 12 * (f0 - 2 * fp1 + fp2) ** 2 + 1 / 4 * (3 * f0 - 4 * fp1 + fp2) ** 2,
    )
    log_weights = [
        math.log(d) - 2 * xp.log(eps + beta) for d, beta in zip(_IDEAL, smoothness)
    ]
    if valid is not None:
        log_weights = [
            xp.where(xp.asarray(mask.astype(bool)), log_weight, -np.inf)
            for log_weight, mask in zip(log_weights, valid)
        ]
    max_log = xp.maximum(
        xp.real(log_weights[0]),
        xp.maximum(xp.real(log_weights[1]), xp.real(log_weights[2])),
    )
    weights = [xp.exp(log_weight - max_log) for log_weight in log_weights]
    total = weights[0] + weights[1] + weights[2]
    return (
        weights[0] * candidates[0]
        + weights[1] * candidates[1]
        + weights[2] * candidates[2]
    ) / total


class ENO(_Reconstruction):
    r"""The first derivative with the ENO scheme of order 2 or 3.

    ENO (essentially non-oscillatory) schemes reconstruct the values between
    grid points from the smoothest of several candidate stencils on the
    upwind side, chosen point by point by comparing divided differences. At
    a jump, they take the stencil on the smooth side, so they do not
    oscillate. Where the function is smooth, ``order=3`` is of third order,
    also at extrema. ``order=2`` is of second order where the function is
    monotone, and in the mean, but of first order at smooth extrema: where
    the choice of the stencil changes, the derivative is off by
    :math:`h |f''| / 2`. WENO, which combines the candidates of ENO3 with
    weights, is of fifth order where the function is smooth. Like WENO, ENO
    schemes are nonlinear and have no matrix.

    Parameters
    ----------
    axis, grid, periodic, upwind, flux, speed
        As for :class:`WENO`.
    order : int
        The order of the reconstruction: 2 (lines through two points) or
        3 (parabolas through three points).

    Examples
    --------
        >>> import numpy as np
        >>> from findiff import ENO
        >>> x = np.linspace(0, 1, 101)
        >>> step = np.where(x < 0.5, 1.0, 0.0)
        >>> d_dx = ENO(0, x[1] - x[0], order=3)
        >>> bool(np.abs(d_dx(step)[:48]).max() < 1e-12)  # no wiggles
        True
    """

    _kind = "ENO"

    def __init__(
        self,
        axis: int = 0,
        grid: Any = None,
        periodic: bool = False,
        upwind: float = 1,
        flux: Callable[[Any], Any] | None = None,
        speed: Callable[[Any], Any] | None = None,
        order: int = 3,
    ) -> None:
        if isinstance(order, bool) or order not in (2, 3):
            raise ValueError("ENO schemes are of order 2 or 3, got %r." % (order,))
        self.order = int(order)
        super().__init__(axis, grid, periodic, upwind, flux, speed)

    def __str__(self):
        return "ENO%d(d/dx%d)" % (self.order, self.dim)

    def _interface(self, values, exists, scale, xp):
        fm2, fm1, f0, fp1, fp2 = values
        # first stage: the two-point stencil i-1..i or i..i+1 with the
        # smaller first difference
        left = xp.abs(f0 - fm1) <= xp.abs(fp1 - f0)
        if exists is not None:
            left = left & xp.asarray(exists[-1])
        if self.order == 2:
            return xp.where(left, (3 * f0 - fm1) / 2, (f0 + fp1) / 2)
        # second stage: extend by one point to the side with the smaller
        # second difference
        second = (fm2 - 2 * fm1 + f0, fm1 - 2 * f0 + fp1, f0 - 2 * fp1 + fp2)
        far_left = xp.abs(second[0]) <= xp.abs(second[1])
        far_right = xp.abs(second[2]) < xp.abs(second[1])
        if exists is not None:
            far_left = far_left & xp.asarray(exists[-2])
            middle_possible = xp.asarray(exists[-1])
            far_right = (far_right | ~middle_possible) & xp.asarray(exists[2])
        candidates = _candidates(values)
        from_left = xp.where(far_left, candidates[0], candidates[1])
        from_right = xp.where(far_right, candidates[2], candidates[1])
        return xp.where(left, from_left, from_right)


def _limiter_function(limiter):
    """The flux limiter phi(r), from its name or a callable."""
    if callable(limiter):
        return limiter
    key = str(limiter).lower().replace(" ", "").replace("_", "").replace("-", "")
    try:
        return _LIMITERS[key]
    except KeyError:
        raise ValueError(
            "Unknown limiter %r. Use one of 'minmod', 'van Leer', 'MC', "
            "'superbee', or a function phi(r)." % (limiter,)
        ) from None


def _minmod(r):
    xp = get_namespace(r)
    return xp.maximum(0, xp.minimum(1, r))


def _van_leer(r):
    xp = get_namespace(r)
    return (r + xp.abs(r)) / (1 + xp.abs(r))


def _monotonized_central(r):
    xp = get_namespace(r)
    return xp.maximum(0, xp.minimum(xp.minimum(2 * r, (1 + r) / 2), 2))


def _superbee(r):
    xp = get_namespace(r)
    return xp.maximum(xp.maximum(0, xp.minimum(2 * r, 1)), xp.minimum(r, 2))


_LIMITERS: dict[str, Callable[[Any], Any]] = {
    "minmod": _minmod,
    "vanleer": _van_leer,
    "mc": _monotonized_central,
    "superbee": _superbee,
}


class TVD(_Reconstruction):
    r"""The first derivative of a TVD scheme with a flux limiter.

    The values between grid points are reconstructed linearly from the
    upwind side, :math:`f_{i+1/2} = f_i + \tfrac12 \phi(r_i)(f_{i+1} -
    f_i)`, with the ratio of consecutive differences :math:`r_i = (f_i -
    f_{i-1}) / (f_{i+1} - f_i)`. The limiter :math:`\phi` reduces the slope
    near jumps and extrema, so that the total variation of the solution
    does not grow: no new maxima or minima appear. Where the function is
    smooth and monotone, the scheme is of second order; at extrema, of
    first. Like WENO, TVD derivatives are nonlinear and have no matrix.

    Parameters
    ----------
    axis, grid, periodic, upwind, flux, speed
        As for :class:`WENO`.
    limiter : str or callable
        The flux limiter: ``"minmod"`` (the most diffusive), ``"van Leer"``
        (default), ``"MC"`` (monotonized central) or ``"superbee"`` (the
        least diffusive, which steepens smooth fronts), or a function
        ``phi(r)`` of an array. For a TVD scheme, ``phi(r)`` must be zero
        for ``r <= 0`` and lie between 0 and ``min(2 r, 2)``.

    Examples
    --------
        >>> import numpy as np
        >>> from findiff import TVD
        >>> x = np.linspace(0, 1, 101)
        >>> step = np.where(x < 0.5, 1.0, 0.0)
        >>> d_dx = TVD(0, x[1] - x[0], limiter="minmod")
        >>> bool(np.abs(d_dx(step)[:48]).max() < 1e-12)  # no wiggles
        True
    """

    _kind = "TVD"

    def __init__(
        self,
        axis: int = 0,
        grid: Any = None,
        periodic: bool = False,
        upwind: float = 1,
        flux: Callable[[Any], Any] | None = None,
        speed: Callable[[Any], Any] | None = None,
        limiter: str | Callable[[Any], Any] = "van Leer",
    ) -> None:
        self._phi = _limiter_function(limiter)
        self.limiter = limiter
        super().__init__(axis, grid, periodic, upwind, flux, speed)

    def __str__(self):
        name = self.limiter if isinstance(self.limiter, str) else "custom"
        return "TVD[%s](d/dx%d)" % (name, self.dim)

    def _interface(self, values, exists, scale, xp):
        _, fm1, f0, fp1, _ = values
        upstream = f0 - fm1
        downstream = fp1 - f0
        flat = downstream == 0
        ratio = upstream / xp.where(flat, 1.0, downstream)
        # where the downstream difference vanishes, phi(r) * 0 = 0 for
        # every bounded limiter
        slope = xp.where(flat, 0.0, self._phi(ratio) * downstream)
        if exists is not None:
            # without a point upstream, the slope is the downstream
            # difference, as in the ENO stencil choice
            slope = xp.where(xp.asarray(exists[-1]), slope, downstream)
        return f0 + 0.5 * slope
