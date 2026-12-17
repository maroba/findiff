"""WENO: weighted essentially non-oscillatory derivatives.

The fifth order WENO scheme of Jiang and Shu (1996) reconstructs the values
of a function halfway between grid points from three candidate stencils of
three points each, all on the upwind side. Where the function is smooth, the
weighted combination is of fifth order; near a jump, the stencils that cross
it get almost no weight, so the reconstruction does not oscillate. The
derivative is the difference of the reconstructed values on both sides of a
grid point, in conservation form.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from findiff.backend import get_namespace
from findiff.grids import EquidistantAxis, make_axis
from findiff.operators import Expression

# the optimal weights of the three candidate stencils
_IDEAL = (0.1, 0.6, 0.3)


class WENO(Expression):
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
        to the square of the largest absolute value of the function.

    Near a non-periodic boundary, only the candidate stencils that fit into
    the grid are used, and at the boundary points themselves the derivative
    is a one-sided formula of second order.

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
        super().__init__()
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        grid_axis = make_axis(axis, grid, periodic)
        if grid_axis is not None and not isinstance(grid_axis, EquidistantAxis):
            raise NotImplementedError("WENO derivatives need an equidistant grid.")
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
        self.eps = eps

    def __str__(self):
        return "WENO(d/dx%d)" % self.dim

    def set_grid(self, grid: Any) -> None:
        super().set_grid(grid)
        axis = self.grid.get_axis(self.dim)
        if not isinstance(axis, EquidistantAxis):
            raise NotImplementedError("WENO derivatives need an equidistant grid.")
        self._axis = axis

    def _is_linear(self):
        # without a flux, the weights depend on the function, but scaling the
        # function does not change them; the eigenvalues of the linearization
        # are a fair estimate for the stability of time steps
        return self.flux is None

    def matrix(self, shape: Any) -> Any:
        raise TypeError(
            "WENO derivatives are nonlinear and have no matrix. Use them with "
            "an explicit method of TimeDependentPDE, or use upwind stencils, "
            "Diff(..., upwind=...), for a linear operator."
        )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        if self._axis is None:
            raise TypeError(
                "No grid has been set for this derivative. Pass the grid "
                "spacing when creating the WENO object, or call set_grid."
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
                "WENO derivatives need at least %d points along the axis, got %d."
                % (5 if self._axis.periodic else 3, n)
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
        scale = xp.max(xp.abs(f)) if f.size else 0
        eps = self.eps * (scale * scale + 1e-300)
        if self._axis.periodic:
            # interface i + 1/2 for i = 0, ..., n - 1
            values = [xp.roll(f, -k, axis=0) for k in (-2, -1, 0, 1, 2)]
            flux = _reconstruct(values, None, eps, xp)
            return (flux - xp.roll(flux, 1, axis=0)) / h
        n = f.shape[0]
        # interfaces i + 1/2 for i = 0, ..., n - 2; values outside the grid
        # are replaced by the nearest one, and their stencils get no weight
        index = np.arange(n - 1)
        values = [
            xp.take(f, xp.asarray(np.clip(index + k, 0, n - 1)), axis=0)
            for k in (-2, -1, 0, 1, 2)
        ]
        valid = [
            (index - 2 >= 0),
            (index - 1 >= 0),
            (index + 2 <= n - 1),
        ]
        flux = _reconstruct(values, valid, eps, xp)
        interior = (flux[1:] - flux[:-1]) / h
        first = (-3 * f[0] + 4 * f[1] - f[2]) / (2 * h)
        last = (3 * f[-1] - 4 * f[-2] + f[-3]) / (2 * h)
        return xp.concatenate([first[None], interior, last[None]], axis=0)


def _reconstruct(values, valid, eps, xp):
    """The WENO5 value at the interfaces i + 1/2 from the values at
    i - 2, ..., i + 2, with candidate stencils masked by `valid`."""
    fm2, fm1, f0, fp1, fp2 = values
    candidates = (
        (2 * fm2 - 7 * fm1 + 11 * f0) / 6,
        (-fm1 + 5 * f0 + 2 * fp1) / 6,
        (2 * f0 + 5 * fp1 - fp2) / 6,
    )
    smoothness = (
        13 / 12 * (fm2 - 2 * fm1 + f0) ** 2 + 1 / 4 * (fm2 - 4 * fm1 + 3 * f0) ** 2,
        13 / 12 * (fm1 - 2 * f0 + fp1) ** 2 + 1 / 4 * (fm1 - fp1) ** 2,
        13 / 12 * (f0 - 2 * fp1 + fp2) ** 2 + 1 / 4 * (3 * f0 - 4 * fp1 + fp2) ** 2,
    )
    weights = [d / (eps + beta) ** 2 for d, beta in zip(_IDEAL, smoothness)]
    if valid is not None:
        shape = (-1,) + (1,) * (f0.ndim - 1)
        weights = [
            w * xp.asarray(mask.reshape(shape).astype(float))
            for w, mask in zip(weights, valid)
        ]
    total = weights[0] + weights[1] + weights[2]
    return (
        weights[0] * candidates[0]
        + weights[1] * candidates[1]
        + weights[2] * candidates[2]
    ) / total
