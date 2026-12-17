"""Perfectly matched layers: boundaries that absorb outgoing waves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .operators import Expression


class PML:
    r"""Perfectly matched layers (PML) at the boundaries of a rectangular
    grid, which absorb outgoing waves.

    A layer of width :math:`d` along an axis carries the absorption profile

    .. math::

        \sigma(\xi) = \sigma_{\max} \left(\frac{\xi}{d}\right)^m,
        \qquad
        \sigma_{\max} = \frac{(m + 1) \ln(1/R)}{2 d},

    where :math:`\xi` is the depth into the layer. A wave that crosses the
    layer, is reflected at the outer boundary and crosses it again returns
    with the amplitude :math:`R`, the nominal ``reflection``.

    **Frequency domain.** For the Helmholtz equation
    :math:`\nabla^2 u + k^2 u = f` (time dependence :math:`e^{-i\omega t}`,
    outgoing waves :math:`e^{ikr}`), the coordinates are stretched into the
    complex plane, :math:`\partial_x \to \frac{1}{s(x)} \partial_x` with
    :math:`s = 1 + i\sigma / k`. Inside the layer, outgoing waves decay
    without reflection at the interface: the layer is *perfectly matched*
    (up to discretization errors). :meth:`laplacian` gives the stretched
    Laplacian; use it with zero Dirichlet conditions at the outer boundary.

    **Time domain.** For the wave equation, :meth:`damping` gives the
    damping coefficient :math:`\gamma = 2c\sigma` of an absorbing layer
    (a *sponge*), :math:`u_{tt} = c^2 \nabla^2 u - \gamma u_t`, to pass as
    ``damping=`` to :class:`~findiff.TimeDependentPDE`. Short waves decay
    in it as in the PML; long waves, whose wavelength is comparable to the
    width of the layer, are partly reflected by the change of the damping.

    Parameters
    ----------
    coords : 1D array or sequence of 1D arrays
        The coordinates of the grid points along each axis, equidistant or
        not.
    width : float, pair or sequence
        The width of the layers, in units of the coordinates. A number puts
        layers of this width at both ends of every axis; a pair
        ``(left, right)`` gives the widths at the two ends (0 for no layer).
        For several axes, a sequence with a number or a pair for each axis.
    reflection : float
        The nominal reflection coefficient :math:`R` of the layers.
    order : float
        The exponent :math:`m` of the profile. 2 or 3 work well.

    Examples
    --------
    A point source in two dimensions, with layers of width 1 around the
    square :math:`[-4, 4]^2`:

    >>> import numpy as np
    >>> from findiff import PDE, PML, BoundaryConditions
    >>> x = np.linspace(-4, 4, 161)
    >>> pml = PML([x, x], width=1.0)
    >>> k = 6.0
    >>> bc = BoundaryConditions((161, 161))
    >>> bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0
    >>> f = np.zeros((161, 161), dtype=complex)
    >>> f[80, 80] = 1 / (x[1] - x[0]) ** 2
    >>> u = PDE(pml.laplacian(k) + k**2, f, bc).solve()
    """

    def __init__(
        self,
        coords: ArrayLike | Sequence[ArrayLike],
        width: float | Sequence[Any],
        reflection: float = 1.0e-6,
        order: float = 2,
    ) -> None:
        if isinstance(coords, np.ndarray) and coords.ndim == 1:
            coords = [coords]
        elif not isinstance(coords, (list, tuple)):
            raise TypeError(
                "`coords` must be a 1D array or a sequence of 1D arrays, got %r."
                % (type(coords).__name__,)
            )
        self.coords = [np.asarray(c, dtype=float) for c in coords]
        for c in self.coords:
            if c.ndim != 1 or len(c) < 3 or not np.all(np.diff(c) > 0):
                raise ValueError(
                    "Each coordinate array must be one-dimensional, increasing "
                    "and have at least 3 points."
                )
        if not 0 < reflection < 1:
            raise ValueError("`reflection` must lie between 0 and 1.")
        if order < 0:
            raise ValueError("`order` must not be negative.")
        self.reflection = float(reflection)
        self.order = float(order)
        self.shape = tuple(len(c) for c in self.coords)
        self.widths = self._parse_widths(width)

        sigma, slope = [], []
        for c, (left, right) in zip(self.coords, self.widths):
            s, ds = np.zeros_like(c), np.zeros_like(c)
            for thickness, depth, sign in (
                (left, (c[0] + left) - c, -1.0),
                (right, c - (c[-1] - right), 1.0),
            ):
                if thickness == 0:
                    continue
                inside = depth > 0
                xi = depth[inside] / thickness
                peak = (order + 1) * np.log(1 / reflection) / (2 * thickness)
                s[inside] += peak * xi**order
                if order > 0:
                    ds[inside] += sign * peak * order * xi ** (order - 1) / thickness
            sigma.append(s)
            slope.append(ds)
        self._sigma = sigma
        self._slope = slope

    def _parse_widths(self, width):
        ndim = len(self.coords)
        if np.isscalar(width):
            per_axis = [width] * ndim
        else:
            per_axis = list(width)
            if (
                ndim == 1
                and len(per_axis) == 2
                and all(np.isscalar(w) for w in per_axis)
            ):
                per_axis = [tuple(per_axis)]
            if len(per_axis) != ndim:
                raise ValueError(
                    "`width` needs a number or a pair (left, right) for each of "
                    "the %d axes, got %d entries." % (ndim, len(per_axis))
                )
        widths = []
        for c, w in zip(self.coords, per_axis):
            pair = (w, w) if np.isscalar(w) else tuple(w)
            if len(pair) != 2:
                raise ValueError("A width must be a number or a pair (left, right).")
            left, right = (float(p) for p in pair)
            if left < 0 or right < 0:
                raise ValueError("The widths of the layers must not be negative.")
            if left + right >= c[-1] - c[0]:
                raise ValueError(
                    "The layers (%g and %g wide) leave no interior in an axis of "
                    "length %g." % (left, right, c[-1] - c[0])
                )
            widths.append((left, right))
        return widths

    def _along(self, values, axis):
        """A 1D array along `axis`, broadcast to the shape of the grid."""
        index = [np.newaxis] * len(self.shape)
        index[axis] = slice(None)
        return np.broadcast_to(values[tuple(index)], self.shape).copy()

    def _diff(self, axis, order, acc):
        from .interface import Diff

        c = self.coords[axis]
        steps = np.diff(c)
        if np.allclose(steps, steps[0], rtol=1e-10, atol=0):
            d = Diff(axis, float(steps[0]), acc=acc)
        else:
            d = Diff(axis, c, acc=acc)
        return d if order == 1 else d**order

    @property
    def sigma(self) -> list[np.ndarray]:
        """The absorption profile :math:`\\sigma` along each axis (1D
        arrays, zero outside the layers)."""
        return [s.copy() for s in self._sigma]

    @property
    def interior(self) -> np.ndarray:
        """A boolean array with the shape of the grid, True at the points
        outside the layers."""
        mask = np.ones(self.shape, dtype=bool)
        for axis, s in enumerate(self._sigma):
            mask &= self._along(s == 0, axis)
        return mask

    def stretch(self, wavenumber: float) -> list[np.ndarray]:
        """The complex stretching factors :math:`s = 1 + i\\sigma/k` along
        each axis (1D arrays)."""
        k = self._check_wavenumber(wavenumber)
        return [1 + 1j * s / k for s in self._sigma]

    def diff(self, axis: int, wavenumber: float, acc: int = 2) -> Expression:
        """The stretched first derivative :math:`\\frac{1}{s}\\partial` along
        `axis`, a findiff operator."""
        self._check_axis(axis)
        s = self.stretch(wavenumber)[axis]
        return self._along(1 / s, axis) * self._diff(axis, 1, acc)

    def laplacian(self, wavenumber: float, acc: int = 2) -> Expression:
        """The stretched Laplacian :math:`\\sum_j \\frac{1}{s_j}\\partial_j
        \\frac{1}{s_j}\\partial_j`, a findiff operator. Along each axis it is
        :math:`\\frac{1}{s^2}\\partial^2 - \\frac{s'}{s^3}\\partial` with the
        exact derivative :math:`s' = i\\sigma'/k`, which keeps the compact
        stencil of the second derivative."""
        k = self._check_wavenumber(wavenumber)
        total = None
        for axis in range(len(self.shape)):
            second = self._diff(axis, 2, acc)
            if np.any(self._sigma[axis] != 0):
                s = 1 + 1j * self._sigma[axis] / k
                ds = 1j * self._slope[axis] / k
                term = self._along(1 / s**2, axis) * second - self._along(
                    ds / s**3, axis
                ) * self._diff(axis, 1, acc)
            else:
                term = second
            total = term if total is None else total + term
        return total

    def damping(self, speed: float | ArrayLike = 1.0) -> np.ndarray:
        """The damping coefficient :math:`\\gamma = 2 c \\sum_j \\sigma_j` of
        an absorbing layer for the wave equation with speed :math:`c`, an
        array with the shape of the grid, for ``damping=`` of
        :class:`~findiff.TimeDependentPDE`."""
        total = np.zeros(self.shape)
        for axis, s in enumerate(self._sigma):
            total += self._along(s, axis)
        return 2 * np.asarray(speed, dtype=float) * total

    def _check_wavenumber(self, wavenumber):
        k = float(wavenumber)
        if not k > 0:
            raise ValueError("The wavenumber must be positive, got %r." % (wavenumber,))
        return k

    def _check_axis(self, axis):
        if not 0 <= axis < len(self.shape):
            raise ValueError(
                "axis %r does not exist on a grid with %d axes."
                % (axis, len(self.shape))
            )

    def __repr__(self) -> str:
        return "PML(grid shape %r, widths %r, reflection %g, order %g)" % (
            self.shape,
            self.widths,
            self.reflection,
            self.order,
        )
