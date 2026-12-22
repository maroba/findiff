from __future__ import annotations

import numbers
from typing import Any

import numpy as np

from findiff.backend import is_array


class GridAxis:
    def __init__(self, dim: int, periodic=False):
        if not isinstance(dim, numbers.Number) or int(dim) != dim:
            raise ValueError("Dimension must be an integer")
        # A negative dimension counts from the last axis of the array, as in
        # NumPy. It is resolved when the operator is applied.
        self.dim = dim
        self.periodic = periodic

    def with_dim(self, dim):
        """Returns a copy of this axis for another dimension."""
        import copy

        axis = copy.copy(self)
        axis.dim = dim
        return axis


class EquidistantAxis(GridAxis):
    def __init__(self, dim: int, spacing: float, periodic=False):
        super().__init__(dim, periodic)
        if np.ndim(spacing) != 0 or not spacing > 0 or not np.isfinite(spacing):
            raise ValueError("Spacing must be > 0.")
        self.spacing = spacing


class NonEquidistantAxis(GridAxis):
    def __init__(self, dim: int, coords: np.ndarray, periodic=False, period=None):
        if period is not None:
            periodic = True
        super().__init__(dim, periodic)
        coords_np = np.asarray(coords)
        if coords_np.ndim != 1:
            raise ValueError(
                "The coordinates of a non-uniform axis must be a 1D array, got "
                "an array of shape %r. For a meshed grid pass the 1D coordinates "
                "of each axis." % (coords_np.shape,)
            )
        if len(coords_np) < 2:
            raise ValueError("A non-uniform axis needs at least two coordinates.")
        steps = np.diff(coords_np)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError(
                "The coordinates of a non-uniform axis must be strictly monotonic."
            )
        if coords_np.dtype.kind in "iub":
            # the powers of integer coordinates overflow in the equations
            # for the weights
            coords_np = coords_np.astype(float)
        # A copy: the weights are computed when the operator is first
        # applied, and again for other accuracy orders, and must not follow
        # changes that the caller makes to the array in the meantime.
        self.coords = np.array(coords_np)
        self.period = None
        if periodic:
            if period is None:
                raise ValueError(
                    "A periodic non-uniform axis needs its period: pass "
                    "`period`, the length after which the grid repeats (for "
                    "points from 0 to 2*pi without the end point: 2*pi)."
                )
            if (
                isinstance(period, bool)
                or not isinstance(period, numbers.Real)
                or not np.isfinite(period)
            ):
                raise TypeError("`period` must be a number, got %r." % (period,))
            if not np.all(steps > 0):
                raise ValueError(
                    "The coordinates of a periodic axis must be increasing."
                )
            if not coords_np[-1] - coords_np[0] < period:
                raise ValueError(
                    "The period %r must be larger than the distance %r between "
                    "the first and the last coordinate; the end point of the "
                    "period is not part of the grid."
                    % (period, float(coords_np[-1] - coords_np[0]))
                )
            self.period = float(period)


class Grid:
    def __init__(self, *axes: GridAxis):
        self.axes = {ax.dim: ax for ax in axes}

    def get_axis(self, dim: int) -> GridAxis:
        return self.axes.get(dim)


def make_grid(config_or_grid):
    """Makes or returns a grid based on configuration or an actual Grid instance.

    Historically, the API allowed to specify grid using a variety of
    shortcuts using a single number, dicts or full Grid instances.

    The purpose of this function is to keep other modules closed with
    respect of addition an modification of GridAxis and Grid types.
    """
    if isinstance(config_or_grid, Grid):
        return config_or_grid
    elif isinstance(config_or_grid, dict):
        config = config_or_grid
        axes = []
        for dim, ax_config in config.items():
            if isinstance(ax_config, dict) and "coords" in ax_config:
                ax = NonEquidistantAxis(
                    dim,
                    np.asarray(ax_config["coords"]),
                    periodic=ax_config.get("periodic", False),
                    period=ax_config.get("period"),
                )
            elif isinstance(ax_config, dict):
                ax = EquidistantAxis(
                    dim, ax_config["h"], periodic=ax_config.get("periodic", False)
                )
            else:
                ax = EquidistantAxis(dim, ax_config)
            axes.append(ax)
        return Grid(*axes)
    elif config_or_grid is None:
        return None
    else:
        raise TypeError(f"Unsupported grid type: {type(config_or_grid)}")


def make_axis(dim, config_or_axis, periodic=False, period=None):
    """Makes or returns a grid axis based on configuration or an actual GridAxis instance.

    Historically, the API allowed to specify axes using a variety of
    shortcuts using a single number, dicts or full GridAxis instances.

    The purpose of this function is to keep other modules closed with
    respect of addition an modification of GridAxis and Grid types.
    """

    if (
        period is not None
        and not (is_array(config_or_axis) and np.ndim(config_or_axis) == 1)
        and not isinstance(config_or_axis, (list, tuple))
    ):
        raise ValueError(
            "`period` is only needed for the coordinates of a non-uniform grid; "
            "on a uniform grid, the period is the number of points times the "
            "spacing."
        )
    if isinstance(config_or_axis, GridAxis):
        return config_or_axis
    if isinstance(config_or_axis, numbers.Number) and not isinstance(
        config_or_axis, bool
    ):
        return EquidistantAxis(dim, spacing=config_or_axis, periodic=periodic)
    elif is_array(config_or_axis):
        coords = np.asarray(config_or_axis)
        if coords.ndim == 0:
            return EquidistantAxis(dim, spacing=float(coords), periodic=periodic)
        return NonEquidistantAxis(dim, coords=coords, periodic=periodic, period=period)
    elif isinstance(config_or_axis, (list, tuple)):
        return NonEquidistantAxis(
            dim, coords=np.asarray(config_or_axis), periodic=periodic, period=period
        )
    elif config_or_axis is None:
        return None
    raise TypeError(
        "The grid along an axis must be a number (the grid spacing) or a 1D "
        "array (the coordinates), got %r." % (config_or_axis,)
    )


# Grid generation: points along an axis and grids from their boundaries.


def _check_interval(start, stop, num):
    if isinstance(num, bool) or not isinstance(num, numbers.Integral):
        raise TypeError("`num` must be an integer, got %r." % (num,))
    if num < 2:
        raise ValueError("`num` must be at least 2, got %r." % (num,))
    if not (np.ndim(start) == 0 and np.ndim(stop) == 0):
        raise TypeError("`start` and `stop` must be numbers.")
    if not (np.isfinite(start) and np.isfinite(stop) and stop > start):
        raise ValueError(
            "`stop` must be larger than `start`, got %r and %r." % (start, stop)
        )


def _check_points(x, advice):
    """Raises if the points are not finite and strictly increasing, which
    happens when their smallest spacing is below the resolution of floating
    point numbers."""
    if not (np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)):
        raise ValueError(
            "The %d points from %r to %r are not distinct floating point "
            "numbers: their smallest spacing is below the resolution of the "
            "coordinates. %s" % (len(x), float(x[0]), float(x[-1]), advice)
        )
    return x


def tanh_stretched(
    start: float,
    stop: float,
    num: int,
    strength: float = 2.0,
    cluster: str = "both",
) -> np.ndarray:
    r"""Points from `start` to `stop` that cluster at one or both ends.

    With :math:`\xi = 0, \frac{1}{n-1}, \ldots, 1` and the strength
    :math:`\delta`, the points of ``cluster="both"`` are

    .. math::

        x = a + (b - a)\, \frac12 \Big( 1 + \frac{\tanh(\delta (\xi -
        1/2))}{\tanh(\delta / 2)} \Big),

    and ``"start"`` and ``"end"`` use one half of the same profile. The
    spacing changes smoothly, which keeps the accuracy order of finite
    differences on the grid; the ratio of the largest to the smallest
    spacing grows like :math:`\cosh^2(\delta/2)` for ``"both"``.

    Parameters
    ----------
    start, stop : float
        The ends of the interval, both included.
    num : int
        The number of points.
    strength : float
        The stretching :math:`\delta > 0`; larger values cluster more.
    cluster : str
        Where the points cluster: ``"both"``, ``"start"`` or ``"end"``.

    Returns
    -------
    numpy.ndarray
        The increasing coordinates, for ``Diff(axis, x)``.

    Examples
    --------
    >>> from findiff.grids import tanh_stretched
    >>> x = tanh_stretched(0, 1, 5, strength=3)
    >>> [round(float(v), 3) for v in x]
    [0.0, 0.149, 0.5, 0.851, 1.0]

    .. versionadded:: 0.17.0
    """
    _check_interval(start, stop, num)
    if not (np.ndim(strength) == 0 and strength > 0 and np.isfinite(strength)):
        raise ValueError("`strength` must be a positive number, got %r." % (strength,))
    xi = np.linspace(0, 1, num)
    if cluster == "both":
        s = 0.5 * (1 + np.tanh(strength * (xi - 0.5)) / np.tanh(strength / 2))
    elif cluster == "start":
        s = 1 + np.tanh(strength * (xi - 1)) / np.tanh(strength)
    elif cluster == "end":
        s = np.tanh(strength * xi) / np.tanh(strength)
    else:
        raise ValueError(
            "Unknown `cluster` %r; use 'both', 'start' or 'end'." % (cluster,)
        )
    s[0], s[-1] = 0.0, 1.0
    return _check_points(
        start + (stop - start) * s, "Use a smaller `strength` or fewer points."
    )


def chebyshev_nodes(start: float, stop: float, num: int) -> np.ndarray:
    r"""The Chebyshev-Gauss-Lobatto points from `start` to `stop`,

    .. math::

        x_k = \frac{a + b}{2} - \frac{b - a}{2} \cos\frac{\pi k}{n - 1},
        \qquad k = 0, \ldots, n - 1,

    the extrema of the Chebyshev polynomial :math:`T_{n-1}`, which cluster
    quadratically at both ends. Polynomial interpolation through them
    converges for smooth functions, unlike on uniform points (Runge's
    phenomenon); the smallest spacing is about :math:`\pi^2 (b-a) /
    (4 n^2)`.

    Examples
    --------
    >>> from findiff.grids import chebyshev_nodes
    >>> [round(float(v), 3) for v in chebyshev_nodes(-1, 1, 5)]
    [-1.0, -0.707, 0.0, 0.707, 1.0]

    .. versionadded:: 0.17.0
    """
    _check_interval(start, stop, num)
    x = 0.5 * (start + stop) - 0.5 * (stop - start) * np.cos(
        np.pi * np.arange(num) / (num - 1)
    )
    x[0], x[-1] = start, stop
    if num % 2:
        x[num // 2] = 0.5 * (start + stop)
    return _check_points(x, "Use fewer points.")


def geometric(start: float, stop: float, num: int, ratio: float) -> np.ndarray:
    r"""Points from `start` to `stop` whose spacing grows by a constant
    factor,

    .. math::

        x_{k+1} - x_k = q\, (x_k - x_{k-1}),

    with the ratio :math:`q`: a ratio above 1 clusters the points at
    `start`, below 1 at `stop`, and 1 gives uniform points. Ratios close to
    1, such as 1.05 to 1.2, are common for boundary layers; the accuracy
    order of finite differences on the grid drops for ratios far from 1.

    Examples
    --------
    >>> from findiff.grids import geometric
    >>> [round(float(v), 4) for v in geometric(0, 1, 4, ratio=2)]
    [0.0, 0.1429, 0.4286, 1.0]

    .. versionadded:: 0.17.0
    """
    _check_interval(start, stop, num)
    if not (np.ndim(ratio) == 0 and ratio > 0 and np.isfinite(ratio)):
        raise ValueError("`ratio` must be a positive number, got %r." % (ratio,))
    # the powers overflow for ratios far from 1; the check below refuses the
    # result
    with np.errstate(over="ignore", invalid="ignore"):
        powers = float(ratio) ** np.arange(num - 1)
        steps = powers / powers.sum() * (stop - start)
    x = start + np.concatenate([[0.0], np.cumsum(steps)])
    x[-1] = stop
    return _check_points(x, "Use a `ratio` closer to 1 or fewer points.")


def transfinite(
    xi_start: Any, xi_end: Any, eta_start: Any, eta_end: Any
) -> list[np.ndarray]:
    r"""A curvilinear grid from its four boundary curves, by transfinite
    interpolation.

    The grid points :math:`x(\xi, \eta)` blend the boundary curves linearly
    (a Coons patch):

    .. math::

        x(\xi, \eta) = (1 - \xi)\, W(\eta) + \xi\, E(\eta)
        + (1 - \eta)\, S(\xi) + \eta\, N(\xi)
        - \text{the bilinear interpolation of the four corners},

    with :math:`\xi = i/(n_\xi - 1)` and :math:`\eta = j/(n_\eta - 1)`. The
    result reproduces the four curves on the boundary, with their
    distribution of points.

    Parameters
    ----------
    xi_start, xi_end : array of shape (n_eta, d)
        The boundary curves :math:`W` at :math:`\xi = 0` and :math:`E` at
        :math:`\xi = 1`, as points in :math:`d` dimensions.
    eta_start, eta_end : array of shape (n_xi, d)
        The boundary curves :math:`S` at :math:`\eta = 0` and :math:`N` at
        :math:`\eta = 1`. The four curves must meet in the corners.

    Returns
    -------
    list of numpy.ndarray
        The :math:`d` coordinate arrays, each of shape ``(n_xi, n_eta)``,
        for :class:`~findiff.CurvilinearGrid`.

    Examples
    --------
    A quarter of an annulus:

    >>> import numpy as np
    >>> from findiff.grids import transfinite
    >>> t = np.linspace(0, np.pi / 2, 9)
    >>> r = np.linspace(1, 2, 5)
    >>> X, Y = transfinite(
    ...     np.stack([np.cos(t), np.sin(t)], axis=1),
    ...     np.stack([2 * np.cos(t), 2 * np.sin(t)], axis=1),
    ...     np.stack([r, 0 * r], axis=1),
    ...     np.stack([0 * r, r], axis=1),
    ... )
    >>> X.shape
    (5, 9)

    .. versionadded:: 0.17.0
    """
    curves = []
    for name, curve in (
        ("xi_start", xi_start),
        ("xi_end", xi_end),
        ("eta_start", eta_start),
        ("eta_end", eta_end),
    ):
        try:
            curve = np.asarray(curve, dtype=float)
        except (TypeError, ValueError):
            raise TypeError("`%s` must be an array of points." % name) from None
        if curve.ndim == 1:
            curve = curve[:, None]
        if curve.ndim != 2 or len(curve) < 2:
            raise ValueError(
                "`%s` must be an array of shape (number of points, dimension), "
                "got shape %r." % (name, curve.shape)
            )
        curves.append(curve)
    west, east, south, north = curves
    dims = {c.shape[1] for c in curves}
    if len(dims) != 1:
        raise ValueError("The four curves must have points of the same dimension.")
    if len(west) != len(east) or len(south) != len(north):
        raise ValueError(
            "Opposite curves must have the same number of points: got %d and %d "
            "along xi, %d and %d along eta."
            % (len(south), len(north), len(west), len(east))
        )
    corners = [
        (south[0], west[0], "xi_start and eta_start"),
        (south[-1], east[0], "xi_end and eta_start"),
        (north[0], west[-1], "xi_start and eta_end"),
        (north[-1], east[-1], "xi_end and eta_end"),
    ]
    scale = max(np.abs(c).max() for c in curves) or 1.0
    for a, b, names in corners:
        if not np.allclose(a, b, rtol=0, atol=1e-10 * scale):
            raise ValueError(
                "The curves %s do not meet: their ends are %r and %r."
                % (names, a.tolist(), b.tolist())
            )
    xi = np.linspace(0, 1, len(south))[:, None, None]
    eta = np.linspace(0, 1, len(west))[None, :, None]
    points = (
        (1 - xi) * west[None, :, :]
        + xi * east[None, :, :]
        + (1 - eta) * south[:, None, :]
        + eta * north[:, None, :]
        - (1 - xi) * (1 - eta) * south[0]
        - xi * (1 - eta) * south[-1]
        - (1 - xi) * eta * north[0]
        - xi * eta * north[-1]
    )
    return [points[..., k] for k in range(points.shape[-1])]
