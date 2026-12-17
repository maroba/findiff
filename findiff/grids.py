import numbers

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
        self.coords = coords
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
                    % (period, coords_np[-1] - coords_np[0])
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
