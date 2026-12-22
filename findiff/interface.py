from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import numpy as np

from .compact import CompactScheme
from .grids import GridAxis, make_axis
from .operators import Diff as _Diff

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class Diff(_Diff):
    def __init__(
        self,
        axis: int | str = 0,
        grid: float | ArrayLike | GridAxis | None = None,
        periodic: bool = False,
        acc: int = _Diff.DEFAULT_ACC,
        scheme: CompactScheme | None = None,
        compact: int | None = None,
        spectral: bool = False,
        boundary: str = "one-sided",
        to: str | None = None,
        upwind: float | ArrayLike | None = None,
        period: float | None = None,
        optimized: int | None = None,
        location: str | None = None,
    ) -> None:
        """Represents a partial derivative (along one axis).

        For higher derivatives, exponentiate. For mixed partial derivatives, multiply. See
        examples below.

        Parameters
        ----------
        axis : int or str
            The 0-based index of the axis along which to differentiate.
            Negative values count from the last axis of the array the
            operator is applied to. A string is the name of a dimension of
            an ``xarray.DataArray``; the operator then applies to
            DataArrays, and takes the grid from the coordinate of that
            dimension unless `grid` is given.

            .. versionchanged:: 0.17.0
                Names of dimensions.
        grid : float, array or GridAxis, optional
            The grid along `axis`: a number is the (constant) grid spacing, a 1D
            array the coordinates of a non-uniform grid. Can also be set later
            with :meth:`set_grid`.
        periodic : bool
            Whether the grid is periodic along `axis`.
        acc : int
            The (minimum) accuracy order, a positive even number. Default 2.
        scheme : CompactScheme, optional
            Use this compact (implicit) finite difference scheme.
        compact : int, optional
            Use a compact scheme with this (odd) number of left-hand side points,
            determined from `acc` (see the guide on compact finite differences).
        spectral : bool
            With `compact`, use a scheme with spectral-like resolution instead of
            maximal accuracy order.
        boundary : str
            How points near a non-periodic boundary are treated:
            ``"one-sided"`` (default) uses one-sided stencils of order `acc`;
            ``"centered"`` uses the widest centered stencil that fits, on
            non-uniform grids the one with as many points on either side.
            The latter is less accurate near the boundary but keeps
            time-dependent problems stable for high `acc`.
        to : str, optional
            For staggered grids: ``"midpoints"`` takes values on the grid
            points (the nodes given by `grid`) and returns the derivative at
            the midpoints between neighboring nodes; ``"nodes"`` takes values
            on the midpoints and returns the derivative at the nodes. Along a
            non-periodic axis with N nodes there are N - 1 midpoints, along a
            periodic axis N. The default None returns the derivative on the
            same points.
        upwind : number or array, optional
            Use upwind stencils for the first derivative: the velocity of the
            flow, or just its sign. The stencils take more points from the
            side the flow comes from (from the left for positive values): one
            more for odd `acc`, two more for even `acc`. An array chooses the
            side at each grid point. With `upwind`, `acc`
            can be any positive integer, e.g. 1 or 3. Powers apply the upwind
            derivative repeatedly.
        period : float, optional
            For a periodic non-uniform grid: the length after which the grid
            repeats, for example 2*pi for points between 0 and 2*pi without
            the end point. Giving it makes the axis periodic. Not needed on
            uniform grids, whose period is the number of points times the
            spacing. With the name of a dimension whose coordinate is
            uniform, a period that equals the number of points times the
            spacing gives the periodic uniform grid, the same as
            ``periodic=True``; with another period, the step across the end
            of the period differs from the others, and the grid is treated
            as a non-uniform one.
        optimized : int, optional
            Use a dispersion-optimized stencil with this (odd) number of points
            in the interior (Tam and Webb, 1993), e.g. ``optimized=7`` with
            ``acc=4``: it keeps the accuracy order `acc` and uses its remaining
            weights to resolve short waves with fewer points per wavelength.
            Uniform grids only; near a non-periodic boundary, the usual
            one-sided stencils of order `acc` are used.

            .. versionadded:: 0.17.0
        location : str, optional
            Where the values live: ``"nodes"`` (default), the points of
            `grid`, or ``"cells"``, the centers of cells. With ``"cells"``,
            an array `grid` gives the coordinates of the cell faces (one more
            than cells, or as many on a periodic axis with `period`), and the
            derivative is taken at the centers; a number is the width of the
            cells. Boundary conditions on the faces are set with
            :class:`~findiff.CellBoundaryConditions`.

            .. versionadded:: 0.17.0

        Examples
        --------
        Set up grid (equidistant here):
            >>> import numpy as np
            >>> x = np.linspace(0, 10, 100)

        The array to differentiate
            >>> f = np.sin(x) # as an example

        Define the first derivative:
            >>> from findiff import Diff
            >>> d_dx = Diff(0)
            >>> d_dx.set_grid({0: x[1] - x[0]})

        Now apply it:
            >>> df_dx = d_dx(f)

        The second derivative is constructed by exponentiation:
            >>> d2_dx2 = d_dx ** 2
            >>> d2f_dx2 = d2_dx2(f)

        In multiple dimensions with meshed grids, the usage is accordingly:
            >>> x = y = z = np.linspace(0, 10, 100)
            >>> dx = dy = dz = x[1] - x[0]
            >>> X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
            >>> f = np.sin(X) * np.sin(Y) * np.sin(Z)
            >>> d_dx = Diff(0)
            >>> d_dy = Diff(1)
            >>> d_dz = Diff(2)
            >>> d3_dxdydz = d_dx * d_dy * d_dz
            >>> d3_dxdydz.set_grid({0: dx, 1: dy, 2: dz})
            >>> d3f_dxdydz = d3_dxdydz(f)
        """
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        if (
            compact is not None
            and compact is not False
            and (
                isinstance(compact, bool)
                or not isinstance(compact, numbers.Integral)
                or compact < 3
                or compact % 2 == 0
            )
        ):
            raise ValueError(
                "`compact` must be odd integer >= 3 (the number of points on "
                "the left-hand side of the compact scheme), got %r" % (compact,)
            )
        if compact and scheme:
            raise ValueError("Cannot specify both `compact` and `scheme`")
        if spectral and not compact:
            raise ValueError("`spectral=True` requires `compact`")
        if compact:
            if spectral:
                scheme = CompactScheme.spectral(1, compact, compact + 2, acc=acc)
            else:
                scheme = CompactScheme.from_accuracy(acc, 1, compact)

        if location not in (None, "nodes", "cells"):
            raise ValueError(
                "Unknown location %r; use 'nodes' or 'cells'." % (location,)
            )
        named = None
        if isinstance(axis, str):
            if not axis:
                raise ValueError("The name of a dimension must not be empty.")
            if to is not None:
                raise NotImplementedError(
                    "Derivatives on staggered grids (`to`) change the shape of "
                    "the array and are not available for named dimensions."
                )
            named = {
                "grid": grid,
                "periodic": periodic,
                "period": period,
                "location": location,
            }
            if grid is not None:
                # check the grid now, for the error messages
                make_axis(0, grid, periodic, period)
            grid_axis = None
        elif location == "cells":
            if to is not None:
                raise ValueError(
                    "location='cells' cannot be combined with `to`; for a "
                    "derivative from the cells to their faces, give the faces "
                    "as the grid and use to='nodes'."
                )
            grid_axis = _cell_axis(axis, grid, periodic, period)
        else:
            grid_axis = make_axis(axis, grid, periodic, period)
        super().__init__(
            axis,
            grid_axis,
            acc,
            scheme,
            boundary=boundary,
            to=to,
            upwind=upwind,
            optimized=optimized,
        )
        if named is not None:
            self._named = named


def _cell_axis(dim, grid, periodic, period):
    """The grid axis of the cell centers, with the faces and the location."""
    faces = None
    if grid is not None and not isinstance(grid, GridAxis) and np.ndim(grid) == 1:
        faces = np.asarray(grid, dtype=float)
        if faces.size < 2 or np.any(np.diff(faces) <= 0):
            raise ValueError(
                "The faces of the cells must be strictly increasing coordinates, "
                "at least two."
            )
        if period is not None:
            if not period > faces[-1] - faces[0]:
                raise ValueError(
                    "The period must be larger than the span of the faces."
                )
            following = np.append(faces[1:], faces[0] + period)
            grid_axis = make_axis(dim, (faces + following) / 2, periodic, period)
            faces = None
        else:
            grid_axis = make_axis(dim, (faces[:-1] + faces[1:]) / 2, periodic, None)
    elif grid is None:
        raise ValueError("location='cells' needs the grid: a spacing or the faces.")
    else:
        grid_axis = make_axis(dim, grid, periodic, period)
    grid_axis.location = "cells"
    grid_axis.faces = faces
    return grid_axis


class Interpolation(_Diff):
    def __init__(
        self,
        axis: int = 0,
        grid: float | ArrayLike | GridAxis | None = None,
        periodic: bool = False,
        acc: int = _Diff.DEFAULT_ACC,
        to: str = "midpoints",
        period: float | None = None,
    ) -> None:
        """Interpolates between the nodes and the midpoints of a staggered grid.

        Parameters
        ----------
        axis : int
            The 0-based index of the axis along which to interpolate.
        grid : float, array or GridAxis, optional
            The grid along `axis`, as for :class:`Diff`: a number (the grid
            spacing) or the coordinates of the nodes. The spacing does not
            matter for the interpolation on an equidistant grid, so it can be
            left out there.
        periodic : bool
            Whether the grid is periodic along `axis`.
        acc : int
            The accuracy order, a positive even number. Default 2.
        to : str
            ``"midpoints"`` (default) takes values on the nodes and returns
            values at the midpoints, ``"nodes"`` the other way around.
        period : float, optional
            For a periodic non-uniform grid: the length after which the grid
            repeats, as for :class:`Diff`.

        Examples
        --------
            >>> import numpy as np
            >>> from findiff import Interpolation
            >>> x = np.linspace(0, 1, 11)
            >>> to_mid = Interpolation(0, x[1] - x[0], acc=4)
            >>> to_mid(x**3).shape
            (10,)
        """
        if not isinstance(periodic, (bool, np.bool_)):
            raise TypeError("`periodic` must be True or False, got %r" % (periodic,))
        if to is None:
            raise ValueError("`to` must be 'midpoints' or 'nodes'.")
        grid_axis = make_axis(axis, 1.0 if grid is None else grid, periodic, period)
        super().__init__(axis, grid_axis, acc, to=to)
        self._order = 0
