r"""Operators in conservative form: diffusion with a variable coefficient and
convection.

.. versionadded:: 0.17.0
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .interface import Diff, Interpolation
from .operators import Expression, FieldOperator

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from scipy import sparse

__all__ = ["Convection", "DivGrad"]


def _grids(h, coords):
    """The grid of each axis: a spacing or an array of coordinates."""
    if (h is None) == (coords is None):
        raise ValueError(
            "Specify exactly one of 'h' (grid spacings of a uniform grid) and "
            "'coords' (coordinates of a non-uniform grid)."
        )
    if coords is not None:
        if isinstance(coords, np.ndarray) and coords.ndim == 1:
            return [coords]
        return [np.asarray(c, dtype=float) for c in coords]
    if isinstance(h, numbers.Number):
        return [float(h)]
    return [float(s) for s in h]


def _per_axis(value, ndim, name):
    """`periodic` and `period` may be given once for all axes or per axis."""
    if isinstance(value, (list, tuple)):
        if len(value) != ndim:
            raise ValueError(
                "'%s' has %d entries for %d axes." % (name, len(value), ndim)
            )
        return list(value)
    return [value] * ndim


class _Combination(Expression):
    """An operator defined as an expression of other operators."""

    def __init__(self, expression: Expression) -> None:
        super().__init__()
        self._expression = expression
        self.children = [expression]

    def __call__(self, f: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        return self._expression(f, *args, **kwargs)

    def matrix(self, shape: Any) -> sparse.spmatrix:
        return self._expression.matrix(shape)

    def output_shape(self, shape: Any) -> tuple[int, ...]:
        return self._expression.output_shape(shape)

    def set_accuracy(self, acc: int) -> None:
        raise NotImplementedError(
            "The accuracy order of %s is fixed when it is created; create a new "
            "one with `acc`." % type(self).__name__
        )


class DivGrad(_Combination):
    r"""The diffusion operator in conservative form,
    :math:`\nabla \cdot (a \nabla u) = \sum_k \partial_k (a\, \partial_k u)`.

    The derivatives are taken on a staggered grid: :math:`\partial_k u` at the
    midpoints between the nodes along axis *k*, multiplied by the coefficient
    there, and the divergence back at the nodes. With ``acc=2``, along one
    axis,

    .. math::

        \frac{a_{i+1/2} (u_{i+1} - u_i) - a_{i-1/2} (u_i - u_{i-1})}{h^2}.

    The flux :math:`a\, \partial_k u` between two nodes is the same for both,
    so the discretization conserves the diffused quantity, also for jumping
    coefficients. With ``average="harmonic"``, a piecewise constant
    coefficient that jumps at a midpoint gives the exact, piecewise linear
    solution in 1D. On a uniform grid, the matrix is symmetric in the interior
    (on periodic grids entirely) and negative semidefinite for positive
    coefficients.

    Parameters
    ----------
    coefficient : number, array or sequence of arrays
        The coefficient :math:`a`: a number, an array with its values at the
        nodes (the shape of the grid), or one array per axis with its values
        at the midpoints along that axis (one point less along a non-periodic
        axis).
    h : float or sequence of floats, optional
        The grid spacing of a uniform grid, one per axis.
    coords : array or sequence of arrays, optional
        The coordinates of a non-uniform grid, one array per axis. Exactly one
        of `h` and `coords` must be given.
    acc : int
        The accuracy order, a positive even number. Default 2.
    average : str
        How the coefficient at the nodes is carried to the midpoints:
        ``"arithmetic"`` (default), the interpolation of order `acc` (with
        ``acc=2`` the mean of the two neighbors), or ``"harmonic"``, the
        same for :math:`1/a`, which suits jumping coefficients.
    periodic : bool or sequence of bools
        Whether the grid is periodic, for all axes or per axis.
    period : float or sequence of floats, optional
        The period of a periodic non-uniform grid, as for
        :class:`~findiff.Diff`.
    location : str
        ``"nodes"`` (default) or ``"cells"``. With ``"cells"``, the values
        live at the centers of cells, `h` is the width of the cells and
        `coords` gives the coordinates of their faces; the flux is taken at
        the faces and its divergence in the cells, which is the finite
        volume method. A coefficient array has the shape of the cells, or
        per axis the values at the faces (one more along that axis). With
        :class:`~findiff.CellBoundaryConditions`, the sum of the divergence
        over the cells is the flux through the boundary, up to rounding.

        .. versionadded:: 0.17.0

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import DivGrad
    >>> x = np.linspace(0, 1, 11)
    >>> a = 1 + x
    >>> div_grad = DivGrad(a, h=x[1] - x[0])
    >>> u = x**2
    >>> bool(np.allclose(div_grad(u)[1:-1], (2 + 4 * x)[1:-1]))  # (a u')'
    True
    """

    def __init__(
        self,
        coefficient: float | ArrayLike | Sequence[ArrayLike],
        h: float | Sequence[float] | None = None,
        coords: ArrayLike | Sequence[ArrayLike] | None = None,
        acc: int = 2,
        average: str = "arithmetic",
        periodic: bool | Sequence[bool] = False,
        period: float | Sequence[float | None] | None = None,
        location: str = "nodes",
    ) -> None:
        if location not in ("nodes", "cells"):
            raise ValueError(
                "Unknown location %r; use 'nodes' or 'cells'." % (location,)
            )
        cells = location == "cells"
        if average not in ("arithmetic", "harmonic"):
            raise ValueError(
                "Unknown average %r; use 'arithmetic' or 'harmonic'." % (average,)
            )
        grids = _grids(h, coords)
        ndim = len(grids)
        periodic_axes = _per_axis(periodic, ndim, "periodic")
        periods = _per_axis(period, ndim, "period")
        given_at_midpoints = isinstance(coefficient, (list, tuple))
        if given_at_midpoints and len(coefficient) != ndim:
            raise ValueError(
                "Got %d coefficient arrays for %d axes; give one array per axis "
                "at the %s, or one array at the %s."
                % (
                    len(coefficient),
                    ndim,
                    "faces" if cells else "midpoints",
                    "cells" if cells else "nodes",
                )
            )
        if not given_at_midpoints and np.ndim(coefficient) not in (0, ndim):
            raise ValueError(
                "The coefficient at the nodes must be a number or an array with "
                "%d axes, got %d axes." % (ndim, np.ndim(coefficient))
            )
        if not given_at_midpoints and np.ndim(coefficient) == 0:
            # a constant coefficient needs no average
            average = "arithmetic"

        expression: Expression | None = None
        for k, grid in enumerate(grids):
            options = {
                "periodic": bool(periodic_axes[k]),
                "period": periods[k],
                "acc": acc,
            }
            to_mid = Diff(k, grid, to="midpoints", **options)
            to_nodes = Diff(k, grid, to="nodes", **options)
            if cells:
                # the grid is that of the faces: the gradient goes from the
                # cells (its midpoints) to the faces, the divergence back
                to_mid, to_nodes = to_nodes, to_mid
            if given_at_midpoints:
                flux_coefficient = np.asarray(coefficient[k])
                if flux_coefficient.dtype.kind not in "fc":
                    flux_coefficient = flux_coefficient.astype(float)
            elif np.ndim(coefficient) == 0:
                flux_coefficient = coefficient
            else:
                interpolate = Interpolation(
                    k, grid, to="nodes" if cells else "midpoints", **options
                )
                values = np.asarray(coefficient)
                if average == "harmonic":
                    flux_coefficient = 1 / interpolate(1 / values)
                else:
                    flux_coefficient = interpolate(values)
            term = to_nodes * FieldOperator(flux_coefficient) * to_mid
            expression = term if expression is None else expression + term
        assert expression is not None
        super().__init__(expression)
        self.acc = acc
        self.average = average
        self.location = location

    def __str__(self) -> str:
        return "div(a grad)"


class Convection(_Combination):
    r"""The convection operator for a given velocity field
    :math:`\mathbf{v}`, in one of three forms:

    - ``"advective"``: :math:`\mathbf{v} \cdot \nabla u = \sum_k v_k\, \partial_k u`;
    - ``"conservative"``: :math:`\nabla \cdot (\mathbf{v} u) = \sum_k \partial_k (v_k u)`,
      which conserves :math:`\int u` on periodic grids;
    - ``"skew"``: the mean of both, whose matrix is antisymmetric on a
      periodic grid, so that it conserves :math:`\sum u^2`.

    The forms agree for the exact operator if :math:`\nabla \cdot \mathbf{v}
    = 0`, and then the exact transport conserves both :math:`\int u` and
    :math:`\int u^2`, but their discretizations differ. The transport equation
    :math:`u_t + \nabla \cdot (\mathbf{v} u) = 0` is
    ``u_t = -Convection(v, ..., form="conservative")(u)``. The derivatives are
    centered finite differences of order `acc`; for shocks and steep fronts,
    see the upwind and WENO schemes.

    Parameters
    ----------
    velocity : number, array or sequence of them
        The velocity: in 1D a number or an array with the values at the grid
        points; in more dimensions one component (number or array) per axis.
    h : float or sequence of floats, optional
        The grid spacing of a uniform grid, one per axis.
    coords : array or sequence of arrays, optional
        The coordinates of a non-uniform grid, one array per axis. Exactly one
        of `h` and `coords` must be given.
    form : str
        ``"advective"`` (default), ``"conservative"`` or ``"skew"``.
    acc : int
        The accuracy order, a positive even number. Default 2.
    periodic : bool or sequence of bools
        Whether the grid is periodic, for all axes or per axis.
    period : float or sequence of floats, optional
        The period of a periodic non-uniform grid, as for
        :class:`~findiff.Diff`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Convection
    >>> x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    >>> c = Convection(np.cos(x), h=x[1] - x[0], form="skew", periodic=True)
    >>> A = c.matrix(x.shape)
    >>> float(abs(A + A.T).max())
    0.0
    """

    def __init__(
        self,
        velocity: float | ArrayLike | Sequence[Any],
        h: float | Sequence[float] | None = None,
        coords: ArrayLike | Sequence[ArrayLike] | None = None,
        form: str = "advective",
        acc: int = 2,
        periodic: bool | Sequence[bool] = False,
        period: float | Sequence[float | None] | None = None,
    ) -> None:
        if form not in ("advective", "conservative", "skew"):
            raise ValueError(
                "Unknown form %r; use 'advective', 'conservative' or 'skew'." % (form,)
            )
        grids = _grids(h, coords)
        ndim = len(grids)
        if isinstance(velocity, (list, tuple)):
            components = list(velocity)
        elif ndim == 1:
            components = [velocity]
        else:
            raise ValueError("Give one velocity component per axis (%d axes)." % ndim)
        if len(components) != ndim:
            raise ValueError(
                "Got %d velocity components for %d axes." % (len(components), ndim)
            )
        periodic_axes = _per_axis(periodic, ndim, "periodic")
        periods = _per_axis(period, ndim, "period")

        expression: Expression | None = None
        for k, (grid, v) in enumerate(zip(grids, components)):
            d = Diff(
                k, grid, periodic=bool(periodic_axes[k]), period=periods[k], acc=acc
            )
            v_op = FieldOperator(v)
            if form == "advective":
                term = v_op * d
            elif form == "conservative":
                term = d * v_op
            else:
                term = 0.5 * (v_op * d) + 0.5 * (d * v_op)
            expression = term if expression is None else expression + term
        assert expression is not None
        super().__init__(expression)
        self.acc = acc
        self.form = form

    def __str__(self) -> str:
        return "Convection(form=%r)" % self.form
