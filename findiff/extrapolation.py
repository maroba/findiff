"""Richardson extrapolation of results computed on two grids.

If a result computed with the step :math:`h` has the error expansion
:math:`A_h = A + c\\,h^p + O(h^{q})`, the results with the steps :math:`h`
and :math:`h / r` combine to

.. math::

    A \\approx \\frac{r^p A_{h/r} - A_h}{r^p - 1},

which cancels the leading error term. For centered differences and other
schemes whose errors contain only even powers of :math:`h`, :math:`q = p + 2`.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["richardson"]


def richardson(coarse: ArrayLike, fine: ArrayLike, order: int, ratio: int = 2) -> Any:
    r"""Richardson extrapolation of results on a coarse and a fine grid.

    Combines a result computed with the grid spacing :math:`h` (``coarse``)
    and one computed with :math:`h / r` (``fine``) to

    .. math::

        \frac{r^p\, u_{h/r} - u_h}{r^p - 1},

    which removes the leading term :math:`c\,h^p` of the error. If the error
    of the method has an expansion in even powers of :math:`h`, as for
    centered differences and for boundary value problems solved with them,
    the order rises from :math:`p` to :math:`p + 2`; otherwise to
    :math:`p + 1` at least.

    Parameters
    ----------
    coarse : array_like or scalar
        The result on the coarse grid.
    fine : array_like or scalar
        The result on the fine grid, which contains the points of the coarse
        grid: along each axis with :math:`n` coarse points it has
        :math:`r (n - 1) + 1` points (grids that include both ends) or
        :math:`r n` points (periodic grids without the endpoint), and every
        :math:`r`-th point is a coarse one. It may also have the shape of
        ``coarse`` if it has been restricted to the coarse points already.
    order : int
        The order :math:`p` of the leading error term of both results.
    ratio : int
        The ratio :math:`r` of the grid spacings, 2 by default. Any number
        greater than 1 if both results have the same shape.

    Returns
    -------
    numpy.ndarray or scalar
        The extrapolated result at the points of the coarse grid. Its
        difference from the fine result estimates the error of the fine
        result.

    Raises
    ------
    ValueError
        If the order is not positive, the ratio is not greater than 1, or the
        shapes of the results do not fit to each other.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Diff, richardson
    >>> def derivative(n):
    ...     x = np.linspace(0, 1, n)
    ...     return Diff(0, x[1] - x[0])(np.exp(x))
    >>> coarse, fine = derivative(11), derivative(21)
    >>> x = np.linspace(0, 1, 11)
    >>> errors = [np.abs(coarse - np.exp(x)).max(),
    ...           np.abs(richardson(coarse, fine, order=2) - np.exp(x)).max()]
    >>> bool(errors[1] < errors[0] / 100)
    True

    .. versionadded:: 0.17.0
    """
    if (
        isinstance(order, bool)
        or not isinstance(order, numbers.Integral)
        or int(order) < 1
    ):
        raise ValueError(f"The order must be a positive integer, got {order!r}.")
    if isinstance(ratio, bool) or not isinstance(ratio, numbers.Real):
        raise ValueError(f"The ratio must be a number greater than 1, got {ratio!r}.")
    if not ratio > 1:
        raise ValueError(f"The ratio must be greater than 1, got {ratio!r}.")

    coarse_array = np.asarray(coarse)
    fine_array = np.asarray(fine)
    if fine_array.shape != coarse_array.shape:
        fine_array = _restrict(fine_array, coarse_array.shape, ratio)

    factor = float(ratio) ** int(order)
    result = (factor * fine_array - coarse_array) / (factor - 1)
    if result.ndim == 0:
        return result[()]
    return result


def _restrict(fine, shape, ratio):
    """The values of the fine grid at the points of the coarse grid."""
    if isinstance(ratio, numbers.Integral) or float(ratio).is_integer():
        r = int(ratio)
    else:
        raise ValueError(
            f"The fine result has shape {fine.shape} and the coarse one {shape}; "
            f"with a ratio of {ratio}, which is not an integer, the fine result "
            "must already be restricted to the coarse points."
        )
    if fine.ndim != len(shape):
        raise ValueError(
            f"The fine result has {fine.ndim} axes and the coarse one {len(shape)}."
        )
    for axis, (m, n) in enumerate(zip(fine.shape, shape)):
        if m not in (r * (n - 1) + 1, r * n):
            raise ValueError(
                f"Along axis {axis}, the coarse grid has {n} points, so the fine "
                f"grid with a ratio of {r} must have {r * (n - 1) + 1} points "
                f"(both ends included) or {r * n} (periodic), not {m}."
            )
    return fine[tuple(slice(None, None, r) for _ in shape)]
