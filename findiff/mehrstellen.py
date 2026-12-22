"""The Mehrstellen discretization of the Laplacian (Collatz, Numerov).

The standard 5-point Laplacian is of second order. Its error term is
h^2/12 (u_xxxx + u_yyyy). For the Poisson equation, these fourth
derivatives can be expressed by the Laplacian of the right-hand side and a
mixed derivative, both of which have compact stencils. The result is a
discretization of fourth order that only couples nearest neighbors (9 points
in 2D, 19 in 3D, 3 in 1D, where it is Numerov's method):

    (sum_k D_k + sum_{j<k} (h_j^2 + h_k^2)/12 D_j D_k) u
        = (1 + sum_k h_k^2/12 D_k) f,

where D_k is the second difference along axis k.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np

from findiff.interface import Diff
from findiff.operators import Expression, Identity


def _as_spacings(h):
    if isinstance(h, numbers.Real) and not isinstance(h, bool):
        return [float(h)]
    try:
        spacings = [float(value) for value in h]
    except TypeError:
        raise TypeError(
            "`h` must be a grid spacing or a list of grid spacings, one for "
            "each axis, got %r." % (h,)
        ) from None
    if not spacings or not all(np.isfinite(s) and s > 0 for s in spacings):
        raise ValueError("The grid spacings must be positive numbers, got %r." % (h,))
    return spacings


def _as_flags(periodic, ndim):
    if isinstance(periodic, (bool, np.bool_)):
        return [bool(periodic)] * ndim
    flags = list(periodic)
    if len(flags) != ndim or not all(isinstance(p, (bool, np.bool_)) for p in flags):
        raise ValueError(
            "`periodic` must be True, False or a list of %d of them, one for "
            "each axis, got %r." % (ndim, periodic)
        )
    return [bool(p) for p in flags]


class MehrstellenLaplacian(Expression):
    r"""The Laplacian of fourth order with a compact stencil.

    The Mehrstellen scheme of Collatz solves the Poisson equation
    :math:`\nabla^2 u = f` to fourth order, with a stencil that only
    reaches the nearest neighbors (the 9-point stencil in 2D, 19 points in
    3D). The price is that the right-hand side must be weighted, too: the
    discrete equation is :math:`L u = R f` with

    .. math::

        L = \sum_k \delta_k^2
            + \sum_{j<k} \frac{h_j^2 + h_k^2}{12} \delta_j^2 \delta_k^2,
        \qquad
        R = 1 + \sum_k \frac{h_k^2}{12} \delta_k^2,

    where :math:`\delta_k^2` is the second difference along axis *k*. This
    object is the operator *L*; :meth:`rhs` applies *R*. In 1D, it is
    Numerov's method for :math:`u'' = f`.

    Parameters
    ----------
    h : float or list of float
        The grid spacings, one for each axis of an equidistant grid.
    periodic : bool or list of bool
        Whether the grid is periodic, for all axes or for each axis.

    The scheme is of fourth order for Dirichlet and periodic boundary
    conditions. Where a boundary condition contains a derivative, it is of
    lower order near that boundary.

    Equations with a term proportional to *u*, such as the Helmholtz
    equation :math:`\nabla^2 u + k^2 u = f`, stay of fourth order when *R*
    is applied to that term as well: ``L + k**2 * L.rhs_operator``.

    Examples
    --------
    The Poisson equation on the unit square:

        >>> import numpy as np
        >>> from findiff import MehrstellenLaplacian, PDE, BoundaryConditions
        >>> n = 21
        >>> x = y = np.linspace(0, 1, n)
        >>> X, Y = np.meshgrid(x, y, indexing="ij")
        >>> exact = np.sin(np.pi * X) * np.sinh(np.pi * Y) + X**3 * Y
        >>> f = 6 * X * Y
        >>> L = MehrstellenLaplacian(h=[x[1] - x[0], y[1] - y[0]])
        >>> bc = BoundaryConditions((n, n))
        >>> for edge in (0, -1):
        ...     bc[edge, :] = exact[edge, :]
        ...     bc[:, edge] = exact[:, edge]
        >>> u = PDE(L, L.rhs(f), bc).solve()
        >>> bool(np.abs(u - exact).max() < 1e-5)
        True
    """

    def __init__(
        self,
        h: float | Sequence[float] = 1.0,
        periodic: bool | Sequence[bool] = False,
    ) -> None:
        super().__init__()
        self.h = _as_spacings(h)
        self.ndim = len(self.h)
        self.periodic = _as_flags(periodic, self.ndim)
        second = [
            Diff(k, spacing, periodic=p) ** 2
            for k, (spacing, p) in enumerate(zip(self.h, self.periodic))
        ]
        lhs = second[0]
        for part in second[1:]:
            lhs = lhs + part
        for j in range(self.ndim):
            for k in range(j + 1, self.ndim):
                weight = (self.h[j] ** 2 + self.h[k] ** 2) / 12
                lhs = lhs + weight * second[j] * second[k]
        rhs = Identity()
        for spacing, part in zip(self.h, second):
            rhs = rhs + spacing**2 / 12 * part
        self._lhs = lhs
        self.rhs_operator = rhs
        """The operator *R* that weights the right-hand side."""
        self.children = [lhs, rhs]

    def __str__(self):
        return "MehrstellenLaplacian(h=%r)" % (self.h,)

    def set_grid(self, grid: Any) -> None:
        raise TypeError(
            "The Mehrstellen Laplacian gets its grid spacings when it is "
            "created: MehrstellenLaplacian(h=[...])."
        )

    def set_accuracy(self, acc: int) -> None:
        raise NotImplementedError(
            "The Mehrstellen Laplacian has a fixed stencil of fourth order; "
            "its accuracy order cannot be set."
        )

    def _check(self, shape):
        if len(shape) != self.ndim:
            raise ValueError(
                "The Mehrstellen Laplacian was created for %d dimension%s, but "
                "the array has %d."
                % (self.ndim, "" if self.ndim == 1 else "s", len(shape))
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        self._check(np.shape(f))
        return self._lhs(f)

    def matrix(self, shape: Any) -> Any:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check(shape)
        return self._lhs.matrix(shape)

    def rhs(self, f: Any) -> np.ndarray:
        """The weighted right-hand side *R f* of the discrete equation
        *L u = R f* for the Poisson equation with right-hand side `f`.

        `f` must be given on the whole grid, boundary included."""
        f = np.asarray(f)
        self._check(f.shape)
        return self.rhs_operator(f)
