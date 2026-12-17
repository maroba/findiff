r"""Summation-by-parts (SBP) operators with simultaneous approximation terms
(SAT) for the boundary conditions.

An SBP operator mimics integration by parts: with the diagonal norm
:math:`H`, a quadrature rule, the first derivative is
:math:`D_1 = H^{-1} Q` with :math:`Q + Q^T = \mathrm{diag}(-1, 0, \ldots,
0, 1)`, so that :math:`u^T H D_1 v + (D_1 u)^T H v = u_N v_N - u_0 v_0`.
Boundary conditions are imposed weakly, by penalty terms (SAT), which
makes the semi-discrete problem stable by the energy method.

The boundary closures are those of Strand (first derivative) and Mattsson
and Nordstroem (second derivative), derived here from their conditions:
of interior order 2, 4 and 6 and boundary order 1, 2 and 3. For order 6,
the free parameters are chosen as 342523/518400 (first derivative, as
in the literature) and 269/100 (second derivative, the largest value for
which its spectral radius is that of the interior stencil).
"""

from __future__ import annotations

import numbers
from fractions import Fraction
from typing import Any, overload

import numpy as np
from scipy import sparse

from findiff.operators import Expression
from findiff.rowwise import kron_along_axis

# Boundary closures for the left boundary, in units of the grid spacing:
# the weights of the norm, the rows of the first and the second derivative,
# and the one-sided first derivative "s" at the boundary point.
_CLOSURES: dict[int, dict[str, Any]] = {
    2: {
        "norm": ["1/2"],
        "d1": [["-1", "1"]],
        "d2": [["1", "-2", "1"]],
        "s": ["-3/2", "2", "-1/2"],
    },
    4: {
        "norm": ["17/48", "59/48", "43/48", "49/48"],
        "d1": [
            ["-24/17", "59/34", "-4/17", "-3/34", "0", "0"],
            ["-1/2", "0", "1/2", "0", "0", "0"],
            ["4/43", "-59/86", "0", "59/86", "-4/43", "0"],
            ["3/98", "0", "-59/98", "0", "32/49", "-4/49"],
        ],
        "d2": [
            ["2", "-5", "4", "-1", "0", "0"],
            ["1", "-2", "1", "0", "0", "0"],
            ["-4/43", "59/43", "-110/43", "59/43", "-4/43", "0"],
            ["-1/49", "0", "59/49", "-118/49", "64/49", "-4/49"],
        ],
        "s": ["-11/6", "3", "-3/2", "1/3"],
    },
    6: {
        "norm": [
            "13649/43200",
            "12013/8640",
            "2711/4320",
            "5359/4320",
            "7877/8640",
            "43801/43200",
        ],
        "d1": [
            [
                "-21600/13649",
                "104009/54596",
                "30443/81894",
                "-33311/27298",
                "16863/27298",
                "-15025/163788",
                "0",
                "0",
                "0",
            ],
            [
                "-104009/240260",
                "0",
                "-311/72078",
                "20229/24026",
                "-24337/48052",
                "36661/360390",
                "0",
                "0",
                "0",
            ],
            [
                "-30443/162660",
                "311/32532",
                "0",
                "-11155/16266",
                "41287/32532",
                "-21999/54220",
                "0",
                "0",
                "0",
            ],
            [
                "33311/107180",
                "-20229/21436",
                "485/1398",
                "0",
                "4147/21436",
                "25427/321540",
                "72/5359",
                "0",
                "0",
            ],
            [
                "-16863/78770",
                "24337/31508",
                "-41287/47262",
                "-4147/15754",
                "0",
                "342523/472620",
                "-1296/7877",
                "144/7877",
                "0",
            ],
            [
                "15025/525612",
                "-36661/262806",
                "21999/87602",
                "-25427/262806",
                "-342523/525612",
                "0",
                "32400/43801",
                "-6480/43801",
                "720/43801",
            ],
        ],
        "d2": [
            [
                "118346/40947",
                "-465947/54596",
                "378169/40947",
                "-360517/81894",
                "10707/13649",
                "4331/163788",
                "0",
                "0",
                "0",
            ],
            [
                "225253/240260",
                "-63826/36039",
                "51083/72078",
                "1497/12013",
                "3031/144156",
                "-3761/180195",
                "0",
                "0",
                "0",
            ],
            [
                "-10631/81330",
                "51083/32532",
                "-8062/2711",
                "29395/16266",
                "-5209/16266",
                "2569/54220",
                "0",
                "0",
                "0",
            ],
            [
                "-14917/321540",
                "1497/10718",
                "29395/32154",
                "-34174/16077",
                "25529/21436",
                "-13139/160770",
                "48/5359",
                "0",
                "0",
            ],
            [
                "-93/39385",
                "3031/94524",
                "-5209/23631",
                "25529/15754",
                "-67024/23631",
                "736751/472620",
                "-1296/7877",
                "96/7877",
                "0",
            ],
            [
                "4331/525612",
                "-3761/131403",
                "2569/87602",
                "-13139/131403",
                "736751/525612",
                "-116208/43801",
                "64800/43801",
                "-6480/43801",
                "480/43801",
            ],
        ],
        "s": ["-25/12", "4", "-3", "4/3", "-1/4"],
    },
}

# Largest alpha with M >= alpha * h * (d_left^T d_left + d_right^T d_right),
# slightly rounded down: the penalty of the Dirichlet SAT is 1 / (alpha h).
_BORROWING = {2: 0.39, 4: 0.25, 6: 0.12}

_INTERIOR_D1 = {
    2: ["-1/2", "0", "1/2"],
    4: ["1/12", "-2/3", "0", "2/3", "-1/12"],
    6: ["-1/60", "3/20", "-3/4", "0", "3/4", "-3/20", "1/60"],
}
_INTERIOR_D2 = {
    2: ["1", "-2", "1"],
    4: ["-1/12", "4/3", "-5/2", "4/3", "-1/12"],
    6: ["1/90", "-3/20", "3/2", "-49/18", "3/2", "-3/20", "1/90"],
}


def _floats(values):
    return np.array([float(Fraction(v)) for v in values])


def _matrix_1d(n, acc, order):
    """The 1D SBP matrix of the derivative of the given order on n points
    with unit spacing."""
    closure = _CLOSURES[acc]
    rows = closure["d%d" % order]
    interior = _floats(_INTERIOR_D1[acc] if order == 1 else _INTERIOR_D2[acc])
    half = len(interior) // 2
    mat = sparse.lil_matrix((n, n))
    for i in range(len(rows), n - len(rows)):
        mat[i, i - half : i + half + 1] = interior
    sign = -1 if order == 1 else 1  # odd derivatives change sign when mirrored
    for i, row in enumerate(rows):
        values = _floats(row)
        mat[i, : len(values)] = values
        mat[n - 1 - i, n - len(values) :] = sign * values[::-1]
    return sparse.csr_matrix(mat)


def _check_side(side):
    if side not in ("left", "right"):
        raise ValueError(
            "`side` must be 'left' (the first grid point along the axis) or "
            "'right' (the last one), got %r." % (side,)
        )


def _check_positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError("`%s` must be a positive number, got %r." % (name, value))
    return float(value)


class SBP:
    r"""Summation-by-parts operators along one axis of a grid.

    The first and second derivatives of an SBP operator mimic integration
    by parts with the discrete inner product of the norm :math:`H` (the
    weights of a quadrature rule): for the first derivative,

    .. math::

        u^T H D_1 v = u_N v_N - u_0 v_0 - (D_1 u)^T H v .

    Boundary conditions are imposed weakly, by penalty terms, the
    *simultaneous approximation terms* (SAT) returned by :meth:`inflow`,
    :meth:`dirichlet` and :meth:`neumann`. The semi-discrete problem is then
    stable by the energy method, also for high accuracy orders, where
    one-sided boundary stencils with strongly imposed boundary values can
    make it unstable.

    Parameters
    ----------
    shape : int or tuple of ints
        The shape of the grid.
    axis : int
        The axis along which the operators act.
    h : float
        The grid spacing along the axis (a uniform grid).
    acc : int
        The accuracy order in the interior: 2, 4 or 6. At the boundary, the
        first derivative is of order ``acc // 2``, and so is the second
        derivative; the solution of a problem is of order ``acc // 2 + 1`` or
        better.

    Examples
    --------
    Advection :math:`u_t + u_x = 0` with the inflow value :math:`g(t)` at
    the left boundary; the exact solution is :math:`\sin 2\pi(x - t)`:

        >>> import numpy as np
        >>> from findiff import SBP, TimeDependentPDE
        >>> x = np.linspace(0, 1, 101)
        >>> sbp = SBP(len(x), h=x[1] - x[0], acc=4)
        >>> sat = sbp.inflow("left", lambda t: -np.sin(2 * np.pi * t), speed=1)
        >>> t = np.linspace(0, 1, 501)
        >>> u0 = np.sin(2 * np.pi * x)
        >>> pde = TimeDependentPDE(-sbp.diff() + sat, u0, None, t, source=sat.source)
        >>> u = pde.solve(method="rk4")
        >>> bool(np.abs(u - np.sin(2 * np.pi * (x - 1))).max() < 1e-4)
        True
    """

    def __init__(
        self, shape: int | tuple[int, ...], axis: int = 0, h: float = 1.0, acc: int = 4
    ) -> None:
        if isinstance(shape, numbers.Integral) and not isinstance(shape, bool):
            shape = (int(shape),)
        if not isinstance(shape, tuple) or not all(
            isinstance(s, numbers.Integral) and not isinstance(s, bool) for s in shape
        ):
            raise TypeError(
                "`shape` must be an int or a tuple of ints, got %r." % (shape,)
            )
        self.shape = tuple(int(s) for s in shape)
        if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
            raise TypeError("`axis` must be an int, got %r." % (axis,))
        if not -len(self.shape) <= axis < len(self.shape):
            raise ValueError(
                "`axis` %d is out of range for a grid with %d axes."
                % (axis, len(self.shape))
            )
        self.axis = int(axis) % len(self.shape)
        self.h = _check_positive(h, "h")
        if acc not in _CLOSURES or isinstance(acc, bool):
            raise ValueError(
                "SBP operators are available for acc = 2, 4 and 6, got %r." % (acc,)
            )
        self.acc = int(acc)
        n = self.shape[self.axis]
        # the closures at both ends must not overlap (or touch, for the
        # penalties of Dirichlet conditions)
        minimum = 2 * len(_CLOSURES[acc]["d1"][-1]) + 1
        if n < minimum:
            raise ValueError(
                "SBP operators with acc=%d need at least %d points along the "
                "axis, but the grid has %d." % (acc, minimum, n)
            )
        self.n = n
        weights = np.ones(n)
        closure = _floats(_CLOSURES[acc]["norm"])
        weights[: len(closure)] = closure
        weights[n - len(closure) :] = closure[::-1]
        self.norm: np.ndarray = self.h * weights
        """The weights of the norm :math:`H` along the axis: a quadrature
        rule of order ``acc``."""
        self._d1 = _matrix_1d(n, acc, 1) / self.h
        self._d2 = _matrix_1d(n, acc, 2) / self.h**2
        s = _floats(_CLOSURES[acc]["s"]) / self.h
        self._boundary_derivative = {
            "left": np.concatenate([s, np.zeros(n - len(s))]),
            "right": np.concatenate([np.zeros(n - len(s)), -s[::-1]]),
        }

    def __repr__(self):
        return "SBP(shape=%r, axis=%d, h=%r, acc=%d)" % (
            self.shape,
            self.axis,
            self.h,
            self.acc,
        )

    def diff(self, order: int = 1) -> Expression:
        """The SBP derivative of order 1 or 2 along the axis."""
        if order not in (1, 2) or isinstance(order, bool):
            raise ValueError("SBP derivatives are of order 1 or 2, got %r." % (order,))
        return _AxisOperator(
            self,
            self._d1 if order == 1 else self._d2,
            "d%s/dx%d%s[SBP, acc=%d]"
            % (
                "" if order == 1 else "2",
                self.axis,
                "" if order == 1 else "2",
                self.acc,
            ),
        )

    def integrate(self, u: Any) -> Any:
        """The integral of `u` along the axis with the weights of the norm:
        an array with one axis less, or a number for 1D arrays."""
        u = np.asarray(u)
        if u.shape != self.shape:
            raise ValueError(
                "The array has shape %r, but the SBP operators are for shape %r."
                % (u.shape, self.shape)
            )
        return np.tensordot(self.norm, u, axes=([0], [self.axis]))

    # --- simultaneous approximation terms -------------------------------------

    def _unit(self, side):
        e = np.zeros(self.n)
        e[0 if side == "left" else -1] = 1.0
        return e

    def _penalty(self, operator_1d, source_1d, value, description):
        return Penalty(
            self.shape,
            kron_along_axis(sparse.csr_matrix(operator_1d), self.shape, self.axis),
            [(self.axis, source_1d, _boundary_value(value, self.shape, self.axis))],
            description,
        )

    def inflow(self, side: str, value: Any, speed: float) -> Penalty:
        r"""The SAT for the inflow boundary of the advection equation
        :math:`u_t + a u_x = 0`, for the operator ``-a * sbp.diff()``:
        :math:`-a H^{-1} e_0 (u_0 - g)` at the left boundary (:math:`a > 0`)
        and :math:`a H^{-1} e_N (u_N - g)` at the right one
        (:math:`a < 0`).

        Parameters
        ----------
        side : 'left' or 'right'
            The boundary: where the flow enters the domain.
        value : number, array or callable
            The inflow value :math:`g`: a number, an array with the shape of
            the boundary face (the shape of the grid without the axis), or a
            callable ``g(t)`` returning one of these.
        speed : float
            The velocity :math:`a`: positive for the left boundary, negative
            for the right one.
        """
        _check_side(side)
        if (
            isinstance(speed, bool)
            or not isinstance(speed, numbers.Real)
            or not np.isfinite(speed)
            or speed == 0
            or (side == "left") != (speed > 0)
        ):
            raise ValueError(
                "The flow must enter the domain at the boundary of the inflow "
                "condition: `speed` must be positive at the left boundary and "
                "negative at the right one, got %r at the %s boundary." % (speed, side)
            )
        e = self._unit(side)
        strength = abs(float(speed)) / self.norm
        return self._penalty(
            -np.diag(strength * e), strength * e, value, "inflow(%s)" % side
        )

    def dirichlet(self, side: str, value: Any, coefficient: float = 1.0) -> Penalty:
        r"""The SAT for the Dirichlet condition :math:`u = g` of the
        diffusion equation :math:`u_t = \varepsilon u_{xx}`, for the
        operator ``coefficient * sbp.diff(2)``.

        It is the symmetric penalty
        :math:`\varepsilon H^{-1}(-\sigma e + \mathrm{sign}\, d^T)(e^T u - g)`,
        with the derivative :math:`d` at the boundary and
        :math:`\sigma = 1/(\alpha h)`, large enough for stability; the
        operator with the penalties stays symmetric with respect to the
        norm.

        Parameters
        ----------
        side : 'left' or 'right'
            The boundary.
        value : number, array or callable
            The boundary value :math:`g`: a number, an array with the shape
            of the boundary face, or a callable ``g(t)``.
        coefficient : float
            The diffusion coefficient :math:`\varepsilon > 0`.
        """
        _check_side(side)
        epsilon = _check_positive(coefficient, "coefficient")
        e = self._unit(side)
        d = self._boundary_derivative[side]
        sigma = 1.0 / (_BORROWING[self.acc] * self.h)
        sign = -1.0 if side == "left" else 1.0
        vector = epsilon * (-sigma * e + sign * d) / self.norm
        return self._penalty(
            np.outer(vector, e), -vector, value, "dirichlet(%s)" % side
        )

    def neumann(self, side: str, value: Any, coefficient: float = 1.0) -> Penalty:
        r"""The SAT for the Neumann condition :math:`u_x = g` of the
        diffusion equation :math:`u_t = \varepsilon u_{xx}`, for the
        operator ``coefficient * sbp.diff(2)``:
        :math:`\varepsilon H^{-1} e_0 (d_0^T u - g)` at the left boundary
        and :math:`-\varepsilon H^{-1} e_N (d_N^T u - g)` at the right one.

        Parameters
        ----------
        side : 'left' or 'right'
            The boundary.
        value : number, array or callable
            The derivative :math:`g = u_x` along the axis (not the outward
            normal derivative): a number, an array with the shape of the
            boundary face, or a callable ``g(t)``.
        coefficient : float
            The diffusion coefficient :math:`\varepsilon > 0`.
        """
        _check_side(side)
        epsilon = _check_positive(coefficient, "coefficient")
        e = self._unit(side)
        d = self._boundary_derivative[side]
        sign = 1.0 if side == "left" else -1.0
        vector = sign * epsilon * e / self.norm
        return self._penalty(np.outer(vector, d), -vector, value, "neumann(%s)" % side)


def _boundary_value(value, shape, axis):
    """Normalizes a boundary value to a callable g(t) -> array of the face
    shape."""
    face = shape[:axis] + shape[axis + 1 :]

    def check(g, what):
        g = np.asarray(g)
        if g.dtype.kind not in "fciub" or g.dtype.kind == "b":
            raise TypeError("The boundary value must be numeric, got %r." % (g,))
        try:
            return np.broadcast_to(
                g.astype(float if g.dtype.kind != "c" else complex), face
            )
        except ValueError:
            raise ValueError(
                "The boundary value %s has shape %r, but the boundary face has "
                "shape %r." % (what, g.shape, face)
            ) from None

    if callable(value):
        return lambda t: check(value(t), "returned by the callable")
    constant = check(value, "")
    return lambda t: constant


class _AxisOperator(Expression):
    """An SBP derivative: a 1D matrix applied along the axis."""

    def __init__(self, sbp: SBP, mat: Any, name: str) -> None:
        super().__init__()
        self.sbp = sbp
        self._mat = mat
        self._name = name

    def __str__(self):
        return self._name

    def _check_shape(self, shape):
        if tuple(shape) != self.sbp.shape:
            raise ValueError(
                "The SBP operator is for arrays of shape %r, but the array has "
                "shape %r." % (self.sbp.shape, tuple(shape))
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        self._check_shape(f.shape)
        axis = self.sbp.axis
        lines = np.moveaxis(f, axis, 0)
        result = self._mat @ lines.reshape(lines.shape[0], -1)
        return np.moveaxis(np.asarray(result).reshape(lines.shape), 0, axis)

    def matrix(self, shape: Any) -> Any:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check_shape(shape)
        return kron_along_axis(self._mat, self.sbp.shape, self.sbp.axis)

    def set_grid(self, grid: Any) -> None:
        raise TypeError("SBP operators have the grid of their SBP object.")


class Penalty(Expression):
    """Simultaneous approximation terms (SAT): the part that depends on the
    solution is the operator, the part with the boundary values is
    :meth:`source`, the source term for :class:`~findiff.TimeDependentPDE`.

    Penalties for the same grid can be added: ``left + right`` is a
    penalty with both operators and both sources.
    """

    def __init__(self, shape, matrix, sources, description):
        super().__init__()
        self.shape = tuple(shape)
        self._matrix = sparse.csr_matrix(matrix)
        self._sources = sources
        self._description = description

    def __str__(self):
        return "SAT[%s]" % self._description

    @overload
    def __add__(self, other: Penalty) -> Penalty: ...

    @overload
    def __add__(self, other: Any) -> Expression: ...

    def __add__(self, other: Any) -> Expression:
        if isinstance(other, Penalty):
            if other.shape != self.shape:
                raise ValueError(
                    "Penalties for grids of shapes %r and %r cannot be added."
                    % (self.shape, other.shape)
                )
            return Penalty(
                self.shape,
                self._matrix + other._matrix,
                self._sources + other._sources,
                "%s + %s" % (self._description, other._description),
            )
        return super().__add__(other)

    def source(self, t: float = 0.0) -> np.ndarray:
        """The terms with the boundary values at time `t`, an array of the
        grid shape. Pass the method itself as the source of
        :class:`~findiff.TimeDependentPDE`; for a boundary value problem,
        subtract ``source()`` from the right-hand side."""
        result = None
        for axis, vector, value in self._sources:
            g = value(t)
            term = np.moveaxis(np.multiply.outer(vector, g), 0, axis)
            result = term if result is None else result + term
        return result

    def _check_shape(self, shape):
        if tuple(shape) != self.shape:
            raise ValueError(
                "The penalty is for arrays of shape %r, but the array has shape "
                "%r." % (self.shape, tuple(shape))
            )

    def __call__(self, f: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        f = np.asarray(f)
        self._check_shape(f.shape)
        return (self._matrix @ f.reshape(-1)).reshape(self.shape)

    def matrix(self, shape: Any) -> Any:
        shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
        self._check_shape(shape)
        return self._matrix.copy()

    def set_grid(self, grid: Any) -> None:
        raise TypeError("Penalties have the grid of their SBP object.")
