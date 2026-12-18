"""Explicit Runge-Kutta methods given by their Butcher tableaux.

:class:`ButcherTableau` describes an explicit Runge-Kutta method by its
coefficients; :meth:`TimeDependentPDE.solve <findiff.TimeDependentPDE.solve>`
accepts one as ``method``. The named methods ``"ssprk2"``, ``"ssprk43"``,
``"ssprk104"`` (strong stability preserving, Ketcheson 2008) and
``"lsrk45"`` (low storage, Carpenter and Kennedy 1994) are defined here as
well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["ButcherTableau"]

# the order conditions up to order 5, as functions of (A, b, c) that must be 0
_ORDER_CONDITIONS = {
    1: [lambda A, b, c: b.sum() - 1],
    2: [lambda A, b, c: b @ c - 1 / 2],
    3: [
        lambda A, b, c: b @ c**2 - 1 / 3,
        lambda A, b, c: b @ A @ c - 1 / 6,
    ],
    4: [
        lambda A, b, c: b @ c**3 - 1 / 4,
        lambda A, b, c: b @ (c * (A @ c)) - 1 / 8,
        lambda A, b, c: b @ A @ c**2 - 1 / 12,
        lambda A, b, c: b @ A @ A @ c - 1 / 24,
    ],
    5: [
        lambda A, b, c: b @ c**4 - 1 / 5,
        lambda A, b, c: b @ (c**2 * (A @ c)) - 1 / 10,
        lambda A, b, c: b @ (c * (A @ c**2)) - 1 / 15,
        lambda A, b, c: b @ (c * (A @ A @ c)) - 1 / 30,
        lambda A, b, c: b @ (A @ c) ** 2 - 1 / 20,
        lambda A, b, c: b @ A @ c**3 - 1 / 20,
        lambda A, b, c: b @ A @ (c * (A @ c)) - 1 / 40,
        lambda A, b, c: b @ A @ A @ c**2 - 1 / 60,
        lambda A, b, c: b @ A @ A @ A @ c - 1 / 120,
    ],
}


class ButcherTableau:
    r"""An explicit Runge-Kutta method, given by its Butcher tableau.

    A step of length :math:`\Delta t` from :math:`u^n` at time :math:`t_n`
    computes the stages

    .. math::

        k_i = f\Big(u^n + \Delta t \sum_{j<i} a_{ij} k_j,\;
        t_n + c_i \Delta t\Big), \qquad
        u^{n+1} = u^n + \Delta t \sum_i b_i k_i.

    Pass the tableau as ``method`` to
    :meth:`TimeDependentPDE.solve <findiff.TimeDependentPDE.solve>`, or to
    the functions of :mod:`findiff.analysis` that take a method.

    Parameters
    ----------
    A : array_like, shape (s, s)
        The coefficients :math:`a_{ij}`; strictly lower triangular, as the
        method is explicit.
    b : array_like, shape (s,)
        The weights :math:`b_i`, which add up to 1.
    c : array_like, shape (s,), optional
        The nodes :math:`c_i`; by default, and necessarily, the row sums of
        :math:`A`.

    Examples
    --------
    Heun's method of order 2:

    >>> from findiff import ButcherTableau
    >>> heun = ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5])
    >>> heun.order
    2

    .. versionadded:: 0.17.0
    """

    def __init__(self, A: ArrayLike, b: ArrayLike, c: ArrayLike | None = None) -> None:
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ValueError("A must be a square matrix, got shape %r." % (A.shape,))
        stages = A.shape[0]
        if b.shape != (stages,):
            raise ValueError(
                "b must have one weight per stage (%d), got shape %r."
                % (stages, b.shape)
            )
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            raise ValueError("The coefficients must be finite.")
        if np.any(np.triu(A) != 0):
            raise ValueError(
                "Only explicit Runge-Kutta methods are supported: A must be "
                "strictly lower triangular. For implicit methods use "
                "'backward-euler', 'crank-nicolson', a BDF method or 'Radau'."
            )
        if abs(b.sum() - 1) > 1e-12:
            raise ValueError(
                "The weights b add up to %r, but a consistent method needs 1."
                % (float(b.sum()),)
            )
        rows = A.sum(axis=1)
        if c is None:
            c = rows
        else:
            c = np.array(c, dtype=float)
            if c.shape != (stages,) or np.abs(c - rows).max() > 1e-12:
                raise ValueError(
                    "The nodes c must be the row sums of A, %r." % (rows.tolist(),)
                )
        self.A, self.b, self.c = A, b, c
        self.A.setflags(write=False)
        self.b.setflags(write=False)
        self.c.setflags(write=False)
        # coefficients of the stability polynomial R(z) = sum_k g_k z^k
        coefficients, power = [1.0], np.ones(stages)
        for _ in range(stages):
            coefficients.append(float(b @ power))
            power = A @ power
        self._polynomial = coefficients

    @property
    def stages(self) -> int:
        """The number of stages, i.e. evaluations of the operator per step."""
        return int(self.A.shape[0])

    @property
    def order(self) -> int:
        """The order of the method, from the order conditions up to order 5
        (5 means at least 5)."""
        order = 0
        for p in range(1, 6):
            if any(
                abs(condition(self.A, self.b, self.c)) > 1e-10
                for condition in _ORDER_CONDITIONS[p]
            ):
                break
            order = p
        return order

    def stability_function(self, z: Any) -> Any:
        r"""The stability polynomial :math:`R(z) = 1 + \sum_k b^T A^{k-1}
        \mathbf{1}\, z^k` at `z` (a number or an array)."""
        result: Any = self._polynomial[-1]
        for coefficient in reversed(self._polynomial[:-1]):
            result = result * z + coefficient
        return result

    def __repr__(self) -> str:
        return "ButcherTableau(%d stages, order %d)" % (self.stages, self.order)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ButcherTableau)
            and self.A.shape == other.A.shape
            and bool(np.all(self.A == other.A) and np.all(self.b == other.b))
        )

    def __hash__(self) -> int:
        return hash((self.A.tobytes(), self.b.tobytes()))


def _ssp104():
    """The SSP method with 10 stages and order 4 of Ketcheson (2008), with
    the SSP coefficient 6."""
    A = np.zeros((10, 10))
    for i in range(1, 5):
        A[i, :i] = 1 / 6
    for i in range(5, 10):
        A[i, :5] = 1 / 15
        A[i, 5:i] = 1 / 6
    return ButcherTableau(A, np.full(10, 1 / 10))


# the 2N-storage method of Carpenter and Kennedy (1994), five stages, order 4:
# du = a_i du + dt f(u, t + c_i dt); u = u + b_i du. The nodes c_i are the
# row sums of its Butcher tableau (they agree with the published ones to
# about 1e-7).
_LSRK45_A = (
    0.0,
    -567301805773 / 1357537059087,
    -2404267990393 / 2016746695238,
    -3550918686646 / 2091501179385,
    -1275806237668 / 842570457699,
)
_LSRK45_B = (
    1432997174477 / 9575080441755,
    5161836677717 / 13612068292357,
    1720146321549 / 2090206949498,
    3134564353537 / 4481467310338,
    2277821191437 / 14882151754819,
)


def _low_storage_tableau(a, b):
    """The Butcher tableau of a 2N-storage method."""
    stages = len(a)
    A = np.zeros((stages, stages))
    du = np.zeros(stages)  # du as a combination of the stages
    u = np.zeros(stages)  # u - u^n as a combination of the stages
    for i in range(stages):
        A[i] = u
        du = a[i] * du
        du[i] += 1
        u = u + b[i] * du
    return ButcherTableau(A, u)


_TABLEAUS = {
    "ssprk2": ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5]),
    "ssprk43": ButcherTableau(
        [[0, 0, 0, 0], [0.5, 0, 0, 0], [0.5, 0.5, 0, 0], [1 / 6, 1 / 6, 1 / 6, 0]],
        [1 / 6, 1 / 6, 1 / 6, 1 / 2],
    ),
    "ssprk104": _ssp104(),
    "lsrk45": _low_storage_tableau(_LSRK45_A, _LSRK45_B),
}
_LSRK45 = (_LSRK45_A, _LSRK45_B, tuple(_TABLEAUS["lsrk45"].c))

# the largest multiple of the forward Euler step for which the methods keep
# every property that forward Euler has (total variation, maximum norm)
SSP_COEFFICIENTS = {
    "forward-euler": 1,
    "ssprk2": 1,
    "ssprk3": 1,
    "ssprk43": 2,
    "ssprk104": 6,
}
