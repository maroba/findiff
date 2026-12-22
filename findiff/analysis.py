r"""Fourier and stability analysis of finite difference operators.

The functions in this module answer the classical questions about a scheme
without running it:

- :func:`symbol` and :func:`modified_wavenumber`: what the operator does to a
  Fourier mode :math:`e^{i k x}`, i.e. its dispersion and dissipation
  (von Neumann analysis);
- :func:`stability_function`, :func:`stable_time_step` and
  :func:`courant_number`: which time steps an explicit method allows;
- :func:`leading_error_term`: the leading term of the truncation error;
- :func:`modified_equation`: the partial differential equation that the
  fully discrete scheme solves more accurately than the original one.

References: R. Vichnevetsky and J. B. Bowles, *Fourier Analysis of Numerical
Approximations of Hyperbolic Equations*, SIAM (1982); R. F. Warming and B. J.
Hyett, *The modified equation approach to the stability and accuracy
analysis of finite-difference methods*, J. Comput. Phys. 14, 159-179 (1974).

.. versionadded:: 0.17.0
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from .ivp import (
    _STABILITY_FUNCTIONS,
    _extreme_eigenvalues,
    _get_dirichlet_data,
)
from .ivp import MULTISTEP_METHODS as _MULTISTEP_METHODS
from .runge_kutta import _TABLEAUS, ButcherTableau

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .operators import Expression
    from .pde import BoundaryConditions

__all__ = [
    "ErrorTerm",
    "courant_number",
    "leading_error_term",
    "modified_equation",
    "modified_wavenumber",
    "resolving_efficiency",
    "stability_function",
    "stable_time_step",
    "symbol",
]


# ---------------------------------------------------------------------------
# The symbol of an operator as a ratio of exponential polynomials
# ---------------------------------------------------------------------------
#
# Applied to the Fourier mode exp(i theta . j) on an infinite grid (j is the
# grid index, theta = k h the scaled wavenumber per axis), a linear operator
# with constant coefficients returns the mode times its symbol. For explicit
# stencils the symbol is sum_off w_off exp(i theta . off), for compact schemes
# a ratio of two such sums. An exponential polynomial is stored as a dict
# that maps the offset tuple to its coefficient.


def _poly_mul(a, b):
    result: dict = {}
    for off_a, c_a in a.items():
        for off_b, c_b in b.items():
            off = tuple(x + y for x, y in zip(off_a, off_b))
            result[off] = result.get(off, 0) + c_a * c_b
    return result


def _poly_add(a, b):
    result = dict(a)
    for off, c in b.items():
        result[off] = result.get(off, 0) + c
    return result


def _constant(value, ndim):
    return {(0,) * ndim: value}


def _rational(op, ndim):
    """The symbol of *op* as (numerator, denominator), two exponential
    polynomials over *ndim* axes."""
    from .operators import Add, Diff, FieldOperator, Mul

    if isinstance(op, Add):
        n1, d1 = _rational(op.left, ndim)
        n2, d2 = _rational(op.right, ndim)
        if d1 == d2:
            return _poly_add(n1, n2), d1
        return _poly_add(_poly_mul(n1, d2), _poly_mul(n2, d1)), _poly_mul(d1, d2)
    if isinstance(op, Mul):
        n1, d1 = _rational(op.left, ndim)
        n2, d2 = _rational(op.right, ndim)
        return _poly_mul(n1, n2), _poly_mul(d1, d2)
    if isinstance(op, FieldOperator):
        value = op.value
        if not isinstance(value, numbers.Number):
            if np.ndim(value) == 0:
                value = np.asarray(value).item()
            else:
                raise TypeError(
                    "The symbol is defined for operators with constant "
                    "coefficients, but this operator has a coefficient array."
                )
        return _constant(value, ndim), _constant(1, ndim)
    if isinstance(op, Diff):
        return _diff_rational(op, ndim)
    from .filters import Dissipation, Filter

    if isinstance(op, Filter):
        return _filter_rational(op, ndim)
    if isinstance(op, Dissipation):
        return _dissipation_rational(op, ndim)
    return _stencil_rational(op, ndim)


def _filter_rational(f, ndim):
    """The compact filter: its transfer function as a ratio."""
    dim = _resolve_dim(f, ndim)
    num = [(0, f.coefficients[0])]
    for n, a in enumerate(f.coefficients[1:], start=1):
        num += [(n, a / 2), (-n, a / 2)]
    den = [(-1, f.alpha), (0, 1.0), (1, f.alpha)]
    return _on_axis(num, dim, ndim), _on_axis(den, dim, ndim)


def _dissipation_rational(q, ndim):
    """The dissipation: the interior row of its matrix."""
    dim = _resolve_dim(q, ndim)
    p = q.order // 2
    factor = -q.strength / (4.0**p * q.h)
    # Delta_p^T Delta_p in the interior: (-1)^p times the 2p-th central difference
    num = [
        (k, factor * (-1.0) ** k * math.comb(2 * p, p + k)) for k in range(-p, p + 1)
    ]
    return _on_axis(num, dim, ndim), _constant(1, ndim)


def _resolve_dim(d, ndim):
    dim = d.dim + ndim if d.dim < 0 else d.dim
    if not 0 <= dim < ndim:
        raise ValueError(
            "The operator differentiates along axis %d, but the wavenumbers "
            "are given for %d ax%s." % (d.dim, ndim, "is" if ndim == 1 else "es")
        )
    return dim


def _spacing(d):
    from .grids import EquidistantAxis

    axis = d.axis
    if axis is None:
        raise TypeError(
            "No grid has been set for this derivative. Pass the grid spacing "
            "when creating the Diff object, or call set_grid."
        )
    if not isinstance(axis, EquidistantAxis):
        raise ValueError(
            "The symbol is defined for uniform grids only; this derivative is "
            "on a non-uniform grid."
        )
    return float(axis.spacing)


def _on_axis(offsets_and_values, dim, ndim):
    poly: dict = {}
    for off, value in offsets_and_values:
        key = [0] * ndim
        key[dim] = off
        key = tuple(key)
        poly[key] = poly.get(key, 0) + value
    return poly


def _diff_rational(d, ndim):
    dim = _resolve_dim(d, ndim)
    h = _spacing(d)
    if d.scheme is not None:
        scheme = d._effective_scheme()
        coefs = scheme.rhs_coefficients(d.order)
        num = _on_axis(
            ((off, c / h**d.order) for off, c in zip(scheme.right, coefs)), dim, ndim
        )
        den = _on_axis(scheme.left.items(), dim, ndim)
        return num, den
    # The stencil in the interior of a 1D grid that is large enough.
    from .operators import Diff

    d_1d = Diff(
        0,
        h,
        acc=d.acc,
        boundary=d.boundary,
        to=d.to,
        upwind=_scalar(d.upwind),
        optimized=d.optimized,
    )
    d_1d.set_axis(type(d.axis)(0, h, periodic=d.axis.periodic))
    d_1d._order = d.order
    n = 4 * (d.acc + d.order + (d.optimized or 0)) + 41
    stencil = d_1d.stencil((n,)).data[("C",)]
    return _on_axis(((off[0], w) for off, w in stencil.items()), dim, ndim), (
        _constant(1, ndim)
    )


def _scalar(upwind):
    """The velocity of an upwind derivative must be a single number here."""
    if upwind is None or np.ndim(upwind) == 0:
        return upwind
    raise TypeError(
        "The symbol is defined for operators with constant coefficients, but "
        "this upwind derivative has a velocity array."
    )


def _stencil_rational(op, ndim):
    """Other operators: the stencil in the middle of a grid."""
    shape = (41,) * ndim
    try:
        stencils = op.stencil(shape)
    except NotImplementedError as err:
        raise TypeError(
            "The symbol is not available for %s: %s" % (type(op).__name__, err)
        ) from None
    center = stencils.data[("C",) * ndim]
    return dict(center), _constant(1, ndim)


def _evaluate(poly, theta):
    total = 0
    for off, c in poly.items():
        phase = sum(o * t for o, t in zip(off, theta) if o)
        total = total + c * np.exp(1j * phase)
    return total


def _axes_of(op):
    """The axes the operator acts along (non-negative ones)."""
    from .filters import Dissipation, Filter
    from .operators import Diff

    axes = set()

    def collect(node):
        if isinstance(node, (Diff, Filter, Dissipation)):
            axes.add(node.dim)
        for child in getattr(node, "children", []):
            collect(child)

    collect(op)
    return axes


def _wavenumbers(operator, theta):
    """Returns the per-axis scaled wavenumbers as a tuple of arrays."""
    if isinstance(theta, tuple):
        return tuple(np.asarray(t, dtype=float) for t in theta)
    axes = _axes_of(operator)
    if len(axes) > 1:
        raise ValueError(
            "The operator acts along several axes; pass the wavenumbers as a "
            "tuple with one array per axis."
        )
    dim = axes.pop() if axes else 0
    theta = np.asarray(theta, dtype=float)
    if dim < 0:
        return (theta,)
    return tuple(theta if k == dim else np.zeros_like(theta) for k in range(dim + 1))


def symbol(operator: Expression, theta: ArrayLike | tuple[ArrayLike, ...]) -> Any:
    r"""The symbol (Fourier multiplier) of a linear operator with constant
    coefficients on a uniform grid.

    Applied to the Fourier mode :math:`e^{i k x}` on an unbounded grid, the
    operator returns the mode times its symbol :math:`\sigma(\theta)`, where
    :math:`\theta = k h` is the wavenumber scaled by the grid spacing. For
    the exact first derivative, :math:`\sigma = i k = i \theta / h`; for
    the centered difference :math:`\sigma = i \sin(\theta) / h`. The symbol
    holds the grid spacing, so it can be compared directly with the symbol
    of the exact operator.

    For operators on a staggered grid (``to``), the mode is evaluated at the
    points of the result.

    Parameters
    ----------
    operator : Expression
        A linear operator with constant coefficients, e.g. ``Diff(0, h) ** 2``
        or ``-c * Diff(0, h, upwind=c)``. Explicit, compact and staggered
        derivatives can be combined in sums and products.
    theta : array_like or tuple of array_like
        The scaled wavenumbers :math:`k h`, in :math:`[-\pi, \pi]`. For an
        operator along one axis, an array; otherwise a tuple with one array
        per axis (which are broadcast against each other).

    Returns
    -------
    numpy.ndarray
        The complex symbol, with the broadcast shape of `theta`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Diff
    >>> from findiff.analysis import symbol
    >>> round(float(symbol(Diff(0, 0.1) ** 2, np.pi).real), 9)  # -4 / h**2
    -400.0
    """
    theta = _wavenumbers(operator, theta)
    num, den = _rational(operator, len(theta))
    result = _evaluate(num, theta) / _evaluate(den, theta)
    return np.asarray(result * np.ones(np.broadcast(*theta).shape))


def _single_diff(operator, purpose):
    from .operators import Diff

    if not isinstance(operator, Diff):
        raise TypeError(
            "%s needs a single derivative (a Diff object, possibly raised to a "
            "power), got %s." % (purpose, type(operator).__name__)
        )
    if operator.order == 0 and operator.to is None:
        raise ValueError("%s needs a derivative, not the identity." % purpose)
    return operator


def modified_wavenumber(operator: Expression, theta: ArrayLike) -> np.ndarray:
    r"""The modified wavenumber of a derivative.

    The finite difference approximation of the *n*-th derivative turns the
    mode :math:`e^{i k x}` into :math:`(i k')^n e^{i k x}` instead of
    :math:`(i k)^n e^{i k x}`. This function returns :math:`(k' h)^n` as a
    function of :math:`\theta = k h`, normalized as
    :meth:`CompactScheme.modified_wavenumber <findiff.CompactScheme.modified_wavenumber>`:
    for an exact derivative it is :math:`\theta^n`.

    The result is complex: the real part describes the dispersion, the
    imaginary part the dissipation (for the first derivative, a negative
    imaginary part damps the mode, as for upwind stencils). It is real for
    centered schemes.

    Parameters
    ----------
    operator : Diff
        The derivative, on a uniform grid.
    theta : array_like
        The scaled wavenumbers :math:`k h`, in :math:`[0, \pi]`.

    Returns
    -------
    numpy.ndarray
        The complex values :math:`(k' h)^n`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Diff
    >>> from findiff.analysis import modified_wavenumber
    >>> round(float(modified_wavenumber(Diff(0, 0.1), np.pi / 2).real), 12)
    1.0
    """
    d = _single_diff(operator, "modified_wavenumber")
    h = _spacing(d)
    sigma = symbol(d, theta)
    return np.asarray(sigma * h**d.order / 1j**d.order)


def resolving_efficiency(operator: Expression, tol: float = 1e-3) -> float:
    r"""The fraction of the wavenumbers :math:`k h \in [0, \pi]` that a
    derivative resolves with a relative error below `tol` (Lele, 1992).

    The error is the one of the :func:`modified_wavenumber`, dispersion and
    dissipation together. A scheme with resolving efficiency *e* needs about
    :math:`2 / e` points per wavelength. For compact schemes, the result
    agrees with :meth:`CompactScheme.resolving_efficiency
    <findiff.CompactScheme.resolving_efficiency>`.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    operator : Diff
        The derivative, on a uniform grid.
    tol : float
        The largest relative error of the modified wavenumber.

    Returns
    -------
    float
        The resolving efficiency, between 0 and 1.

    Examples
    --------
    >>> from findiff import Diff
    >>> from findiff.analysis import resolving_efficiency
    >>> round(resolving_efficiency(Diff(0, 0.1, acc=6), tol=0.01), 2)
    0.35
    >>> round(resolving_efficiency(Diff(0, 0.1, acc=4, optimized=7), tol=0.01), 2)
    0.49
    """
    d = _single_diff(operator, "resolving_efficiency")
    w = np.linspace(1e-3, np.pi, 20001)
    exact = w**d.order
    error = np.abs(modified_wavenumber(d, w) - exact)
    bad = np.nonzero(error > tol * exact)[0]
    return float((w[bad[0]] if len(bad) else np.pi) / np.pi)


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------

_A_STABLE = ("backward-euler", "crank-nicolson", "bdf2")


def stability_function(method: str | ButcherTableau) -> Callable[[Any], Any]:
    r"""The stability function :math:`R(z)` of a time integration method.

    A time step :math:`\Delta t` multiplies a mode with eigenvalue
    :math:`\lambda` (of :math:`u_t = \lambda u`) by :math:`R(\Delta t
    \lambda)`, so the method is stable for the mode if
    :math:`|R(\Delta t \lambda)| \le 1`.

    Parameters
    ----------
    method : str or ButcherTableau
        One of the methods of :class:`~findiff.TimeDependentPDE` for problems
        of first order in time: ``"forward-euler"``, ``"ssprk3"``, ``"rk4"``,
        ``"ssprk2"``, ``"ssprk43"``, ``"ssprk104"``, ``"lsrk45"``,
        ``"backward-euler"``, ``"crank-nicolson"``, a multistep method
        (``"ab2"`` to ``"ab4"``, ``"bdf2"`` to ``"bdf6"``, ``"leapfrog"``),
        or an explicit Runge-Kutta method given by a
        :class:`~findiff.ButcherTableau`.

    Returns
    -------
    callable
        :math:`R`, which takes complex numbers or arrays (or SymPy
        expressions). For a multistep method, which has no single
        amplification factor, it is the largest modulus of the roots
        :math:`\zeta` of its characteristic polynomial
        :math:`\rho(\zeta) - z \sigma(\zeta)`, and the method is stable
        if it does not exceed 1 (the root condition); it takes complex
        numbers or arrays.

    Examples
    --------
    >>> from findiff.analysis import stability_function
    >>> R = stability_function("forward-euler")
    >>> R(-2.0)
    -1.0
    """
    if isinstance(method, ButcherTableau):
        return method.stability_function
    try:
        return _STABILITY_FUNCTIONS[method]
    except (KeyError, TypeError):
        raise ValueError(
            "Unknown method %r; use one of %s."
            % (method, ", ".join(repr(m) for m in _STABILITY_FUNCTIONS))
        ) from None


# A mode that grows in the exact solution may grow this many times as fast
# in the numerical one.
_GROWTH = 2.0

# |R| may exceed its bound by this much, for the rounding errors of the
# eigenvalues and of R.
_ROUNDING = 1e-12


def _excess(stability, w):
    """By how much |R(w)| exceeds what a stable step allows, relative to it:
    1 for decaying modes and exp(_GROWTH * Re w) for growing ones."""
    w = np.asarray(w, dtype=complex)
    with np.errstate(all="ignore"):
        allowed = np.exp(_GROWTH * np.clip(w.real, 0.0, 300.0))
        excess = np.abs(stability(w)) / allowed - 1.0
    # R has poles for implicit methods (backward Euler at w = 1)
    return np.where(np.isnan(excess), np.inf, excess)


def _rays(eigenvalues):
    """The eigenvalues that can limit a time step, largest first.

    Eigenvalues with the same direction in the complex plane leave the
    stability region in the order of their magnitude, so the largest of
    them stands for all; complex conjugates leave it together, as the
    methods have real coefficients.
    """
    z = np.asarray(eigenvalues, dtype=complex).reshape(-1)
    z = z[np.isfinite(z)]
    # eigenvalues that are zero up to rounding errors (a constant mode) have
    # no direction, which matters for methods that are stable only on part
    # of a neighbourhood of 0 (leapfrog: only on the imaginary axis)
    z = z[np.abs(z) > 1e-10 * np.abs(z).max()] if len(z) else z
    if not len(z):
        return z
    z = z.real + 1j * np.abs(z.imag)
    size = np.abs(z)
    _, group = np.unique(np.round(z / size, 12), return_inverse=True)
    group = group.reshape(-1)
    order = np.lexsort((size, group))
    last = np.append(np.diff(group[order]) != 0, True)
    z = z[order][last]
    return z[np.argsort(-np.abs(z))]


def _largest_step(stability, eigenvalues, reach=8.0):
    """The largest step r such that r' z is stable for all steps r' up to r
    and all z in *eigenvalues* (see `_excess`); the steps are searched up to
    |r z| = *reach*."""
    z = _rays(eigenvalues)
    if not len(z):
        return math.inf
    size = np.abs(z)
    unit = z / size

    def stable(w):
        return _excess(stability, w) <= _ROUNDING

    # The steps are sampled in units of 1 / |z| for each eigenvalue, beyond
    # the stability region of the explicit methods, from the largest
    # eigenvalue on: steps beyond the first unstable one found so far need
    # no look.
    samples = np.linspace(0, reach, max(4001, int(50 * reach) + 1))[1:]
    best = math.inf
    rays, lower, upper = [], [], []
    starts = [0, *range(16, len(z), 256), len(z)]
    for start, stop in zip(starts[:-1], starts[1:]):
        block = np.arange(start, min(stop, len(z)))
        count = len(samples)
        if best < math.inf:
            count = min(count, int(np.searchsorted(samples, best * size[start])) + 1)
        ok = stable(np.outer(unit[block], samples[:count]))
        first = np.argmin(ok, axis=1)
        leaves = ~ok.all(axis=1)
        if not leaves.any():
            continue
        first, block = first[leaves], block[leaves]
        rays.append(block)
        lower.append(np.where(first > 0, samples[np.maximum(first - 1, 0)], 0.0))
        upper.append(samples[first])
        best = min(best, float(np.min(upper[-1] / size[block])))
    if not rays:
        return math.inf
    rays, low, high = (np.concatenate(part) for part in (rays, lower, upper))
    near = low / size[rays] <= best
    rays, low, high = rays[near], low[near], high[near]
    for _ in range(60):
        mid = 0.5 * (low + high)
        ok = stable(mid * unit[rays])
        low, high = np.where(ok, mid, low), np.where(ok, high, mid)
    # A step that is stable only thanks to the tolerance is none: along the
    # imaginary axis, |R| - 1 grows like a power of the step for methods
    # such as forward Euler, and stays below the tolerance for small steps.
    # Where |R| crosses its bound, it is well below it just before.
    genuine = _excess(stability, 0.99 * low * unit[rays]) <= 0.5 * _ROUNDING
    return float(np.min(np.where(genuine, low, 0.0) / size[rays]))


def stable_time_step(
    operator: Expression,
    shape: int | Sequence[int],
    method: str | ButcherTableau,
    bcs: BoundaryConditions | None = None,
) -> float:
    r"""The largest stable time step of a method for :math:`u_t = L u`.

    Returns the largest :math:`\Delta t` such that, for this and every
    smaller time step, all eigenvalues :math:`\lambda` of the discrete
    operator :math:`L` (with the values at Dirichlet points held fixed)
    satisfy

    .. math::

        |R(\Delta t \lambda)| \le \max\left(1,
        e^{2 \Delta t\, \mathrm{Re}\,\lambda}\right),

    where :math:`R` is the :func:`stability function <stability_function>`
    of the method. Modes that decay or oscillate in the exact solution must
    not grow. Modes that grow in the exact solution
    (:math:`\mathrm{Re}\,\lambda > 0`) may grow, at most twice as fast: no
    method follows the exact growth :math:`e^{\Delta t \lambda}` exactly, and
    the implicit methods exceed it for every time step. They have a limit
    for such modes, since their stability functions have poles there
    (backward Euler at :math:`\Delta t \lambda = 1`).

    The result is 0 if no time step is stable, however small. This is the
    case for methods whose stability region does not hold a piece of the
    imaginary axis next to the origin (forward Euler, ``"ssprk2"``,
    ``"ab2"``, ``"bdf3"`` and others), applied to an operator with imaginary
    eigenvalues such as centered differences for advection: :math:`|R|`
    exceeds 1 for every time step, even if only by a little for small
    ones. For ``"bdf3"`` to ``"bdf6"`` the result is 0 then, although large
    time steps are stable again.

    The condition is evaluated up to rounding errors, with a tolerance of
    :math:`10^{-12}` for :math:`|R|`. A limit so small that :math:`|R|`
    stays that close to its bound up to there, below about
    :math:`10^{-5} / |\lambda|` for forward Euler, cannot be told from 0
    and is returned as 0. Eigenvalues that cannot be told from zero do not
    count: those of a second derivative without boundary conditions, for
    example, for the constant and the linear function.

    **Which eigenvalues.** On grids with up to 400 points, all eigenvalues
    are computed. If the matrix of the operator is not normal, as for
    upwind differences on a grid that is not periodic, eigenvalues inside
    the stability region are not enough: errors grow by many orders of
    magnitude while they cross the grid. The condition must then hold for
    the :func:`symbol` of the operator at all wavenumbers as well (the von
    Neumann condition; with frozen coefficients if they vary), which is
    what decides on fine grids.

    On larger grids, the values of the symbol take the place of the
    eigenvalues. On periodic grids they are the eigenvalues; of more than
    4096 of them, the largest in each direction of the complex plane (in
    steps of half a degree) are taken. Otherwise the largest eigenvalue is
    estimated and added, which may belong to the stencils at the boundary.
    For operators without a symbol (coefficient arrays, non-uniform grids)
    the eigenvalues of largest magnitude and of largest imaginary part are
    estimated; where this fails, as for upwind differences, the symbol
    with frozen coefficients is used, at 128 wavenumbers per axis in 1D,
    16 in 2D and 8 in 3D, without the points next to the boundary. The
    result is an estimate then.

    Parameters
    ----------
    operator : Expression
        The spatial operator :math:`L`.
    shape : int or tuple of ints
        The shape of the grid.
    method : str or ButcherTableau
        The time integration method, see :func:`stability_function`.
    bcs : BoundaryConditions, optional
        Boundary conditions; their Dirichlet points are held fixed.

    Returns
    -------
    float
        The largest stable time step; ``inf`` if every time step is stable
        (implicit methods for decaying problems) and 0 if none is.

    Raises
    ------
    ValueError
        If the eigenvalues cannot be estimated: there is no point without a
        Dirichlet condition, or the grid is large and none of the estimates
        above applies.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Diff
    >>> from findiff.analysis import stable_time_step
    >>> x = np.linspace(0, 1, 50, endpoint=False)
    >>> h = x[1] - x[0]
    >>> heat = Diff(0, h, periodic=True) ** 2
    >>> round(float(stable_time_step(heat, x.shape, "forward-euler") / (h**2 / 2)), 6)
    1.0
    """
    stability = stability_function(method)
    shape = (int(shape),) if isinstance(shape, numbers.Integral) else tuple(shape)
    fixed = _get_dirichlet_data(bcs)[0] if bcs is not None else []
    eigenvalues = _extreme_eigenvalues(operator, shape, fixed, tell_zeros=True)
    if eigenvalues is None:
        raise ValueError("The eigenvalues of the operator could not be estimated.")
    eigenvalues = np.asarray(eigenvalues, dtype=complex)
    scale = np.abs(eigenvalues).max()
    if scale == 0:
        return math.inf
    if method in _A_STABLE and np.all(eigenvalues.real <= 1e-10 * scale):
        return math.inf
    # The methods named in findiff leave their stability region for |z| < 8;
    # a polynomial of degree s (an explicit Runge-Kutta method with s stages)
    # for |z| <= 2 s^2.
    tableau = method if isinstance(method, ButcherTableau) else _TABLEAUS.get(method)
    reach = 8.0 if tableau is None else max(8.0, 2.0 * tableau.stages**2 + 1)
    return float(_largest_step(stability, eigenvalues, reach))


def courant_number(
    velocity: ArrayLike | Sequence[ArrayLike],
    dt: float,
    h: float | Sequence[float],
) -> float:
    r"""The Courant number :math:`|a| \Delta t / h`.

    For several axes, pass the velocity components and the grid spacings as
    sequences; the result is the largest value of
    :math:`\sum_i |a_i| \Delta t / h_i` over the grid.

    Parameters
    ----------
    velocity : number, array or sequence of them
        The velocity, or one component per axis. Arrays give the largest
        Courant number over the grid.
    dt : float
        The time step.
    h : float or sequence of floats
        The grid spacing, or one spacing per axis.

    Returns
    -------
    float

    Examples
    --------
    >>> from findiff.analysis import courant_number
    >>> round(courant_number(2.0, 0.01, 0.05), 12)
    0.4
    """
    if np.ndim(h) == 0:
        return float(np.max(np.abs(np.asarray(velocity))) * dt / np.asarray(h))
    spacings = [float(s) for s in np.asarray(h).reshape(-1)]
    components = list(velocity) if isinstance(velocity, (list, tuple)) else [velocity]
    if len(components) != len(spacings):
        raise ValueError(
            "Got %d velocity components for %d grid spacings."
            % (len(components), len(spacings))
        )
    total = sum(np.abs(np.asarray(a)) * dt / s for a, s in zip(components, spacings))
    return float(np.max(total))


# ---------------------------------------------------------------------------
# Truncation error and modified equation
# ---------------------------------------------------------------------------


def _series(poly, h, num_terms):
    """Taylor coefficients in k of sum_off c exp(i k h off) (1D)."""
    coefs = np.zeros(num_terms, dtype=complex)
    for off, c in poly.items():
        x = off[0]
        term = complex(c)
        for m in range(num_terms):
            coefs[m] += term
            term *= 1j * h * x / (m + 1)
    return coefs


def _series_mul(a, b):
    return np.convolve(a, b)[: len(a)]


def _series_inv(a):
    if a[0] == 0:
        raise ZeroDivisionError("The symbol has a pole at k = 0.")
    result = np.zeros_like(a)
    result[0] = 1 / a[0]
    for m in range(1, len(a)):
        result[m] = -np.dot(a[1 : m + 1], result[m - 1 :: -1][:m]) / a[0]
    return result


def _symbol_series(operator, num_terms):
    """Taylor coefficients in k of the symbol of a 1D operator, and the
    spacing of its grid."""
    axes = _axes_of(operator)
    if len(axes) != 1:
        raise ValueError(
            "The analysis needs an operator along one axis, but this one acts "
            "along %s." % ("no axis" if not axes else "several axes")
        )
    dim = axes.pop()
    ndim = 1 if dim < 0 else dim + 1
    num, den = _rational(operator, ndim)
    k = dim if dim >= 0 else 0
    num = {(off[k],): c for off, c in num.items()}
    den = {(off[k],): c for off, c in den.items()}
    h = _common_spacing(operator)
    return _series_mul(
        _series(num, h, num_terms), _series_inv(_series(den, h, num_terms))
    ), h


def _common_spacing(operator):
    from .operators import Diff

    spacings = set()

    def collect(node):
        if isinstance(node, Diff):
            spacings.add(_spacing(node))
        for child in getattr(node, "children", []):
            collect(child)

    collect(operator)
    if len(spacings) != 1:
        raise ValueError("The derivatives in the operator use different grids.")
    return spacings.pop()


@dataclass(frozen=True)
class ErrorTerm:
    r"""The leading term of the truncation error of a derivative.

    The approximation of :math:`f^{(n)}` is
    :math:`f^{(n)} + c\, h^p f^{(m)} + \ldots` with ``coefficient`` *c*,
    ``power`` *p* (the accuracy order) and ``deriv`` *m*.
    """

    coefficient: float
    power: int
    deriv: int

    def __str__(self) -> str:
        fraction = Fraction(self.coefficient).limit_denominator(10000)
        if abs(float(fraction) - self.coefficient) > 1e-12 * abs(self.coefficient):
            text = "%.6g" % self.coefficient
        else:
            text = str(fraction)
        return "%s h^%d f^(%d)" % (text, self.power, self.deriv)


def leading_error_term(operator: Expression) -> ErrorTerm:
    r"""The leading term of the truncation error of a derivative in the
    interior of a uniform grid.

    For the centered first derivative,
    :math:`(f_{i+1} - f_{i-1}) / (2h) = f' + \tfrac{1}{6} h^2 f''' + \ldots`,
    so the result is ``ErrorTerm(coefficient=1/6, power=2, deriv=3)``.
    Works for explicit, upwind, staggered (at the points of the result) and
    compact derivatives.

    Parameters
    ----------
    operator : Diff
        The derivative.

    Returns
    -------
    ErrorTerm

    Examples
    --------
    >>> from findiff import Diff
    >>> from findiff.analysis import leading_error_term
    >>> print(leading_error_term(Diff(0, 0.1)))
    1/6 h^2 f^(3)
    """
    d = _single_diff(operator, "leading_error_term")
    order = d.order
    num_terms = order + 3
    while True:
        series, h = _symbol_series(d, num_terms)
        # the symbol of the exact derivative is (i k)^order
        series[order] -= 1j**order
        # coefficient of h^(m - order) f^(m): series_m k^m = series_m (-i)^m (ik)^m
        terms = [
            (series[m] * (-1j) ** m / h ** (m - order)).real for m in range(num_terms)
        ]
        scale = max(1.0, max(abs(t) for t in terms))
        for m, c in enumerate(terms):
            if m != order and abs(c) > 1e-9 * scale or m == order and abs(c) > 1e-9:
                if m < order:
                    raise ValueError("The operator does not approximate a derivative.")
                return ErrorTerm(float(c), m - order, m)
        num_terms += 4
        if num_terms > 64:
            raise ValueError("The operator is exact for polynomials of high degree.")


def modified_equation(
    operator: Expression,
    method: str | ButcherTableau | None = None,
    dt: float | None = None,
    max_deriv: int = 4,
) -> dict[int, complex]:
    r"""The modified equation of a scheme for :math:`u_t = L u`.

    The numerical solution of a finite difference scheme solves another
    partial differential equation more accurately than the one it
    approximates (Warming and Hyett, 1974):

    .. math::

        u_t = \sum_m b_m \frac{\partial^m u}{\partial x^m}.

    For the upwind scheme of :math:`u_t + a u_x = 0` with forward Euler,
    :math:`b_1 = -a` and :math:`b_2 = \frac{a h}{2}(1 - \nu)` with the
    Courant number :math:`\nu = a \Delta t / h`: the scheme adds numerical
    diffusion, which vanishes for :math:`\nu = 1`.

    The coefficients follow from the series of :math:`\log R(\Delta t
    \sigma(k)) / \Delta t` in powers of :math:`i k`, where :math:`\sigma`
    is the :func:`symbol` of :math:`L` and :math:`R` the
    :func:`stability function <stability_function>` of the method.

    Parameters
    ----------
    operator : Expression
        The spatial operator :math:`L` along one axis, with constant
        coefficients.
    method : str, ButcherTableau or None
        The time integration method, see :func:`stability_function`. If
        None, the modified equation of the semi-discrete problem (exact in
        time).
    dt : float
        The time step; needed with `method`.
    max_deriv : int
        The highest derivative to include.

    Returns
    -------
    dict
        The coefficients :math:`b_m` of the nonzero terms, by derivative
        order *m*: floats, or complex numbers for operators with complex
        coefficients.

    Examples
    --------
    >>> from findiff import Diff
    >>> from findiff.analysis import modified_equation
    >>> a, h, dt = 1.0, 0.1, 0.05
    >>> upwind = -a * Diff(0, h, upwind=a, acc=1)  # first order upwind
    >>> terms = modified_equation(upwind, "forward-euler", dt)
    >>> round(terms[2], 12)  # a h / 2 * (1 - a dt / h)
    0.025
    """
    if not isinstance(max_deriv, numbers.Integral) or max_deriv < 1:
        raise ValueError("max_deriv must be a positive integer, got %r." % (max_deriv,))
    num_terms = int(max_deriv) + 1
    sigma, h = _symbol_series(operator, num_terms)
    if method is None:
        series = sigma
    else:
        stability = stability_function(method)
        if method in _MULTISTEP_METHODS:
            raise ValueError(
                "The modified equation is available for one-step methods; the "
                "multistep method %r has no single amplification factor." % method
            )
        if dt is None or not dt > 0:
            raise ValueError("A positive time step `dt` is needed with `method`.")
        series = _log_series(stability, dt * sigma) / dt
    result = {}
    # compare the terms for waves of wavenumber 1 / h
    scale = max(abs(series[m] / 1j**m) / h**m for m in range(num_terms))
    for m in range(num_terms):
        b = series[m] / 1j**m
        if abs(b) / h**m > 1e-10 * scale:
            result[m] = float(b.real) if abs(b.imag) <= 1e-10 * abs(b) else b
    return result


def _log_series(stability, z):
    """Series of log(R(z(k))) for the series z(k)."""
    # R(z) as a series: evaluate R on the truncated power series by Horner's
    # scheme for polynomials, and for rational functions via 1/(1 - z).
    probe = _SeriesValue(np.asarray(z, dtype=complex))
    r = stability(probe).coefs
    if abs(r[0]) == 0:
        raise ValueError("The amplification factor vanishes for k = 0.")
    if r[0].real <= 0 and abs(r[0].imag) < 1e-14:
        raise ValueError(
            "The amplification factor of the mode k = 0 is not positive; the "
            "modified equation is not defined."
        )
    # log(r) = log(r0) + log(1 + u) with u = r / r0 - 1
    u = r / r[0]
    u[0] = 0
    result = np.zeros_like(r)
    result[0] = np.log(r[0])
    power = np.zeros_like(r)
    power[0] = 1
    for n in range(1, len(r)):
        power = _series_mul(power, u)
        result += (-1) ** (n + 1) * power / n
    return result


class _SeriesValue:
    """A truncated power series that supports the arithmetic of the
    stability functions."""

    def __init__(self, coefs):
        self.coefs = np.asarray(coefs, dtype=complex)

    def _lift(self, other):
        if isinstance(other, _SeriesValue):
            return other.coefs
        result = np.zeros_like(self.coefs)
        result[0] = other
        return result

    def __add__(self, other):
        return _SeriesValue(self.coefs + self._lift(other))

    __radd__ = __add__

    def __neg__(self):
        return _SeriesValue(-self.coefs)

    def __sub__(self, other):
        return _SeriesValue(self.coefs - self._lift(other))

    def __rsub__(self, other):
        return _SeriesValue(self._lift(other) - self.coefs)

    def __mul__(self, other):
        return _SeriesValue(_series_mul(self.coefs, self._lift(other)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _SeriesValue):
            return _SeriesValue(_series_mul(self.coefs, _series_inv(other.coefs)))
        return _SeriesValue(self.coefs / other)

    def __rtruediv__(self, other):
        return _SeriesValue(_series_mul(self._lift(other), _series_inv(self.coefs)))

    def __pow__(self, n):
        result = self._lift(1)
        for _ in range(int(n)):
            result = _series_mul(result, self.coefs)
        return _SeriesValue(result)
