r"""Derivatives of functions that can be evaluated anywhere.

Unlike the operators of *findiff*, which differentiate values given on a
grid, these functions call a Python function at points they choose: a
finite difference stencil around `x`, with a step that balances the
truncation error against the round-off error. Each result comes with an
estimate of its error.

- :func:`derivative`: the derivative of any order of a function of one
  variable, also at many points at once;
- :func:`gradient`, :func:`jacobian` and :func:`hessian`: for functions of
  several variables.

Three refinements are available. Ridders' method (``richardson=True``)
extrapolates the results for a sequence of decreasing steps to the step
zero and reaches close to machine precision; it checks its result against
a plain difference and finds the scale on which the function varies, if
that is not the distance to the origin. The complex step
(``method="complex"``) evaluates an analytic function at :math:`x + ih` and
gives first derivatives without cancellation, exact to round-off.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from findiff.coefs import coefficients

EPS = float(np.finfo(float).eps)

# Ridders' method: the steps shrink by this factor, at most this many times
_RIDDERS_FACTOR = 1.4
_RIDDERS_STEPS = 12
_RIDDERS_START = 0.1
# a result is accepted when its error estimate does not grow by more
_RIDDERS_SAFE = 2.0
_RIDDERS_ROUNDING = 10.0
# Ridders' method is checked against a plain result. The check compares two
# steps of this ratio; a ratio of integers would hide a periodic function
# of which both steps are periods
_CHECK_RATIO = float(np.sqrt(2.0))
# it is repeated for scales that are smaller by this factor, at most this
# many times
_CHECK_FACTOR = 10.0
_CHECK_LEVELS = 9
# and its error estimate may be too small by this factor
_CHECK_SAFE = 10.0


class DerivativeResult(NamedTuple):
    """The result of :func:`derivative`, :func:`gradient`, :func:`jacobian`
    or :func:`hessian`.

    It unpacks as ``value, error = result`` (the step is the third field).

    .. versionadded:: 0.17.0
    """

    value: Any
    """The derivative: a float for a scalar point, otherwise an array."""
    error: Any
    """An estimate of the absolute error of `value`, of the same shape."""
    step: Any
    """The step that gave `value`, relative to ``max(|x|, 1)`` for each
    variable, or the absolute step if one was given."""


def _check_order(n):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError("The derivative order `n` must be an integer, got %r." % (n,))
    if n < 1:
        raise ValueError("The derivative order `n` must be positive, got %r." % (n,))


def _check_acc(acc, method):
    if isinstance(acc, bool) or not isinstance(acc, numbers.Integral):
        raise TypeError("`acc` must be a positive even integer, got %r." % (acc,))
    if acc < 1 or acc % 2:
        raise ValueError("`acc` must be a positive even integer, got %r." % (acc,))


def _check_method(method, allowed=("central", "forward", "backward", "complex")):
    if method not in allowed:
        raise ValueError(
            "Unknown method %r; use %s." % (method, ", ".join(repr(m) for m in allowed))
        )


def _check_step(step):
    if step is None:
        return None
    step = np.asarray(step, dtype=float)
    if not np.all(np.isfinite(step)) or not np.all(step > 0):
        raise ValueError("The step must be positive, got %r." % (step,))
    return step


def _stencil(n, acc, method):
    """Offsets and weights for unit step, and the order of the error."""
    scheme = coefficients(deriv=n, acc=acc)
    key = {"central": "center", "forward": "forward", "backward": "backward"}[method]
    weights = np.array(scheme[key]["coefficients"], dtype=float)
    offsets = np.array(scheme[key]["offsets"], dtype=float)
    keep = weights != 0
    return offsets[keep], weights[keep], int(scheme[key]["accuracy"])


def _plain(D, order, t):
    """The result at the relative step t, and an error estimate from the
    result at 2t and the round-off."""
    value, rounding = D(t)
    coarse, coarse_rounding = D(2 * t)
    truncation = np.abs(value - coarse) / (2**order - 1)
    return value, truncation + rounding, t


def _finite_start(D, t0):
    """The first step from t0, t0 / 2, t0 / 4, ... where the stencil gives
    finite values, so that the first steps stay clear of singularities,
    and the result for this step."""
    t = t0
    for _ in range(40):
        with np.errstate(all="ignore"):
            result = D(t)
        if np.all(np.isfinite(result[0])):
            return t, result
        t = t / 2
    raise ValueError(
        "The function is not finite near the point, even for a step of %g." % t0
    )


def _ridders(D, powers, t0):
    """Ridders' method: Neville's extrapolation of D(t) to t = 0 for the
    steps t0, t0 / c, t0 / c^2, ..., with the error terms t^powers[j]."""
    c = _RIDDERS_FACTOR
    t, first = _finite_start(D, t0)
    previous = None
    best = error = step = None
    done = None
    for i in range(_RIDDERS_STEPS):
        value, rounding = first if i == 0 else D(t)
        row = [value]
        if i == 0:
            best = value
            error = np.full(np.shape(value), np.inf)
            step = np.full(np.shape(value), t)
            done = np.zeros(np.shape(value), dtype=bool)
        else:
            for j in range(1, i + 1):
                factor = c ** powers[j - 1]
                row.append((factor * row[j - 1] - previous[j - 1]) / (factor - 1))
                estimate = np.maximum(
                    np.maximum(
                        np.abs(row[j] - row[j - 1]), np.abs(row[j] - previous[j - 1])
                    ),
                    # the extrapolation amplifies the round-off of the values
                    _RIDDERS_ROUNDING * rounding,
                )
                better = (estimate <= error) & ~done
                best = np.where(better, row[j], best)
                error = np.where(better, estimate, error)
                step = np.where(better, t, step)
            # stop where the extrapolation stops improving
            growing = np.abs(row[i] - previous[i - 1]) >= _RIDDERS_SAFE * error
            done = done | growing
            if np.all(done):
                break
        previous = row
        t = t / c
    return best, error, step


def _powers(order, symmetric):
    step = 2 if symmetric else 1
    return [order + step * k for k in range(_RIDDERS_STEPS)]


def _checked_ridders(D, powers, check, order, n):
    """Ridders' method with the default start, checked against a plain
    result.

    Ridders' method presumes that the function is smooth over its first
    steps. Where the function varies on a far shorter scale, the tableau
    and its error estimate are meaningless, and nothing in the tableau
    tells. The plain result of the stencil `check` of the order `order`
    does: its step is smaller by orders of magnitude.

    The plain step balances truncation and round-off for a function that
    varies on the scale max(|x|, 1). Where truncation dominates instead,
    the function varies on a shorter scale, and the plain result is taken
    for the scales 1/10, 1/100, ... of it (the levels), down to the level
    of which the step fits. Where the extrapolation differs from this
    plain result by more than the error estimate of the latter allows, it
    starts again from the steps of that level and of the following ones,
    until the two agree. Where they never do, the first extrapolation
    stands, with an error estimate that is not smaller than the difference.
    """
    c = _CHECK_FACTOR
    t_plain = EPS ** (1 / (order + n))
    # the plain step of a level fits while the scale of the function is
    # not shorter than that of the level by more than half a level
    limit = c ** ((order + n) / 2)

    def plain(level):
        t, coarse = _finite_start(check, _CHECK_RATIO * t_plain / c**level)
        t = t / _CHECK_RATIO
        value, rounding = check(t)
        truncation = np.abs(value - coarse[0]) / (_CHECK_RATIO**order - 1)
        return value, truncation, rounding, t

    value, error, step = _ridders(D, powers, _RIDDERS_START)
    reference, truncation, rounding, used = plain(0)
    tolerance = truncation + rounding
    t = np.full(np.shape(value), used)
    first = np.ones(np.shape(value), dtype=int)
    # the level of which the plain step fits: the truncation error has
    # fallen with the step as a truncation error does, which tells it from
    # noise, and no longer dominates
    search = truncation > limit * rounding
    level = 0
    while np.any(search) and level < _CHECK_LEVELS:
        level += 1
        last, expected = used, truncation
        finer, truncation, rounding, used = plain(level)
        expected = 2 * (expected * (used / last) ** order + rounding)
        found = search & (truncation <= limit * rounding) & (truncation <= expected)
        reference = np.where(found, finer, reference)
        tolerance = np.where(found, truncation + rounding, tolerance)
        t = np.where(found, used, t)
        first = np.where(found, level, first)
        search = search & ~found

    def differs(candidate):
        return np.abs(candidate - reference) > _CHECK_SAFE * tolerance

    # the extrapolation starts again where the plain result contradicts
    # it, from the first level on that the plain result allows and as long
    # as the steps are larger than the plain one
    contradicted = differs(value)
    left = contradicted & ~search
    level = int(np.min(first, where=left, initial=_CHECK_LEVELS + 1))
    while True:
        t0 = _RIDDERS_START / c**level
        left = left & (t0 >= t)
        if not np.any(left):
            break
        active = left & (level >= first)
        if np.any(active):
            candidate, estimate, used = _ridders(D, powers, t0)
            confirmed = active & ~differs(candidate)
            # the first result stays if it is the more accurate one and
            # the confirmed one agrees with it
            agrees = np.abs(candidate - value) <= _RIDDERS_SAFE * (error + estimate)
            replace = confirmed & ~(agrees & (error <= estimate))
            value = np.where(replace, candidate, value)
            error = np.where(replace, estimate, error)
            step = np.where(replace, used, step)
            contradicted = contradicted & ~confirmed
            left = left & ~confirmed
        level += 1
    error = np.where(contradicted, np.maximum(error, np.abs(value - reference)), error)
    return value, error, step


def _evaluate(f, points):
    """f at an array of points, vectorized if f allows it."""
    try:
        values = np.asarray(f(points))
        if values.shape[: points.ndim] == points.shape:
            return values
    except (TypeError, ValueError):
        pass
    flat = [np.asarray(f(p)) for p in points.reshape(-1)]
    values = np.array(flat)
    return values.reshape(points.shape + values.shape[1:])


def _finish(result, scalar):
    value, error, step = result
    if scalar:
        value, error, step = value[()], error[()], step[()]
        value = complex(value) if np.iscomplexobj(value) else float(value)
        error, step = float(error), float(step)
    return DerivativeResult(value, error, step)


def _representable(x, h, reach):
    """The step closest to h for which the points x + k h with |k| <= reach
    are floating point numbers, so that the function is evaluated at the
    points of the stencil and not next to them."""
    unit = np.spacing(np.abs(x) + reach * h)
    return np.maximum(np.round(h / unit), 1.0) * unit


def _scales(x, step):
    """The steps are relative to max(|x|, 1), or absolute if given."""
    if step is not None:
        return np.ones_like(x, dtype=float), step
    return np.maximum(np.abs(x), 1.0), None


def _engine(displaced, x, n, acc, step, method, richardson):
    """The derivative of order n along the directions of `displaced`.

    `displaced(d)` returns the function values for displacements d, an
    array of the shape (number of offsets,) + x.shape, which may be
    complex for the complex step.
    """
    scale, given = _scales(x, step)
    if method == "complex":
        if n != 1:
            raise ValueError(
                "The complex step gives first derivatives only; use another "
                "method for n=%d." % n
            )
        if richardson:
            raise ValueError(
                "The complex step is exact to round-off and needs no "
                "Richardson extrapolation."
            )
        t = 1e-20 if given is None else given
        h = t * scale
        values = displaced(np.asarray(1j * h)[None])[0]
        hh = h.reshape(h.shape + (1,) * (values.ndim - h.ndim))
        value = np.imag(values) / hh
        error = EPS * np.abs(value) + 1e-300
        return value, error, np.broadcast_to(t, np.shape(value)) * 1.0

    def difference(acc):
        offsets, weights, order = _stencil(n, acc, method)
        reach, span = np.max(np.abs(offsets)), np.ptp(offsets)

        def D(t):
            h = _representable(x, t * scale, reach)
            d = offsets.reshape((-1,) + (1,) * h.ndim) * h
            F = displaced(d)
            if np.iscomplexobj(F):
                F = F.astype(complex)
            tail = (1,) * (F.ndim - 1 - h.ndim)
            hh = h.reshape(h.shape + tail)
            value = np.tensordot(weights, F, axes=1) / hh**n
            # the round-off of the values and of the argument, to which the
            # function responds with its slope
            slope = np.max(np.abs(F - F[0]), axis=0) / (span * hh)
            distance = np.broadcast_to(np.abs(x), h.shape).reshape(hh.shape)
            size = np.tensordot(np.abs(weights), np.abs(F), axes=1)
            size = size + np.sum(np.abs(weights)) * distance * slope
            return value, EPS * size / hh**n

        return D, order

    D, order = difference(acc)
    if richardson:
        powers = _powers(order, method == "central")
        if given is not None:
            return _ridders(D, powers, given)
        check, low = (D, order) if acc == 2 else difference(2)
        return _checked_ridders(D, powers, check, low, n)
    t = EPS ** (1 / (order + n)) if given is None else given
    value, error, t = _plain(D, order, t)
    return value, error, np.broadcast_to(t, np.shape(value)) * 1.0


def derivative(
    f: Callable[[Any], Any],
    x: Any,
    n: int = 1,
    acc: int = 2,
    step: float | None = None,
    method: str = "central",
    richardson: bool = False,
) -> DerivativeResult:
    r"""The derivative of order `n` of a function of one variable.

    The function is evaluated on a finite difference stencil around `x`
    with the coefficients of :func:`~findiff.coefficients`. Without a given
    step, the step is :math:`h = \epsilon^{1/(p+n)} \max(|x|, 1)` for the
    error order :math:`p` and the machine precision :math:`\epsilon`, which
    balances the truncation error :math:`\propto h^p` against the round-off
    error :math:`\propto \epsilon / h^n`.

    Parameters
    ----------
    f : callable
        The function. It is called with arrays of points of the shape of
        `x` (with an extra leading axis) if it accepts them, and with single
        points otherwise. It may return complex values.
    x : float or array
        The point, or an array of points.
    n : int
        The order of the derivative.
    acc : int
        The accuracy order of the stencil, even.
    step : float, optional
        The absolute step. With ``richardson=True``, the first of the
        decreasing steps.
    method : str
        ``"central"``, ``"forward"``, ``"backward"`` (stencils on one side
        only, for functions that are not defined on the other) or
        ``"complex"``: :math:`f'(x) \approx \operatorname{Im} f(x + ih)/h`
        for functions that are analytic and accept complex arguments; first
        derivatives only, exact to round-off (Squire and Trefethen, 1998).
    richardson : bool
        Ridders' method: extrapolate the results for the steps
        :math:`h_0, h_0/1.4, h_0/1.4^2, \ldots` to the step zero with
        Neville's scheme, and stop when the extrapolation no longer improves
        (Ridders, 1982). It costs up to 12 stencils and gains several
        digits. Without a given step, :math:`h_0 = 0.1 \max(|x|, 1)`, and
        the result is checked against a plain difference with a small
        step, which costs 2 more stencils. Where the two contradict each
        other, the function varies on a shorter scale than
        :math:`\max(|x|, 1)`, like :math:`\sin x` at :math:`x = 1000`:
        the scale is found from plain differences with smaller steps, and
        the extrapolation starts again from steps that fit it.

    Returns
    -------
    DerivativeResult
        ``value``, an estimate of its absolute ``error``, and the ``step``.
        The error estimate compares two steps (or two extrapolations) and
        adds the round-off; it is an estimate, not a bound.

    Notes
    -----
    The default steps presume that the function varies on the scale
    :math:`\max(|x|, 1)` and that it is computed to machine precision.
    For a function that varies on a much shorter scale, the plain default
    step is too large, the more so the higher `acc`; ``richardson=True``
    finds the scale by itself, down to :math:`10^{-9} \max(|x|, 1)`. For
    a function with noise above the machine precision, give a `step` far
    above the default, with or without ``richardson=True``.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import derivative
    >>> result = derivative(np.exp, 1.0)
    >>> bool(abs(result.value - np.e) < 1e-9)
    True
    >>> value, error = derivative(np.exp, 1.0, richardson=True)[:2]
    >>> bool(abs(value - np.e) < 1e-12 and error < 1e-10)
    True
    >>> bool(derivative(np.exp, 1.0, method="complex").value == np.e)
    True
    >>> result = derivative(np.sin, 1000.0, richardson=True)
    >>> bool(abs(result.value - np.cos(1000.0)) < 1e-12)
    True

    .. versionadded:: 0.17.0
    """
    _check_order(n)
    _check_method(method)
    if method != "complex":
        _check_acc(acc, method)
    step = _check_step(step)
    scalar = np.ndim(x) == 0
    x = np.asarray(x, dtype=float)

    def displaced(d):
        return _evaluate(f, x + d)

    return _finish(_engine(displaced, x, n, acc, step, method, richardson), scalar)


def _vector_point(x):
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("`x` must be a point: a 1D array of numbers.") from None
    if x.ndim != 1 or len(x) == 0:
        raise ValueError(
            "`x` must be a point: a 1D array of numbers, got shape %r." % (x.shape,)
        )
    return x


def _partials(f, x, acc, step, method, richardson):
    """The first partial derivatives of f at x, along axis 0 of the result
    after the axes of f(x)."""
    m = len(x)
    eye = np.eye(m)

    def displaced(d):
        # d has the shape (offsets, m): one displacement per variable
        values = [
            [np.asarray(f(x + d[k, i] * eye[i])) for i in range(m)]
            for k in range(d.shape[0])
        ]
        return np.array(values)

    return _engine(displaced, x, 1, acc, step, method, richardson)


def gradient(
    f: Callable[[Any], Any],
    x: Any,
    acc: int = 2,
    step: float | None = None,
    method: str = "central",
    richardson: bool = False,
) -> DerivativeResult:
    r"""The gradient of a scalar function of several variables.

    Each partial derivative is computed as by :func:`derivative`, along one
    variable, with a step relative to that variable.

    Parameters
    ----------
    f : callable
        The function, called with a 1D array of the variables; it returns
        a number.
    x : array
        The point, a 1D array.
    acc, step, method, richardson
        As for :func:`derivative`.

    Returns
    -------
    DerivativeResult
        ``value`` and ``error`` are arrays of the length of `x`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff.functions import gradient
    >>> g = gradient(lambda v: v[0] ** 2 * v[1], [1.0, 2.0], acc=4)
    >>> np.round(g.value, 8).tolist()
    [4.0, 1.0]

    .. versionadded:: 0.17.0
    """
    _check_method(method)
    if method != "complex":
        _check_acc(acc, method)
    x = _vector_point(x)
    result = _partials(f, x, acc, _check_step(step), method, richardson)
    if np.ndim(result[0]) != 1:
        raise ValueError(
            "The function must return a number; for vector functions use jacobian."
        )
    return DerivativeResult(*result)


def jacobian(
    f: Callable[[Any], Any],
    x: Any,
    acc: int = 2,
    step: float | None = None,
    method: str = "central",
    richardson: bool = False,
) -> DerivativeResult:
    r"""The Jacobian matrix :math:`\partial f_i / \partial x_j` of a vector
    function of several variables.

    Parameters
    ----------
    f : callable
        The function, called with a 1D array of the variables; it returns
        a 1D array.
    x : array
        The point, a 1D array.
    acc, step, method, richardson
        As for :func:`derivative`.

    Returns
    -------
    DerivativeResult
        ``value`` and ``error`` of the shape ``(len(f(x)), len(x))``.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff.functions import jacobian
    >>> polar = lambda v: np.array([v[0] * np.cos(v[1]), v[0] * np.sin(v[1])])
    >>> J = jacobian(polar, [2.0, 0.0], method="complex").value
    >>> J.tolist()
    [[1.0, 0.0], [0.0, 2.0]]

    .. versionadded:: 0.17.0
    """
    _check_method(method)
    if method != "complex":
        _check_acc(acc, method)
    x = _vector_point(x)
    value, error, step_used = _partials(
        f, x, acc, _check_step(step), method, richardson
    )
    if np.ndim(value) != 2:
        raise ValueError(
            "The function must return a 1D array; for scalar functions use gradient."
        )
    # the partial derivatives are along the first axis: transpose
    return DerivativeResult(value.T, error.T, step_used.T)


def hessian(
    f: Callable[[Any], Any],
    x: Any,
    acc: int = 2,
    step: float | None = None,
    richardson: bool = False,
) -> DerivativeResult:
    r"""The Hessian matrix :math:`\partial^2 f / \partial x_i \partial x_j`
    of a scalar function of several variables.

    The diagonal uses the central stencils of the second derivative, the
    other entries the products of central stencils of first derivatives
    along the two variables, all of the accuracy order `acc`. The result
    is symmetric.

    Parameters
    ----------
    f : callable
        The function, called with a 1D array of the variables; it returns
        a number.
    x : array
        The point, a 1D array.
    acc : int
        The accuracy order, even.
    step : float, optional
        The absolute step for all variables (the first one with
        ``richardson=True``).
    richardson : bool
        Ridders' extrapolation to the step zero, as for :func:`derivative`.

    Returns
    -------
    DerivativeResult
        ``value`` and ``error`` of the shape ``(len(x), len(x))``.

    Examples
    --------
    The Rosenbrock function has the Hessian ``[[802, -400], [-400, 200]]``
    at its minimum:

    >>> import numpy as np
    >>> from findiff.functions import hessian
    >>> rosenbrock = lambda v: (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2
    >>> np.round(hessian(rosenbrock, [1.0, 1.0]).value, 4).tolist()
    [[802.0, -400.0], [-400.0, 200.0]]

    .. versionadded:: 0.17.0
    """
    _check_acc(acc, "central")
    x = _vector_point(x)
    step = _check_step(step)
    m = len(x)
    scale = np.ones(m) if step is not None else np.maximum(np.abs(x), 1.0)
    eye = np.eye(m)

    def difference(acc):
        second_offsets, second_weights, order = _stencil(2, acc, "central")
        first_offsets, first_weights, _ = _stencil(1, acc, "central")
        W = np.outer(first_weights, first_weights)
        reach = max(np.max(np.abs(second_offsets)), np.max(np.abs(first_offsets)))
        span, wide = np.ptp(first_offsets), np.ptp(second_offsets)
        size = np.abs(x) / scale

        def D(t):
            h = _representable(x, t * scale, reach)
            value = np.empty((m, m))
            rounding = np.empty((m, m))
            for i in range(m):
                F = np.array([float(f(x + o * h[i] * eye[i])) for o in second_offsets])
                value[i, i] = second_weights @ F / h[i] ** 2
                # the round-off of the values and of the argument, as for
                # the derivatives of one variable
                slope = np.max(np.abs(F - F[0])) / (wide * t)
                rounding[i, i] = (
                    EPS
                    * np.abs(second_weights)
                    @ (np.abs(F) + size[i] * slope)
                    / h[i] ** 2
                )
                for j in range(i):
                    F = np.array(
                        [
                            [
                                float(f(x + a * h[i] * eye[i] + b * h[j] * eye[j]))
                                for b in first_offsets
                            ]
                            for a in first_offsets
                        ]
                    )
                    value[i, j] = value[j, i] = np.sum(W * F) / (h[i] * h[j])
                    slope = (
                        size[i] * np.max(np.abs(F - F[:1]))
                        + size[j] * np.max(np.abs(F - F[:, :1]))
                    ) / (span * t)
                    rounding[i, j] = rounding[j, i] = (
                        EPS * np.sum(np.abs(W) * (np.abs(F) + slope)) / (h[i] * h[j])
                    )
            return value, rounding

        return D, order

    D, order = difference(acc)
    if richardson:
        powers = _powers(order, True)
        if step is not None:
            result = _ridders(D, powers, step)
        else:
            check, low = (D, order) if acc == 2 else difference(2)
            result = _checked_ridders(D, powers, check, low, 2)
    else:
        t = EPS ** (1 / (order + 2)) if step is None else step
        value, error, t = _plain(D, order, t)
        result = (value, error, np.full((m, m), float(t)))
    return DerivativeResult(*result)
