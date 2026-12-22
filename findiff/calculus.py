r"""The classical calculus of finite differences.

The difference operators on a grid with spacing :math:`h`,

.. math::

    E f(x) = f(x + h), \quad
    \Delta = E - 1, \quad
    \nabla = 1 - E^{-1},

    \delta = E^{1/2} - E^{-1/2}, \quad
    \mu = \tfrac{1}{2}\left(E^{1/2} + E^{-1/2}\right),

are functions of the derivative :math:`D` through Taylor's theorem,
:math:`E = e^{hD}`. This module expresses any of these operators by any
other (:func:`operator_series`) and turns the result into a stencil
(:func:`stencil`), interpolates tabulated values with the formulas of
Newton, Stirling and Bessel (:class:`DifferenceInterpolation`), integrates
them with Gregory's formula (:func:`gregory`), and does the calculus of
sums: indefinite sums (:func:`indefinite_sum`), the Euler-Maclaurin formula
(:func:`euler_maclaurin`) and linear difference equations
(:func:`solve_recurrence`).

The symbolic functions use SymPy, which is imported when they are called.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, factorial
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "DifferenceInterpolation",
    "euler_maclaurin",
    "gregory",
    "gregory_weights",
    "indefinite_sum",
    "operator_series",
    "solve_recurrence",
    "stencil",
]

# The operators as functions of t = hD, and the bases in which an operator
# can be expanded, with t as a function of the basis operator x.
_NAMES = ("D", "E", "Delta", "Nabla", "delta", "mu")
_BASES = ("D", "Delta", "Nabla", "delta")


def _operators(t):
    from sympy import cosh, exp, sinh

    return {
        "D": t,
        "E": exp(t),
        "Delta": exp(t) - 1,
        "Nabla": 1 - exp(-t),
        "delta": 2 * sinh(t / 2),
        "mu": cosh(t / 2),
    }


def _inverse(basis, x):
    """hD as a function of the basis operator x."""
    from sympy import asinh, log

    return {
        "D": x,
        "Delta": log(1 + x),
        "Nabla": -log(1 - x),
        "delta": 2 * asinh(x / 2),
    }[basis]


def _parse(operator, t):
    from sympy import Expr, Symbol, sympify

    if isinstance(operator, str):
        try:
            expression = sympify(operator, locals={n: Symbol(n) for n in _NAMES})
        except Exception as error:  # SympifyError, SyntaxError, TypeError
            raise ValueError(
                "Cannot read the operator %r: %s" % (operator, error)
            ) from None
    elif isinstance(operator, Expr):
        expression = operator
    else:
        raise TypeError(
            "The operator must be a string such as 'D**2' or 'mu*delta', or a "
            "SymPy expression in the symbols %s." % ", ".join(_NAMES)
        )
    unknown = {s.name for s in expression.free_symbols} - set(_NAMES)
    if unknown:
        raise ValueError(
            "Unknown symbols %s in the operator; use %s, where D stands for "
            "h times the derivative." % (sorted(unknown), ", ".join(_NAMES))
        )
    replacements = _operators(t)
    return expression.subs({s: replacements[s.name] for s in expression.free_symbols})


def _symbol(basis):
    from sympy import Symbol

    return Symbol(basis)


def operator_series(operator: Any, basis: str = "Delta", order: int = 6) -> Any:
    r"""Expresses a difference operator by a power series in another one.

    Parameters
    ----------
    operator : str or SymPy expression
        A function of the operators ``D`` (which stands for :math:`hD`, the
        derivative times the grid spacing), ``E`` (the shift), ``Delta``
        (the forward difference), ``Nabla`` (the backward difference),
        ``delta`` (the central difference) and ``mu`` (the average), such as
        ``"D**2"``, ``"1/D"``, ``"E**3"`` or ``"mu*delta"``.
    basis : {'Delta', 'Nabla', 'delta', 'D'}
        The operator in whose powers to expand.
    order : int
        The highest power of the basis operator in the result.

    Returns
    -------
    SymPy expression
        A polynomial (with a few negative powers, for operators like
        ``1/D``) in the symbol named like `basis`.

    Examples
    --------
    The derivative by forward differences, :math:`hD = \ln(1 + \Delta)`:

    >>> operator_series("D", "Delta", order=4)
    -Delta**4/4 + Delta**3/3 - Delta**2/2 + Delta

    The second derivative by central differences:

    >>> operator_series("D**2", "delta", order=6)
    delta**6/90 - delta**4/12 + delta**2
    """
    from sympy import Symbol, series

    if basis not in _BASES:
        raise ValueError(
            "Unknown basis %r; use one of %s." % (basis, ", ".join(_BASES))
        )
    order = int(order)
    if order < 0:
        raise ValueError("`order` must not be negative.")
    t = Symbol("t")
    expression = _parse(operator, t)
    x = _symbol(basis)
    if basis == "D":
        expanded = expression.subs(t, x)
    else:
        expanded = expression.subs(t, _inverse(basis, x))
    return series(expanded, x, 0, order + 1).removeO()


def stencil(expression: Any, basis: str | None = None) -> dict[Any, Any]:
    r"""The stencil of a polynomial in difference operators: the weights of
    the values :math:`f(x + kh)` by their offsets :math:`k`.

    Parameters
    ----------
    expression : str or SymPy expression
        A polynomial in ``E``, ``Delta``, ``Nabla``, ``delta`` and ``mu``,
        such as the result of :func:`operator_series`, or an operator in
        these symbols as a string. Odd powers of ``delta`` and ``mu`` reach
        the points halfway between the grid points.
    basis : str, optional
        Not needed; kept for symmetry with :func:`operator_series`.

    Returns
    -------
    dict
        The weights (SymPy rationals) by offset (integers, or SymPy
        rationals for half offsets), sorted by offset. Divide the weights by
        :math:`h^m` for an operator :math:`(hD)^m`.

    Examples
    --------
    >>> stencil(operator_series("D", "Delta", order=3))
    {0: -11/6, 1: 3, 2: -3/2, 3: 1/3}
    >>> stencil("delta**2")
    {-1: 1, 0: -2, 1: 1}
    """
    from sympy import Expr, Rational, Symbol, expand, sympify

    if isinstance(expression, str):
        expression = sympify(expression, locals={n: Symbol(n) for n in _NAMES})
    if not isinstance(expression, Expr):
        raise TypeError("The expression must be a string or a SymPy expression.")
    names = {s.name for s in expression.free_symbols}
    if "D" in names:
        raise ValueError(
            "The expression contains D; expand it in differences first, "
            "e.g. with operator_series(expression, 'Delta')."
        )
    unknown = names - set(_NAMES)
    if unknown:
        raise ValueError(
            "Unknown symbols %s; a stencil is made of E, Delta, Nabla, delta "
            "and mu." % sorted(unknown)
        )
    # s is the shift by half a grid step, E = s**2.
    s = Symbol("s")
    shifts = {
        "E": s**2,
        "Delta": s**2 - 1,
        "Nabla": 1 - s**-2,
        "delta": s - 1 / s,
        "mu": (s + 1 / s) / 2,
    }
    polynomial = expand(
        expression.subs({sym: shifts[sym.name] for sym in expression.free_symbols})
    )
    weights: dict[Any, Any] = {}
    for term, coefficient in polynomial.as_coefficients_dict().items():
        power = term.as_powers_dict().get(s, 0)
        rest = term / s**power
        if rest.free_symbols:
            raise ValueError("The expression is not a polynomial in the operators.")
        offset = Rational(power, 2)
        if offset.q == 1:
            offset = int(offset)
        weights[offset] = weights.get(offset, 0) + coefficient * rest
    return {k: weights[k] for k in sorted(weights) if weights[k] != 0}


class DifferenceInterpolation:
    r"""Interpolation of tabulated values with the classical formulas of
    finite differences.

    The values :math:`y_i = f(x_0 + i h)` are given on equidistant points.
    Between them, :math:`f(x_0 + (i + s) h)` is approximated by the
    polynomial of degree `degree` through the nearest points, written with
    the differences of the values at a base point :math:`i`:

    - ``"newton-forward"`` (Gregory-Newton),
      :math:`\sum_k \binom{s}{k} \Delta^k y_i`, with the points
      :math:`i, \ldots, i + m`;
    - ``"newton-backward"``,
      :math:`\sum_k \binom{s + k - 1}{k} \nabla^k y_i`, with the points
      :math:`i - m, \ldots, i`;
    - ``"stirling"``, the central formula for an even degree, with the
      points :math:`i - m/2, \ldots, i + m/2` around the nearest point;
    - ``"bessel"``, the central formula for an odd degree, with the points
      around the middle of the interval that contains :math:`x`.

    Near the ends of the table, the points are moved inside. Through the
    same points, all formulas give the same polynomial; they differ in which
    points they choose.

    Parameters
    ----------
    y : array_like
        The values, along the first axis; further axes are interpolated
        alike.
    x0, h : float
        The first point and the spacing of the points.
    formula : {'newton-forward', 'newton-backward', 'stirling', 'bessel'}
        The formula.
    degree : int or None
        The degree of the polynomial; by default 4 for Stirling's formula
        and 3 for the others.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(0, 1, 11)
    >>> f = DifferenceInterpolation(np.sin(x), x0=0, h=0.1, formula="stirling")
    >>> bool(abs(f(0.537) - np.sin(0.537)) < 1e-7)
    True
    """

    _DEFAULT_DEGREES = {
        "newton-forward": 3,
        "newton-backward": 3,
        "stirling": 4,
        "bessel": 3,
    }

    def __init__(
        self,
        y: ArrayLike,
        x0: float = 0.0,
        h: float = 1.0,
        formula: str = "newton-forward",
        degree: int | None = None,
    ) -> None:
        if formula not in self._DEFAULT_DEGREES:
            raise ValueError(
                "Unknown formula %r; use one of %s."
                % (formula, ", ".join(self._DEFAULT_DEGREES))
            )
        degree = self._DEFAULT_DEGREES[formula] if degree is None else int(degree)
        if degree < 0:
            raise ValueError("The degree must not be negative.")
        if formula == "stirling" and degree % 2:
            raise ValueError(
                "Stirling's formula has an even degree; use Bessel's formula "
                "for odd degrees."
            )
        if formula == "bessel" and degree % 2 == 0:
            raise ValueError(
                "Bessel's formula has an odd degree; use Stirling's formula "
                "for even degrees."
            )
        y = np.asarray(y)
        if y.ndim == 0:
            raise ValueError("`y` must have at least one axis.")
        if len(y) < degree + 1:
            raise ValueError(
                "A polynomial of degree %d needs %d values, but there are %d."
                % (degree, degree + 1, len(y))
            )
        h = float(h)
        if not np.isfinite(h) or h == 0:
            raise ValueError("`h` must be finite and not zero.")
        self.y = y
        self.x0 = float(x0)
        self.h = h
        self.formula = formula
        self.degree = degree
        self.table = [y]
        for _ in range(degree):
            self.table.append(np.diff(self.table[-1], axis=0))

    def __repr__(self):
        return "DifferenceInterpolation(%d values, %s, degree %d)" % (
            len(self.y),
            self.formula,
            self.degree,
        )

    def _forward(self, k, index):
        """The forward difference of order k at the points `index`."""
        return self.table[k][index]

    def __call__(self, x: ArrayLike) -> np.ndarray:
        """The interpolated values at the points `x`."""
        x = np.asarray(x, dtype=float)
        p = (x - self.x0) / self.h
        n, m = len(self.y), self.degree
        extra = (1,) * (self.y.ndim - 1)

        def column(values):
            return np.reshape(values, values.shape + extra)

        if self.formula == "newton-forward":
            base = np.clip(np.floor(p), 0, n - 1 - m).astype(int)
            s = column(p - base)
            result = 0
            weight = 1
            for k in range(m + 1):
                result = result + weight * self._forward(k, base)
                weight = weight * (s - k) / (k + 1)
            return result

        if self.formula == "newton-backward":
            base = np.clip(np.ceil(p), m, n - 1).astype(int)
            s = column(p - base)
            result = 0
            weight = 1
            for k in range(m + 1):
                result = result + weight * self._forward(k, base - k)
                weight = weight * (s + k) / (k + 1)
            return result

        if self.formula == "stirling":
            r = m // 2
            base = np.clip(np.round(p), r, n - 1 - r).astype(int)
            s = column(p - base)
            result = self._forward(0, base)
            product = 1  # s**2 (s**2 - 1) ... (s**2 - (j-1)**2) / s**2
            for j in range(1, r + 1):
                odd = (
                    self._forward(2 * j - 1, base - j)
                    + self._forward(2 * j - 1, base - j + 1)
                ) / 2
                even = self._forward(2 * j, base - j)
                result = (
                    result
                    + s * product / factorial(2 * j - 1) * odd
                    + s**2 * product / factorial(2 * j) * even
                )
                product = product * (s**2 - j**2)
            return result

        # Bessel
        r = (m - 1) // 2
        base = np.clip(np.floor(p), r, n - 2 - r).astype(int)
        s = column(p - base)
        result = (self._forward(0, base) + self._forward(0, base + 1)) / 2 + (
            s - 0.5
        ) * self._forward(1, base)
        binomial = 1  # binom(s + j - 1, 2j)
        for j in range(1, r + 1):
            binomial = binomial * (s + j - 1) * (s - j) / ((2 * j - 1) * (2 * j))
            even = (
                self._forward(2 * j, base - j) + self._forward(2 * j, base - j + 1)
            ) / 2
            odd = self._forward(2 * j + 1, base - j)
            result = result + binomial * even + (s - 0.5) * binomial / (2 * j + 1) * odd
        return result


def _gregory_coefficients(order):
    """The coefficients of x / ln(1 + x) = sum G_k x^k, k = 0 ... order."""
    G = [Fraction(1)]
    for k in range(1, order + 1):
        G.append(-sum((-1) ** j * G[k - j] / (j + 1) for j in range(1, k + 1)))
    return G


def gregory_weights(n: int, order: int = 4) -> np.ndarray:
    r"""The weights of Gregory's quadrature formula for `n` equidistant
    points with spacing 1.

    Gregory's formula is the trapezoidal rule with corrections by the
    forward differences at the left end and the backward differences at the
    right end,

    .. math::

        \int_{x_0}^{x_N} f\,dx \approx h \Bigl[\tfrac12 f_0 + f_1 + \ldots
        + \tfrac12 f_N - \tfrac{1}{12}(\nabla f_N - \Delta f_0)
        - \tfrac{1}{24}(\nabla^2 f_N + \Delta^2 f_0)
        - \tfrac{19}{720}(\nabla^3 f_N - \Delta^3 f_0) - \ldots\Bigr],

    up to the differences of order `order`, which gives the accuracy order
    ``order + 2``. The interior weights are those of the trapezoidal rule:
    only the points near the ends get other weights.

    Parameters
    ----------
    n : int
        The number of points, at least ``order + 1``.
    order : int
        The highest order of the differences, 0 for the trapezoidal rule.
    """
    n, order = int(n), int(order)
    if order < 0:
        raise ValueError("`order` must not be negative.")
    if n < max(order + 1, 2):
        raise ValueError(
            "Gregory's formula with differences up to order %d needs at least "
            "%d points, but there are %d." % (order, max(order + 1, 2), n)
        )
    G = _gregory_coefficients(order + 1)
    weights = [Fraction(1)] * n
    weights[0] = weights[-1] = Fraction(1, 2)
    for k in range(1, order + 1):
        c = -G[k + 1] * (-1) ** (k + 1)  # 1/12, 1/24, 19/720, 3/160, ...
        for j in range(k + 1):
            binomial = comb(k, j)
            # - c * Nabla^k f_N
            weights[n - 1 - j] -= c * (-1) ** j * binomial
            # - c * (-1)^k * Delta^k f_0
            weights[j] -= c * (-1) ** k * (-1) ** (k - j) * binomial
    return np.array([float(w) for w in weights])


def gregory(y: ArrayLike, h: float = 1.0, order: int = 4, axis: int = -1) -> Any:
    r"""The integral of equidistant samples by Gregory's formula.

    Parameters
    ----------
    y : array_like
        The values of the function at equidistant points, along `axis`.
    h : float
        The spacing of the points.
    order : int
        The highest order of the differences in the end corrections (see
        :func:`gregory_weights`); 0 is the trapezoidal rule.
    axis : int
        The axis along which to integrate.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(0, np.pi, 21)
    >>> bool(abs(gregory(np.sin(x), h=x[1] - x[0]) - 2) < 1e-6)
    True
    """
    y = np.asarray(y)
    weights = gregory_weights(y.shape[axis], order)
    return h * np.tensordot(np.moveaxis(y, axis, -1), weights, axes=([-1], [0]))


def _sympy_expression(expression, name="expression", symbols=()):
    from sympy import Expr, Symbol, sympify

    if isinstance(expression, str):
        # the symbols of the caller, which may carry assumptions
        known = {}
        for symbol in symbols:
            for atom in getattr(symbol, "free_symbols", ()):
                if isinstance(atom, Symbol):
                    known[atom.name] = atom
        expression = sympify(expression, locals=known)
    if not isinstance(expression, Expr):
        raise TypeError("`%s` must be a SymPy expression or a string." % name)
    return expression


def indefinite_sum(expression: Any, k: Any, start: Any = 0) -> Any:
    r"""The indefinite sum of an expression in `k`: the function
    :math:`F(k) = \sum_{j=\mathrm{start}}^{k-1} f(j)`, whose forward
    difference is :math:`\Delta F(k) = F(k + 1) - F(k) = f(k)`.

    Parameters
    ----------
    expression : SymPy expression or str
        The summand :math:`f(k)`.
    k : SymPy symbol or str
        The summation variable.
    start : int or SymPy expression
        The lower limit; it adds a constant to :math:`F`.

    Examples
    --------
    >>> from sympy import factor, symbols
    >>> k = symbols("k")
    >>> factor(indefinite_sum(k**2, k))
    k*(k - 1)*(2*k - 1)/6
    """
    from sympy import Dummy, Symbol, simplify, summation

    k = Symbol(k) if isinstance(k, str) else k
    expression = _sympy_expression(expression, symbols=(k, start))
    j = Dummy("j", integer=True)
    total = summation(expression.subs(k, j), (j, start, k - 1))
    return simplify(total)


def euler_maclaurin(expression: Any, k: Any, a: Any, b: Any, terms: int = 3) -> Any:
    r"""The Euler-Maclaurin formula for :math:`\sum_{k=a}^{b} f(k)`,

    .. math::

        \int_a^b f(x)\,dx + \frac{f(a) + f(b)}{2}
        + \sum_{j=1}^{\mathrm{terms}} \frac{B_{2j}}{(2j)!}
        \left(f^{(2j-1)}(b) - f^{(2j-1)}(a)\right),

    with the Bernoulli numbers :math:`B_{2j}`. It is exact for polynomials
    of degree up to ``2 * terms + 1``, and an asymptotic expansion otherwise:
    with a symbolic upper limit it gives formulas such as Stirling's.

    Parameters
    ----------
    expression : SymPy expression or str
        The summand :math:`f(k)`.
    k : SymPy symbol or str
        The summation variable.
    a, b : number or SymPy expression
        The limits of the sum, both included.
    terms : int
        The number of correction terms with Bernoulli numbers.

    Examples
    --------
    >>> from sympy import symbols
    >>> k, n = symbols("k n", positive=True)
    >>> euler_maclaurin(1 / k, k, 1, n, terms=1)
    log(n) + 7/12 + 1/(2*n) - 1/(12*n**2)
    """
    from sympy import Symbol, bernoulli, diff, factorial, integrate

    k = Symbol(k) if isinstance(k, str) else k
    expression = _sympy_expression(expression, symbols=(k, a, b))
    terms = int(terms)
    if terms < 0:
        raise ValueError("`terms` must not be negative.")
    result = (
        integrate(expression, (k, a, b))
        + (expression.subs(k, a) + expression.subs(k, b)) / 2
    )
    derivative = expression
    for j in range(1, terms + 1):
        derivative = diff(derivative, k) if j == 1 else diff(derivative, k, 2)
        result += (
            bernoulli(2 * j)
            / factorial(2 * j)
            * (derivative.subs(k, b) - derivative.subs(k, a))
        )
    return result.expand()


def solve_recurrence(
    operator: Any,
    k: Any = "k",
    rhs: Any = 0,
    initial: dict[int, Any] | None = None,
) -> Any:
    r"""Solves the linear difference equation :math:`P y(k) = g(k)` for a
    polynomial :math:`P` in the shift and difference operators.

    Parameters
    ----------
    operator : str or SymPy expression
        A polynomial in ``E``, ``Delta``, ``Nabla``, ``delta`` and ``mu``,
        with integer shifts only, such as ``"Delta**2 + 3*Delta + 2"`` or
        ``"delta**2 + 1/10"``.
    k : SymPy symbol or str
        The integer variable.
    rhs : SymPy expression, number or str
        The right-hand side :math:`g(k)`.
    initial : dict or None
        Initial values ``{k_0: y(k_0), ...}``; without them, the solution
        has the arbitrary constants ``C0, C1, ...``.

    Returns
    -------
    SymPy expression
        :math:`y(k)`.

    Examples
    --------
    The Fibonacci numbers, :math:`(E^2 - E - 1) y = 0`:

    >>> from sympy import simplify
    >>> y = solve_recurrence("E**2 - E - 1", initial={0: 0, 1: 1})
    >>> [simplify(y.subs("k", i)) for i in range(8)]
    [0, 1, 1, 2, 3, 5, 8, 13]
    """
    from sympy import Function, Symbol, rsolve, sympify

    k = Symbol(k) if isinstance(k, str) else k
    weights = stencil(operator)
    if any(not isinstance(offset, int) for offset in weights):
        raise ValueError(
            "The operator reaches half grid steps; use even powers of delta "
            "and mu, or products mu*delta."
        )
    if not weights:
        raise ValueError("The operator is zero.")
    rhs = sympify(rhs, locals={k.name: k})
    # a symbol of the same name, but other assumptions, is meant to be k
    rhs = rhs.subs({s: k for s in rhs.free_symbols if s.name == k.name})
    lowest = min(weights)
    y = Function("y")
    # P y(k) = g(k) for all k, so also at k - lowest, where all shifts are
    # forward.
    equation = sum(w * y(k + offset - lowest) for offset, w in weights.items())
    rhs = rhs.subs(k, k - lowest)
    if initial is not None:
        initial = {y(int(i)): v for i, v in initial.items()}
    try:
        solution = rsolve(equation - rhs, y(k), initial)
    except ValueError as error:
        raise ValueError(
            "SymPy cannot solve this difference equation: %s" % error
        ) from None
    if solution is None or not _solves(solution, weights, rhs, k, lowest):
        raise ValueError("SymPy cannot solve this difference equation.")
    return solution


def _solves(solution, weights, rhs, k, lowest):
    """Whether `solution` satisfies the difference equation at a few points,
    with some values for its arbitrary constants (old versions of SymPy
    return wrong solutions for some right-hand sides)."""
    # the arbitrary constants C0, C1, ... and the parameters get some values
    symbols = sorted((solution.free_symbols | rhs.free_symbols) - {k}, key=str)
    values = {s: 1.1 + 0.37 * i for i, s in enumerate(symbols)}
    for point in (3, 5, 8):
        terms = [
            complex((w * solution.subs(k, point + offset)).subs(values).evalf())
            for offset, w in weights.items()
        ]
        target = complex(rhs.subs(k, point + lowest).subs(values).evalf())
        if abs(sum(terms) - target) > 1e-8 * (1 + max(map(abs, terms + [target]))):
            return False
    return True
