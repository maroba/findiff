import numpy as np
import pytest
import sympy
from sympy import Rational, Symbol, factorial, log, simplify, symbols

from findiff import coefficients
from findiff.calculus import (
    DifferenceInterpolation,
    euler_maclaurin,
    gregory,
    gregory_weights,
    indefinite_sum,
    operator_series,
    solve_recurrence,
    stencil,
)

Delta, Nabla, delta, D = symbols("Delta Nabla delta D")


def same(a, b):
    return simplify(a - b) == 0


# --- operator series ---


@pytest.mark.parametrize(
    "operator, basis, order, expected",
    [
        ("D", "Delta", 4, Delta - Delta**2 / 2 + Delta**3 / 3 - Delta**4 / 4),
        ("D", "Nabla", 3, Nabla + Nabla**2 / 2 + Nabla**3 / 3),
        ("D", "delta", 5, delta - delta**3 / 24 + Rational(3, 640) * delta**5),
        ("D**2", "delta", 6, delta**2 - delta**4 / 12 + delta**6 / 90),
        ("E", "D", 3, 1 + D + D**2 / 2 + D**3 / 6),
        ("E", "Delta", 3, 1 + Delta),
        ("mu*delta", "D", 3, D + D**3 / 6),
        ("mu**2", "delta", 4, 1 + delta**2 / 4),
        (
            "1/D",
            "Delta",
            3,
            1 / Delta
            + Rational(1, 2)
            - Delta / 12
            + Delta**2 / 24
            - Rational(19, 720) * Delta**3,
        ),
    ],
)
def test_operator_series(operator, basis, order, expected):
    assert same(operator_series(operator, basis, order), expected)


def test_operator_series_takes_sympy_expressions():
    assert same(operator_series(D**2, "Delta", 2), Delta**2)


@pytest.mark.parametrize("deriv", [1, 2, 3])
@pytest.mark.parametrize("order", [3, 4, 5, 6])
def test_forward_and_backward_series_give_the_stencils_of_findiff(deriv, order):
    for basis, offsets in (
        ("Delta", list(range(order + 1))),
        ("Nabla", list(range(-order, 1))),
    ):
        weights = stencil(operator_series("D**%d" % deriv, basis, order))
        expected = coefficients(deriv=deriv, offsets=offsets)["coefficients"]
        assert list(weights) == offsets
        np.testing.assert_allclose(
            [float(w) for w in weights.values()], expected, atol=1e-10
        )


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_central_series_give_the_central_stencils_of_findiff(acc):
    second = stencil(operator_series("D**2", "delta", acc))
    expected = coefficients(deriv=2, acc=acc)["center"]
    assert list(second) == list(expected["offsets"])
    np.testing.assert_allclose(
        [float(w) for w in second.values()], expected["coefficients"]
    )
    # the first derivative is mu times an odd series in delta
    series = operator_series("D/mu", "delta", acc - 1)
    first = stencil(sympy.expand(Symbol("mu") * series))
    expected = coefficients(deriv=1, acc=acc)["center"]
    np.testing.assert_allclose(
        [float(first.get(k, 0)) for k in expected["offsets"]],
        expected["coefficients"],
        atol=1e-14,
    )


def test_stencil_with_half_steps():
    assert stencil("delta") == {Rational(-1, 2): -1, Rational(1, 2): 1}
    assert stencil("delta**3") == {
        Rational(-3, 2): -1,
        Rational(-1, 2): 3,
        Rational(1, 2): -3,
        Rational(3, 2): 1,
    }
    assert stencil("mu") == {
        Rational(-1, 2): Rational(1, 2),
        Rational(1, 2): Rational(1, 2),
    }
    assert stencil("E**2 - 2*E + 1") == stencil("Delta**2") == {0: 1, 1: -2, 2: 1}
    assert stencil("Delta - Delta") == {}


@pytest.mark.parametrize(
    "call, error, message",
    [
        (lambda: operator_series("D", "E"), ValueError, "Unknown basis"),
        (lambda: operator_series("D", "Delta", -1), ValueError, "not be negative"),
        (lambda: operator_series("D +* 2", "Delta"), ValueError, "Cannot read"),
        (
            lambda: operator_series("x*D", "Delta"),
            ValueError,
            r"Unknown symbols \['x'\]",
        ),
        (lambda: operator_series(3, "Delta"), TypeError, "must be a string"),
        (lambda: stencil("D**2"), ValueError, "contains D"),
        (lambda: stencil("Delta*x"), ValueError, "Unknown symbols"),
        (lambda: stencil(2), TypeError, "must be a string"),
        (lambda: stencil("1/Delta"), ValueError, "not a polynomial"),
    ],
)
def test_operator_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


# --- interpolation ---

FORMULAS = ["newton-forward", "newton-backward", "stirling", "bessel"]


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_interpolation_is_exact_for_polynomials(formula, degree):
    if (formula == "stirling" and degree % 2) or (
        formula == "bessel" and not degree % 2
    ):
        pytest.skip("the formula has no such degree")
    polynomial = np.polynomial.Polynomial(
        np.random.default_rng(degree).normal(size=degree + 1)
    )
    x = np.linspace(-1, 2, 13)
    f = DifferenceInterpolation(
        polynomial(x), x0=-1, h=0.25, formula=formula, degree=degree
    )
    xq = np.linspace(-1.2, 2.2, 97)  # also a bit beyond the ends
    np.testing.assert_allclose(f(xq), polynomial(xq), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("formula", FORMULAS)
def test_interpolation_converges_with_the_degree_plus_one(formula):
    errors = []
    for n in (21, 41, 81):
        x = np.linspace(0, 2, n)
        f = DifferenceInterpolation(np.exp(x), x0=0, h=x[1] - x[0], formula=formula)
        xq = np.linspace(0, 2, 333)
        errors.append(np.max(np.abs(f(xq) - np.exp(xq))))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    expected = f.degree + 1
    assert np.all(np.abs(orders - expected) < 0.3)


def test_interpolation_formulas_choose_their_points():
    # On the degree-3 polynomial through different points, the formulas
    # differ for a function that is not a cubic.
    x = np.arange(10.0)
    y = np.sin(x)
    at = 4.3
    values = {
        formula: DifferenceInterpolation(
            y, formula=formula, degree=3 if formula != "stirling" else 2
        )(at)
        for formula in FORMULAS
    }

    def lagrange(points):
        return np.polyval(np.polyfit(x[points], y[points], len(points) - 1), at)

    assert values["newton-forward"] == pytest.approx(lagrange([4, 5, 6, 7]))
    assert values["newton-backward"] == pytest.approx(lagrange([2, 3, 4, 5]))
    assert values["stirling"] == pytest.approx(lagrange([3, 4, 5]))
    assert values["bessel"] == pytest.approx(lagrange([3, 4, 5, 6]))


def test_interpolation_of_several_columns_and_scalars():
    x = np.linspace(0, 1, 11)
    y = np.stack([np.sin(x), np.cos(x)], axis=1)
    f = DifferenceInterpolation(y, x0=0, h=0.1, formula="bessel", degree=5)
    xq = np.array([0.05, 0.53, 0.97])
    np.testing.assert_allclose(f(xq), np.stack([np.sin(xq), np.cos(xq)], 1), atol=1e-9)
    assert f(0.5).shape == (2,)
    assert np.ndim(DifferenceInterpolation(np.sin(x), 0, 0.1)(0.5)) == 0


def test_difference_table_and_repr():
    f = DifferenceInterpolation([1.0, 4.0, 9.0, 16.0, 25.0], degree=3)
    np.testing.assert_allclose(f.table[1], [3, 5, 7, 9])
    np.testing.assert_allclose(f.table[2], [2, 2, 2])
    np.testing.assert_allclose(f.table[3], [0, 0])
    assert repr(f) == "DifferenceInterpolation(5 values, newton-forward, degree 3)"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"formula": "lagrange"}, "Unknown formula"),
        ({"degree": -1}, "not be negative"),
        ({"formula": "stirling", "degree": 3}, "even degree"),
        ({"formula": "bessel", "degree": 2}, "odd degree"),
        ({"degree": 5}, "needs 6 values"),
        ({"h": 0}, "not zero"),
        ({"h": np.nan}, "finite"),
    ],
)
def test_interpolation_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DifferenceInterpolation(np.arange(5.0), **kwargs)


def test_interpolation_needs_an_axis():
    with pytest.raises(ValueError, match="at least one axis"):
        DifferenceInterpolation(1.0)


# --- Gregory's formula ---


def test_gregory_weights():
    np.testing.assert_allclose(gregory_weights(10, 0), [0.5] + [1] * 8 + [0.5])
    np.testing.assert_allclose(
        12 * gregory_weights(10, 2), [4.5, 14, 11.5, 12, 12, 12, 12, 11.5, 14, 4.5]
    )
    for order in range(8):
        assert gregory_weights(20, order).sum() == pytest.approx(19)


@pytest.mark.parametrize("order", range(7))
def test_gregory_is_exact_for_polynomials(order):
    # up to the degree `order`, for even orders one more by symmetry
    x = np.linspace(0, 1, 15)
    h = x[1] - x[0]
    for degree in range(order + 1 + (order % 2 == 0)):
        assert gregory(x**degree, h, order) == pytest.approx(
            1 / (degree + 1), abs=1e-12
        )


@pytest.mark.parametrize("order", range(7))
def test_gregory_has_the_accuracy_order_plus_two(order):
    errors = []
    for n in (11, 21, 41):
        x = np.linspace(0, 1, n)
        errors.append(abs(gregory(np.exp(x), x[1] - x[0], order) - (np.e - 1)))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    assert rates[-1] > order + 2 - 0.6


def test_gregory_along_an_axis():
    x = np.linspace(0, np.pi, 41)
    y = np.stack([np.sin(x), 2 * np.sin(x)])
    np.testing.assert_allclose(gregory(y, x[1] - x[0], order=6), [2, 4], rtol=1e-9)
    np.testing.assert_allclose(
        gregory(y.T, x[1] - x[0], order=6, axis=0), [2, 4], rtol=1e-9
    )


def test_gregory_errors():
    with pytest.raises(ValueError, match="needs at least 5 points"):
        gregory_weights(4, order=4)
    with pytest.raises(ValueError, match="at least 2 points"):
        gregory_weights(1, order=0)
    with pytest.raises(ValueError, match="not be negative"):
        gregory_weights(10, order=-1)


# --- sums ---


@pytest.mark.parametrize(
    "summand", ["k**3", "2**k", "k*2**k", "1/((k+1)*(k+2))", "binomial(k, 3)"]
)
def test_indefinite_sum_is_the_inverse_of_the_forward_difference(summand):
    k = Symbol("k")
    f = sympy.sympify(summand, locals={"k": k})
    F = indefinite_sum(f, k)
    assert same(F.subs(k, k + 1) - F, f)
    assert F.subs(k, 0) == 0


def test_indefinite_sum_with_start_and_string():
    k = Symbol("k")
    F = indefinite_sum("1/(k*(k+1))", "k", start=1)
    assert same(F, 1 - 1 / k)


def test_euler_maclaurin_is_exact_for_polynomials():
    k, n = symbols("k n", positive=True)
    assert same(euler_maclaurin(k**3, k, 1, n, terms=2), (n * (n + 1) / 2) ** 2)
    assert same(
        euler_maclaurin(k**5, k, 0, n, terms=3), sympy.summation(k**5, (k, 0, n))
    )
    assert euler_maclaurin("k**2", "k", 1, 10, terms=1) == 385


def test_euler_maclaurin_asymptotics():
    k, n = symbols("k n", positive=True)
    # the harmonic numbers: the constant is 7/12 instead of Euler's gamma
    # with one term, as the formula starts at k = 1
    harmonic = euler_maclaurin(1 / k, k, 10, n, terms=3)
    exact = float(sum(1 / j for j in range(10, 1001)))
    assert float(harmonic.subs(n, 1000)) == pytest.approx(exact, rel=1e-10)
    # Stirling's formula for log n!
    stirling = euler_maclaurin(log(k), k, 1, n, terms=2)
    assert same(stirling.coeff(n * log(n)), 1)
    assert float(stirling.subs(n, 50)) == pytest.approx(
        float(log(factorial(50))), rel=1e-3
    )
    with pytest.raises(ValueError, match="not be negative"):
        euler_maclaurin(k, k, 0, 1, terms=-1)
    with pytest.raises(TypeError, match="SymPy expression"):
        euler_maclaurin(lambda x: x, k, 0, 1)


# --- difference equations ---


def test_fibonacci():
    y = solve_recurrence("E**2 - E - 1", initial={0: 0, 1: 1})
    assert [simplify(y.subs("k", i)) for i in range(10)] == [
        0,
        1,
        1,
        2,
        3,
        5,
        8,
        13,
        21,
        34,
    ]


def test_backward_differences_and_right_hand_sides():
    k = Symbol("k")
    y = solve_recurrence("Nabla", k, rhs=k, initial={0: 0})
    assert same(y, k * (k + 1) / 2)
    y = solve_recurrence("Delta**2 + 3*Delta + 2", k, rhs=2**k)
    assert same(y.subs("C0", 0), 2**k / 6)


def test_recurrence_with_parameters():
    k, C, a = symbols("k C a")
    y = solve_recurrence("Delta", k, rhs=C * a**k, initial={0: 0})
    assert same(y.subs(k, 3), C * (1 + a + a**2))


def test_recurrence_variable_with_other_assumptions():
    k = Symbol("k", positive=True)
    y = solve_recurrence("Nabla", rhs=k, initial={0: 0})
    assert same(y, Symbol("k") * (Symbol("k") + 1) / 2)


def test_discrete_oscillator_has_the_frequency_of_the_scheme():
    # u'' + u = 0 with central differences: (delta**2 + h**2) u = 0. The
    # solution oscillates with cos(theta) = 1 - h**2/2, not with h.
    h = Rational(1, 10)
    y = solve_recurrence(Symbol("delta") ** 2 + h**2, initial={0: 1, 1: 1 - h**2 / 2})
    theta = np.arccos(1 - 0.005)
    values = [complex(y.subs("k", i).evalf()) for i in range(0, 60, 7)]
    np.testing.assert_allclose(values, np.cos(theta * np.arange(0, 60, 7)), atol=1e-12)


def test_recurrence_errors():
    with pytest.raises(ValueError, match="half grid steps"):
        solve_recurrence("delta")
    with pytest.raises(ValueError, match="is zero"):
        solve_recurrence("Delta - Delta")
    with pytest.raises(ValueError, match="cannot solve"):
        solve_recurrence("Delta", rhs="sin(k)")
    with pytest.raises(ValueError, match="cannot solve"):
        solve_recurrence("Delta", rhs="1/k")


def test_recurrence_wrong_solution_is_refused(monkeypatch):
    # old versions of SymPy return wrong solutions for some right-hand sides
    monkeypatch.setattr(sympy, "rsolve", lambda *args: Symbol("k") ** 2)
    with pytest.raises(ValueError, match="cannot solve"):
        solve_recurrence("Delta", rhs=1)
