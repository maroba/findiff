import math

import numpy as np
import pytest

from findiff import BoundaryConditions, CompactScheme, Diff, Filter, Identity
from findiff.analysis import (
    ErrorTerm,
    courant_number,
    leading_error_term,
    modified_equation,
    modified_wavenumber,
    stability_function,
    stable_time_step,
    symbol,
)

H = 0.1
THETA = np.linspace(0.05, np.pi, 30)


def _close(actual, desired):
    desired = np.asarray(desired)
    np.testing.assert_allclose(
        actual, desired, rtol=1e-9, atol=1e-12 * np.abs(desired).max()
    )


# symbol


def test_symbol_of_classical_stencils():
    _close(symbol(Diff(0, H), THETA), 1j * np.sin(THETA) / H)
    _close(symbol(Diff(0, H) ** 2, THETA), -4 * np.sin(THETA / 2) ** 2 / H**2)
    _close(
        symbol(Diff(0, H, acc=4), THETA),
        1j * (8 * np.sin(THETA) - np.sin(2 * THETA)) / (6 * H),
    )
    # backward difference
    _close(symbol(Diff(0, H, upwind=1.0, acc=1), THETA), (1 - np.exp(-1j * THETA)) / H)
    # at the midpoints
    _close(symbol(Diff(0, H, to="midpoints"), THETA), 2j * np.sin(THETA / 2) / H)
    _close(symbol(Diff(0, H, to="midpoints") ** 0, THETA), np.cos(THETA / 2))


@pytest.mark.parametrize(
    "make",
    [
        lambda h: Diff(0, h, periodic=True, acc=6),
        lambda h: Diff(0, h, periodic=True, acc=4) ** 3,
        lambda h: Diff(0, h, periodic=True, upwind=-1.0, acc=3),
        lambda h: Diff(0, h, periodic=True, compact=3, acc=6),
        lambda h: Diff(0, h, periodic=True, compact=5, acc=4, spectral=True) ** 2,
        lambda h: 3 * Diff(0, h, periodic=True, compact=3) - Identity(),
        lambda h: (
            Diff(0, h, periodic=True, to="nodes")
            * Diff(0, h, periodic=True, to="midpoints")
        ),
        lambda h: Filter(0, periodic=True),
    ],
)
def test_symbol_gives_eigenvalues_of_periodic_operator(make):
    n = 16
    op = make(H)
    theta = 2 * np.pi * np.arange(n) / n
    sigma = symbol(op, theta)
    eigenvalues = np.linalg.eigvals(op.matrix((n,)).toarray())
    scale = np.abs(eigenvalues).max()
    for value in sigma:
        assert np.abs(eigenvalues - value).min() < 1e-10 * scale


def test_symbol_of_operators_along_several_axes():
    lap = Diff(0, H) ** 2 + Diff(1, 2 * H) ** 2
    tx, ty = np.meshgrid(THETA, THETA[:5], indexing="ij")
    _close(
        symbol(lap, (tx, ty)),
        -4 * np.sin(tx / 2) ** 2 / H**2 - np.sin(ty / 2) ** 2 / H**2,
    )
    mixed = Diff(0, H) * Diff(1, H)
    _close(symbol(mixed, (tx, ty)), -np.sin(tx) * np.sin(ty) / H**2)
    # a single axis other than 0
    _close(symbol(Diff(2, H), THETA), 1j * np.sin(THETA) / H)
    _close(symbol(Diff(-1, H), THETA), 1j * np.sin(THETA) / H)
    assert symbol(Diff(0, H), 0.3).shape == ()


def test_symbol_errors():
    with pytest.raises(ValueError, match="tuple"):
        symbol(Diff(0, H) + Diff(1, H), THETA)
    with pytest.raises(TypeError, match="coefficient array"):
        symbol(np.ones(5) * Diff(0, H), THETA)
    with pytest.raises(TypeError, match="velocity array"):
        symbol(Diff(0, H, upwind=np.ones(5)), THETA)
    with pytest.raises(ValueError, match="uniform"):
        symbol(Diff(0, np.array([0, 0.1, 0.3, 0.4])), THETA)
    with pytest.raises(TypeError, match="grid"):
        symbol(Diff(0), THETA)
    with pytest.raises(ValueError, match="axis 2"):
        symbol(Diff(2, H), (THETA, THETA))


# modified wavenumber


def test_modified_wavenumber_matches_compact_scheme():
    for d in [
        Diff(0, H, compact=3, acc=6),
        Diff(0, H, compact=5, acc=4, spectral=True),
        Diff(0, H, compact=3, acc=4) ** 2,
    ]:
        scheme = d.scheme
        np.testing.assert_allclose(
            modified_wavenumber(d, THETA), scheme.modified_wavenumber(THETA), atol=1e-12
        )


def test_modified_wavenumber_of_explicit_schemes():
    _close(modified_wavenumber(Diff(0, H), THETA), np.sin(THETA))
    _close(
        modified_wavenumber(Diff(0, H) ** 2, THETA),
        4 * np.sin(THETA / 2) ** 2,
    )
    upwind = modified_wavenumber(Diff(0, H, upwind=1.0, acc=1), THETA)
    _close(upwind, np.sin(THETA) - 1j * (1 - np.cos(THETA)))
    # long waves are exact
    k = modified_wavenumber(Diff(0, H, acc=8), 1e-3)
    assert k == pytest.approx(1e-3, rel=1e-12)


def test_modified_wavenumber_needs_a_derivative():
    with pytest.raises(TypeError, match="single derivative"):
        modified_wavenumber(Diff(0, H) + Diff(0, H) ** 2, THETA)
    with pytest.raises(TypeError, match="single derivative"):
        modified_wavenumber(Diff(0, H) ** 0, THETA)  # the identity
    with pytest.raises(ValueError, match="not the identity"):
        modified_wavenumber(Diff(0, H)._with_order(0), THETA)


# stability


def test_stability_functions():
    assert stability_function("forward-euler")(-2.0) == -1.0
    assert stability_function("backward-euler")(-1.0) == 0.5
    assert stability_function("crank-nicolson")(-2.0) == 0.0
    z = 0.3 - 0.2j
    assert abs(stability_function("rk4")(z) - np.exp(z)) < abs(z) ** 5 / 100
    assert abs(stability_function("ssprk3")(z) - np.exp(z)) < abs(z) ** 4 / 20
    with pytest.raises(ValueError, match="Unknown method"):
        stability_function("leapfrog")


@pytest.fixture
def periodic_grid():
    x = np.linspace(0, 1, 60, endpoint=False)
    return x, x[1] - x[0]


def test_heat_equation_with_forward_euler(periodic_grid):
    x, h = periodic_grid
    D = 0.3
    dt = stable_time_step(D * Diff(0, h, periodic=True) ** 2, x.shape, "forward-euler")
    assert dt == pytest.approx(h**2 / (2 * D), rel=1e-9)


def test_heat_equation_with_dirichlet_conditions():
    x = np.linspace(0, 1, 31)
    h = x[1] - x[0]
    bcs = BoundaryConditions(x.shape)
    bcs[0] = bcs[-1] = 0
    dt = stable_time_step(Diff(0, h) ** 2, x.shape, "forward-euler", bcs)
    # the largest eigenvalue is -4 cos^2(pi / (2 (n - 1))) / h^2
    expected = h**2 / 2 / np.cos(np.pi / (2 * (len(x) - 1))) ** 2
    assert dt == pytest.approx(expected, rel=1e-8)


def test_upwind_with_forward_euler(periodic_grid):
    x, h = periodic_grid
    a = 2.5
    op = -a * Diff(0, h, periodic=True, upwind=a, acc=1)
    dt = stable_time_step(op, x.shape, "forward-euler")
    assert courant_number(a, dt, h) == pytest.approx(1, rel=1e-9)


def test_centered_advection_with_rk4():
    # an even number of points per quarter period reaches sin(theta) = 1
    x = np.linspace(0, 1, 64, endpoint=False)
    h = x[1] - x[0]
    op = -Diff(0, h, periodic=True)
    dt = stable_time_step(op, x.shape, "rk4")
    assert dt / h == pytest.approx(2 * math.sqrt(2), rel=1e-9)
    assert stable_time_step(op, x.shape, "forward-euler") == 0
    assert stable_time_step(op, x.shape, "crank-nicolson") == math.inf
    assert stable_time_step(op, x.shape, "backward-euler") == math.inf


def test_large_grid_uses_eigenvalue_estimates():
    x = np.linspace(0, 1, 1000, endpoint=False)
    h = x[1] - x[0]
    dt = stable_time_step(Diff(0, h, periodic=True) ** 2, x.shape, "forward-euler")
    assert dt == pytest.approx(h**2 / 2, rel=1e-4)


def test_2d_diffusion_with_rk4():
    x = np.linspace(0, 1, 16, endpoint=False)
    h = x[1] - x[0]
    lap = Diff(0, h, periodic=True) ** 2 + Diff(1, h, periodic=True) ** 2
    dt = stable_time_step(lap, (16, 16), "rk4")
    # RK4 reaches about -2.785 on the real axis; the eigenvalue is -8 / h^2
    assert dt * 8 / h**2 == pytest.approx(2.7853, abs=1e-4)


def test_stable_time_step_of_zero_operator():
    assert stable_time_step(0 * Diff(0, 0.1), 10, "rk4") == math.inf


def test_courant_number():
    assert courant_number(-2.0, 0.01, 0.05) == pytest.approx(0.4)
    assert courant_number(np.array([1.0, -3.0]), 0.01, 0.1) == pytest.approx(0.3)
    u = np.array([1.0, 0.0])
    v = np.array([1.0, 2.0])
    assert courant_number((u, v), 0.1, (0.5, 1.0)) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="components"):
        courant_number((u, v), 0.1, (0.5, 1.0, 1.0))


# truncation error


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: Diff(0, H), (1 / 6, 2, 3)),
        (lambda: Diff(0, H) ** 2, (1 / 12, 2, 4)),
        (lambda: Diff(0, H, acc=4), (-1 / 30, 4, 5)),
        (lambda: Diff(0, H, upwind=1.0, acc=1), (-1 / 2, 1, 2)),
        (lambda: Diff(0, H, upwind=-1.0, acc=1), (1 / 2, 1, 2)),
        (lambda: Diff(0, H, to="midpoints"), (1 / 24, 2, 3)),
        (lambda: Diff(0, H, to="midpoints") ** 0, (1 / 8, 2, 2)),
        (lambda: Diff(0, H, compact=3, acc=4), (-1 / 180, 4, 5)),
    ],
)
def test_leading_error_term(make, expected):
    term = leading_error_term(make())
    assert isinstance(term, ErrorTerm)
    assert term.coefficient == pytest.approx(expected[0], rel=1e-9)
    assert (term.power, term.deriv) == expected[1:]


def test_leading_error_term_matches_measured_error():
    # the error of the centered difference for sin at x = 1
    for h in (0.1, 0.05):
        d = Diff(0, h, acc=4)
        term = leading_error_term(d)
        x = 1 + h * np.arange(-3, 4)
        error = d(np.sin(x))[3] - np.cos(1)
        predicted = term.coefficient * h**term.power * np.cos(1)  # f^(5) = cos
        assert error == pytest.approx(predicted, rel=0.02)


def test_error_term_text():
    assert str(leading_error_term(Diff(0, H))) == "1/6 h^2 f^(3)"
    assert str(ErrorTerm(math.pi, 4, 5)) == "3.14159 h^4 f^(5)"


def test_leading_error_term_errors():
    with pytest.raises(TypeError):
        leading_error_term(Diff(0, H) + Diff(0, H) ** 2)
    scheme = CompactScheme(1, {-1: 0.25, 0: 1, 1: 0.25}, [-1, 0, 1], [-0.5, 0, 0.6])
    with pytest.raises(ValueError, match="does not approximate"):
        leading_error_term(Diff(0, H, scheme=scheme))


# modified equation


def test_modified_equation_of_upwind_with_forward_euler():
    a, h = 1.5, 0.02
    for nu in (0.3, 0.8, 1.0):
        dt = nu * h / a
        terms = modified_equation(
            -a * Diff(0, h, upwind=a, acc=1), "forward-euler", dt, max_deriv=2
        )
        assert terms[1] == pytest.approx(-a)
        if nu < 1:
            assert terms[2] == pytest.approx(a * h / 2 * (1 - nu), rel=1e-9)
        else:
            assert 2 not in terms  # exact shift by one cell


def test_modified_equation_without_time_discretization():
    a, h = 2.0, 0.01
    terms = modified_equation(-a * Diff(0, h), max_deriv=5)
    assert terms[1] == pytest.approx(-a)
    assert terms[3] == pytest.approx(-a * h**2 / 6)
    assert terms[5] == pytest.approx(-a * h**4 / 120)
    assert 2 not in terms and 4 not in terms


def test_modified_equation_of_heat_equation():
    # FTCS: u_t = D u_xx + (D h^2 / 12 - D^2 dt / 2) u_xxxx
    D, h, dt = 0.5, 0.1, 0.004
    for method in ("forward-euler", "backward-euler"):
        terms = modified_equation(D * Diff(0, h) ** 2, method, dt)
        sign = 1 if method == "backward-euler" else -1
        assert terms[2] == pytest.approx(D)
        assert terms[4] == pytest.approx(D * h**2 / 12 + sign * D**2 * dt / 2)
    terms = modified_equation(D * Diff(0, h) ** 2, "crank-nicolson", dt)
    assert terms[4] == pytest.approx(D * h**2 / 12)
    # RK4 is accurate to dt^4 in time: only the spatial error is left
    terms = modified_equation(D * Diff(0, h) ** 2, "rk4", dt)
    assert terms[4] == pytest.approx(D * h**2 / 12, rel=1e-6)


def test_modified_equation_of_compact_scheme():
    a, h = 1.0, 0.1
    terms = modified_equation(-a * Diff(0, h, compact=3, acc=4), max_deriv=5)
    assert terms[1] == pytest.approx(-a)
    assert terms[5] == pytest.approx(a * h**4 / 180)


def test_modified_equation_errors():
    with pytest.raises(ValueError, match="time step"):
        modified_equation(Diff(0, H), "rk4")
    with pytest.raises(ValueError, match="max_deriv"):
        modified_equation(Diff(0, H), max_deriv=0)
    with pytest.raises(ValueError, match="one axis"):
        modified_equation(Diff(0, H) + Diff(1, H))
    with pytest.raises(ValueError, match="different grids"):
        modified_equation(Diff(0, H) + Diff(0, 2 * H) ** 2)
    with pytest.raises(ValueError, match="not positive"):
        # forward Euler with dt * sigma(0) = -1 kills the constant mode
        modified_equation(-1 * Identity() + 0 * Diff(0, H), "forward-euler", 2.0)
    with pytest.raises(ValueError, match="vanishes"):
        modified_equation(-1 * Identity() + 0 * Diff(0, H), "forward-euler", 1.0)


def test_docstring_examples():
    import doctest

    import findiff.analysis

    result = doctest.testmod(findiff.analysis)
    assert result.attempted > 5
    assert result.failed == 0


# remaining paths


def test_symbol_of_other_operators_from_their_stencils():
    from findiff import MehrstellenLaplacian

    lap = MehrstellenLaplacian(h=[H, H])
    tx, ty = np.meshgrid(THETA, THETA[:4], indexing="ij")
    sigma = symbol(lap, (tx, ty))
    # the stencil of the Mehrstellen operator applied to the Fourier mode
    expected = (
        -20 + 4 * (np.cos(tx) + np.cos(ty)) * 2 + 4 * np.cos(tx) * np.cos(ty)
    ) / (6 * H**2)
    _close(sigma, expected)


def test_symbol_of_operator_without_stencils():
    from findiff.operators import Expression

    class NoStencils(Expression):
        def __call__(self, f, *args, **kwargs):  # pragma: no cover
            return f

        def matrix(self, shape):  # pragma: no cover
            raise NotImplementedError

        def stencil(self, shape):
            raise NotImplementedError("no stencils here")

    with pytest.raises(TypeError, match="no stencils here"):
        symbol(NoStencils(), (THETA,))


def test_symbol_with_zero_dimensional_coefficient():
    _close(symbol(np.array(2.0) * Diff(0, H), THETA), 2j * np.sin(THETA) / H)


def test_stable_time_step_needs_free_points():
    bcs = BoundaryConditions((5,))
    for i in range(5):
        bcs[i] = 0
    with pytest.raises(ValueError, match="could not be estimated"):
        stable_time_step(Diff(0, H) ** 2, 5, "rk4", bcs)


def test_series_arithmetic():
    from findiff.analysis import _series_inv, _SeriesValue

    a = _SeriesValue([1.0, 2.0, 3.0])
    b = _SeriesValue([2.0, -1.0, 0.5])
    np.testing.assert_allclose((a * b).coefs, [2, 3, 4.5])
    np.testing.assert_allclose((2 * a).coefs, [2, 4, 6])
    np.testing.assert_allclose((a - b).coefs, [-1, 3, 2.5])
    np.testing.assert_allclose((a - 1).coefs, [0, 2, 3])
    np.testing.assert_allclose((-a).coefs, [-1, -2, -3])
    np.testing.assert_allclose((a / b * b).coefs, a.coefs)
    np.testing.assert_allclose((1 / a * a).coefs, [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose((a**2).coefs, [1, 4, 10])
    with pytest.raises(ZeroDivisionError, match="pole"):
        _series_inv(np.array([0.0, 1.0]))


def test_leading_error_term_of_exact_operator(monkeypatch):
    import findiff.analysis as analysis

    def exact_series(operator, num_terms):
        series = np.zeros(num_terms, dtype=complex)
        series[1] = 1j
        return series, H

    monkeypatch.setattr(analysis, "_symbol_series", exact_series)
    with pytest.raises(ValueError, match="exact for polynomials"):
        leading_error_term(Diff(0, H))
