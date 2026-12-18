"""Explicit filters (Shapiro, Bogey and Bailly) and artificial dissipation."""

import math

import numpy as np
import pytest

from findiff import Diff, Dissipation, Filter, TimeDependentPDE
from findiff.analysis import symbol

OMEGA = np.linspace(0, np.pi, 33)


# Shapiro filters


@pytest.mark.parametrize("acc", [2, 4, 6, 8, 10])
def test_shapiro_transfer_function(acc):
    filt = Filter(0, acc=acc, kind="shapiro")
    np.testing.assert_allclose(
        filt.transfer_function(OMEGA), 1 - np.sin(OMEGA / 2) ** acc, atol=1e-14
    )


@pytest.mark.parametrize("acc", [2, 4, 6])
def test_shapiro_is_the_compact_filter_without_alpha(acc):
    shapiro = Filter(0, acc=acc, kind="shapiro")
    compact = Filter(0, acc=acc, alpha=0.0)
    np.testing.assert_allclose(shapiro.coefficients, compact.coefficients, atol=1e-15)
    f = np.random.default_rng(1).standard_normal(30)
    np.testing.assert_allclose(shapiro(f), compact(f), atol=1e-14)


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_shapiro_acts_on_periodic_waves_by_transfer_function(acc):
    n = 32
    j = np.arange(n)
    for k in (1, 5, 11, 16):
        omega = 2 * np.pi * k / n
        wave = np.exp(1j * omega * j)
        filt = Filter(0, acc=acc, kind="shapiro", periodic=True, strength=0.7)
        expected = 1 - 0.7 * np.sin(omega / 2) ** acc
        np.testing.assert_allclose(filt(wave), expected * wave, atol=1e-13)


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_shapiro_keeps_polynomials(acc):
    x = np.linspace(-1, 1, 41)
    num = acc // 2
    for degree in range(acc):
        f = x**degree
        g = Filter(0, acc=acc, kind="shapiro")(f)
        np.testing.assert_allclose(g[num:-num], f[num:-num], atol=1e-12)
        # near the boundary a lower order: the boundary points stay
        assert g[0] == f[0] and g[-1] == f[-1]


def test_shapiro_removes_the_zigzag():
    zigzag = (-1.0) ** np.arange(40)
    np.testing.assert_allclose(
        Filter(0, acc=6, kind="shapiro", periodic=True)(zigzag), 0, atol=1e-14
    )
    half = Filter(0, acc=6, kind="shapiro", periodic=True, strength=0.5)(zigzag)
    np.testing.assert_allclose(half, zigzag / 2, atol=1e-14)


def test_order_of_shapiro_filter():
    errors = []
    for n in (32, 64, 128):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        f = np.sin(x)
        errors.append(
            np.abs(Filter(0, acc=4, kind="shapiro", periodic=True)(f) - f).max()
        )
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(orders, 4, atol=0.05)


def test_explicit_filter_matrix_is_banded_and_matches():
    filt = Filter(0, acc=4, kind="shapiro", strength=0.8)
    mat = filt.matrix(20)
    assert mat.nnz <= 20 * 5
    f = np.cos(np.linspace(0, 3, 20))
    np.testing.assert_allclose(mat @ f, filt(f), atol=1e-15)
    filt = Filter(1, kind="bogey-bailly", periodic=True)
    g = np.random.default_rng(2).standard_normal((4, 16))
    np.testing.assert_allclose(
        (filt.matrix(g.shape) @ g.ravel()).reshape(g.shape), filt(g), atol=1e-14
    )


# Bogey and Bailly


def test_bogey_bailly_transfer_function():
    filt = Filter(0, kind="bogey-bailly")
    t = filt.transfer_function(OMEGA)
    assert t[0] == pytest.approx(1, abs=1e-14)
    assert t[-1] == pytest.approx(0, abs=1e-14)
    # between 0 and 1 (with a ripple of 5e-5 from the optimization)
    assert np.all(np.diff(t) <= 1e-4)
    assert np.all((t >= -1e-14) & (t <= 1 + 1e-14))
    # waves with eight points per wavelength and more are kept to 1e-4, the
    # damping starts at about four points per wavelength
    assert 1 - filt.transfer_function(np.pi / 4) < 1e-4
    assert 1 - filt.transfer_function(np.pi / 2) < 0.006
    # sharper than the Shapiro filter on the same 11 points
    shapiro = Filter(0, acc=10, kind="shapiro")
    assert 1 - filt.transfer_function(np.pi / 2) < 1 - shapiro.transfer_function(
        np.pi / 2
    )


def test_bogey_bailly_on_periodic_waves():
    n = 40
    j = np.arange(n)
    filt = Filter(0, kind="bogey-bailly", periodic=True, strength=0.2)
    for k in (2, 9, 17, 20):
        omega = 2 * np.pi * k / n
        wave = np.cos(omega * j)
        expected = 1 - 0.2 * (
            1 - Filter(0, kind="bogey-bailly").transfer_function(omega)
        )
        np.testing.assert_allclose(filt(wave), expected * wave, atol=1e-13)


def test_bogey_bailly_keeps_linear_functions():
    x = np.linspace(0, 1, 30)
    np.testing.assert_allclose(Filter(0, kind="bogey-bailly")(3 * x + 1), 3 * x + 1)
    assert Filter(0, kind="bogey-bailly").acc == 2


def test_symbol_of_explicit_filters():
    for filt in (Filter(0, acc=6, kind="shapiro"), Filter(0, kind="bogey-bailly")):
        np.testing.assert_allclose(
            symbol(filt, OMEGA), filt.transfer_function(OMEGA), atol=1e-14
        )


def test_filter_input_validation():
    with pytest.raises(ValueError, match="kind"):
        Filter(0, kind="gaussian")
    with pytest.raises(ValueError, match="leave out `acc`"):
        Filter(0, acc=4, kind="bogey-bailly")
    with pytest.raises(ValueError, match="explicit"):
        Filter(0, kind="shapiro", alpha=0.3)
    with pytest.raises(ValueError, match="strength"):
        Filter(0, strength=0.5)
    with pytest.raises(ValueError, match="between 0"):
        Filter(0, kind="shapiro", strength=1.5)
    with pytest.raises(ValueError, match="between 0"):
        Filter(0, kind="shapiro", strength=0)
    with pytest.raises(TypeError, match="number"):
        Filter(0, kind="shapiro", strength="weak")
    with pytest.raises(ValueError, match="at least 11 points"):
        Filter(0, kind="bogey-bailly", periodic=True)(np.ones(8))
    assert str(Filter(0, acc=4, kind="shapiro", strength=0.5)) == (
        "Filter(axis=0, kind='shapiro', acc=4, strength=0.5)"
    )
    assert str(Filter(0)) == "Filter(axis=0, acc=8, alpha=0.45)"


# Dissipation


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_symbol_of_dissipation(order):
    h = 0.05
    q = Dissipation(0, h=h, order=order, strength=0.3)
    expected = -0.3 * np.sin(OMEGA / 2) ** order / h
    np.testing.assert_allclose(symbol(q, OMEGA), expected, atol=1e-12)
    # on periodic waves the same
    n = 24
    j = np.arange(n)
    periodic = Dissipation(0, h=h, order=order, strength=0.3, periodic=True)
    for k in (1, 7, 12):
        omega = 2 * np.pi * k / n
        wave = np.exp(1j * omega * j)
        np.testing.assert_allclose(
            periodic(wave), -0.3 * np.sin(omega / 2) ** order / h * wave, atol=1e-11
        )


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_dissipation_vanishes_on_polynomials(order):
    x = np.linspace(-1, 1, 31)
    q = Dissipation(0, h=x[1] - x[0], order=order, strength=1.0)
    p = order // 2
    for degree in range(order):
        result = q(x**degree)
        np.testing.assert_allclose(result[p:-p], 0, atol=1e-9)
        if degree < p:
            # everywhere, also at the boundary
            np.testing.assert_allclose(result, 0, atol=1e-9)
    # x^(2p): (D+ D-)^p gives (2p)!
    h = x[1] - x[0]
    expected = (-1) ** (p + 1) * h ** (order - 1) / 4**p * math.factorial(order)
    np.testing.assert_allclose(q(x**order)[p:-p], expected, rtol=1e-6)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("order", [2, 4, 6])
def test_dissipation_matrix_is_symmetric_negative_semidefinite(order, periodic):
    q = Dissipation(0, h=0.1, order=order, strength=0.5, periodic=periodic)
    mat = q.matrix(25).toarray()
    np.testing.assert_allclose(mat, mat.T, atol=1e-14)
    eigenvalues = np.linalg.eigvalsh(mat)
    assert eigenvalues.max() < 1e-12
    # the shortest wave is damped by sigma / h
    assert eigenvalues.min() >= -0.5 / 0.1 - 1e-9


def test_dissipation_in_two_dimensions():
    x = np.linspace(0, 1, 12)
    y = np.linspace(0, 1, 15)
    f = np.random.default_rng(3).standard_normal((12, 15))
    for axis in (0, 1, -1):
        q = Dissipation(axis, h=0.1, order=4, strength=0.2)
        np.testing.assert_allclose(
            (q.matrix(f.shape) @ f.ravel()).reshape(f.shape), q(f), atol=1e-12
        )
    q = Dissipation(1, h=0.1)
    expected = np.array([Dissipation(0, h=0.1)(row) for row in f])
    np.testing.assert_allclose(q(f), expected, atol=1e-12)
    assert x.size == 12 and y.size == 15


def test_dissipation_of_expression_and_integer_input():
    q = Dissipation(0, h=1.0, order=2, strength=1.0)
    np.testing.assert_allclose(q(np.array([0, 0, 4, 0, 0])), [0, 1, -2, 1, 0])
    f = np.linspace(0, 1, 9) ** 3
    d = Diff(0, 0.125)
    np.testing.assert_allclose(q(d, f), q(d(f)))
    q.set_accuracy(4)  # no effect
    assert q.order == 2
    assert str(q) == "Dissipation(axis=0, order=2, strength=1)"


def test_dissipation_damps_the_wiggles_of_central_advection():
    """Central advection of a step keeps its wiggles; dissipation damps them
    and leaves the smooth part nearly as it is."""
    n = 100
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    u0 = np.exp(-200 * (x - 0.5) ** 2) + (np.abs(x - 0.25) < 0.05)
    t = np.linspace(0, 1, 501)
    advection = -1 * Diff(0, h, acc=4, periodic=True)
    plain = TimeDependentPDE(advection, u0, None, t).solve(method="rk4")
    q = Dissipation(0, h=h, order=6, strength=0.5, periodic=True)
    damped = TimeDependentPDE(advection + q, u0, None, t).solve(method="rk4")
    # after one period the solution is back at the start
    error_plain = np.abs(plain - u0).max()
    error_damped = np.abs(damped - u0).max()
    assert error_damped < error_plain
    # total variation: the dissipation removes the wiggles
    tv = lambda u: np.abs(np.diff(u)).sum()  # noqa: E731
    assert tv(damped) < tv(plain)
    # the mass stays
    assert damped.sum() == pytest.approx(u0.sum(), rel=1e-12)


def test_dissipation_input_validation():
    with pytest.raises(TypeError, match="axis"):
        Dissipation(0.5, h=0.1)
    with pytest.raises(ValueError, match="spacing"):
        Dissipation(0, h=np.linspace(0, 1, 5))
    with pytest.raises(ValueError, match="spacing"):
        Dissipation(0, h=-0.1)
    with pytest.raises(ValueError, match="even"):
        Dissipation(0, h=0.1, order=3)
    with pytest.raises(ValueError, match="positive number"):
        Dissipation(0, h=0.1, strength=0)
    with pytest.raises(TypeError, match="True or False"):
        Dissipation(0, h=0.1, periodic="yes")
    with pytest.raises(ValueError, match="at least 7 points"):
        Dissipation(0, h=0.1, order=6, periodic=True)(np.ones(5))
    with pytest.raises(ValueError, match="at least 3 points"):
        Dissipation(0, h=0.1, order=4)(np.ones(2))
    with pytest.raises(ValueError, match="axis 2"):
        Dissipation(2, h=0.1)(np.ones((4, 4)))
