import numpy as np
import pytest

from findiff import PDE, BoundaryConditions, Convection, Diff, DivGrad


def _measured_orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


# DivGrad


@pytest.mark.parametrize("jump_after", [3, 8, 15])
@pytest.mark.parametrize("ratio", [10.0, 0.01])
def test_piecewise_constant_coefficient_is_exact_with_harmonic_average(
    jump_after, ratio
):
    n = 21
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    a1, a2 = 1.0, ratio
    a = np.where(np.arange(n) <= jump_after, a1, a2)
    bcs = BoundaryConditions(x.shape)
    bcs[0] = 0
    bcs[-1] = 1
    u = PDE(DivGrad(a, h=h, average="harmonic"), np.zeros(n), bcs).solve()

    # the jump lies at the midpoint; the flux q is constant
    xs = (x[jump_after] + x[jump_after + 1]) / 2
    q = 1 / (xs / a1 + (1 - xs) / a2)
    exact = np.where(x <= xs, q * x / a1, q * xs / a1 + q * (x - xs) / a2)
    np.testing.assert_allclose(u, exact, atol=1e-13)


def test_arithmetic_average_is_not_exact_for_jumps():
    n = 21
    x = np.linspace(0, 1, n)
    a = np.where(x < 0.42, 1.0, 10.0)
    bcs = BoundaryConditions(x.shape)
    bcs[0] = 0
    bcs[-1] = 1
    u_ari = PDE(DivGrad(a, h=x[1] - x[0]), np.zeros(n), bcs).solve()
    u_har = PDE(DivGrad(a, h=x[1] - x[0], average="harmonic"), np.zeros(n), bcs).solve()
    assert np.abs(u_ari - u_har).max() > 1e-2


def test_matrix_is_symmetric_and_negative_semidefinite():
    x = np.linspace(0, 1, 30)
    a = 1 + x + np.sin(5 * x) ** 2
    A = DivGrad(a, h=x[1] - x[0]).matrix(x.shape).toarray()
    interior = A[1:-1, 1:-1]
    np.testing.assert_array_equal(interior, interior.T)
    assert np.linalg.eigvalsh(interior).max() < 0

    xp = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    for acc in (2, 4, 6):
        A = DivGrad(2 + np.sin(xp), h=xp[1] - xp[0], periodic=True, acc=acc).matrix(
            xp.shape
        )
        A = A.toarray()
        np.testing.assert_allclose(A, A.T, atol=1e-12 * np.abs(A).max())
        eigenvalues = np.linalg.eigvalsh(A)
        assert eigenvalues.max() < 1e-10 * np.abs(eigenvalues).max()
        # constants are in the null space: the flux of a constant vanishes
        np.testing.assert_allclose(A @ np.ones(32), 0, atol=1e-10)


def test_conserves_the_integral_on_periodic_grids():
    x = np.linspace(0, 1, 40, endpoint=False)
    u = np.exp(np.sin(2 * np.pi * x))
    a = 1.5 + np.cos(2 * np.pi * x)
    assert abs(DivGrad(a, h=x[1] - x[0], periodic=True)(u).sum()) < 1e-10


@pytest.mark.parametrize(
    "acc, sizes, order",
    [(2, (41, 81, 161), 1.95), (4, (41, 81, 161), 3.85), (6, (21, 41, 81), 5.3)],
)
def test_order_on_uniform_grid(acc, sizes, order):
    errors = []
    for n in sizes:
        x = np.linspace(0, 1, n)
        a = 1 + x**2
        u = np.sin(3 * x)
        exact = 2 * x * 3 * np.cos(3 * x) - (1 + x**2) * 9 * np.sin(3 * x)
        result = DivGrad(a, h=x[1] - x[0], acc=acc)(u)
        errors.append(np.abs(result - exact)[acc:-acc].max())
    assert np.all(_measured_orders(errors) > order)


def test_order_on_periodic_grid_with_harmonic_average():
    errors = []
    for n in (32, 64, 128):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a = 2 + np.sin(x)
        u = np.cos(2 * x)
        exact = np.cos(x) * (-2 * np.sin(2 * x)) + a * (-4 * np.cos(2 * x))
        result = DivGrad(a, h=x[1] - x[0], periodic=True, acc=4, average="harmonic")(u)
        errors.append(np.abs(result - exact).max())
    assert np.all(_measured_orders(errors) > 3.8)


def test_non_uniform_grid():
    errors = []
    for n in (21, 41, 81):
        s = np.linspace(0, 1, n)
        x = s + 0.2 * s * (1 - s)
        a = 1 + x
        u = x**3
        exact = 3 * x**2 + (1 + x) * 6 * x
        result = DivGrad(a, coords=[x])(u)
        errors.append(np.abs(result - exact)[1:-1].max())
    # one axis: the coordinates may also be given as an array
    np.testing.assert_array_equal(DivGrad(a, coords=x)(u), result)
    # the flux form on a non-uniform grid is of first order at least
    assert np.all(_measured_orders(errors) > 0.9)
    assert errors[-1] < 1e-2


def test_two_dimensions_and_coefficient_at_midpoints():
    x = np.linspace(0, 1, 15)
    y = np.linspace(0, 2, 21)
    hx, hy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    a = 1 + X * Y
    u = X**2 + Y**2
    exact = 4 * X * Y + 4 * a
    L = DivGrad(a, h=[hx, hy])
    np.testing.assert_allclose(L(u)[1:-1, 1:-1], exact[1:-1, 1:-1], atol=1e-10)
    np.testing.assert_allclose(L.matrix(u.shape) @ u.ravel(), L(u).ravel())

    # the same coefficient, given at the midpoints along each axis
    xm = (x[1:] + x[:-1]) / 2
    ym = (y[1:] + y[:-1]) / 2
    a_x = 1 + xm[:, None] * y[None, :]
    a_y = 1 + x[:, None] * ym[None, :]
    L_mid = DivGrad([a_x, a_y], h=[hx, hy])
    np.testing.assert_allclose(L_mid(u), L(u), atol=1e-10)

    # a constant coefficient is the Laplacian
    lap = Diff(0, hx) ** 2 + Diff(1, hy) ** 2
    np.testing.assert_allclose(
        DivGrad(2.0, h=[hx, hy])(u)[1:-1, 1:-1], 2 * lap(u)[1:-1, 1:-1]
    )


def test_divgrad_input_validation():
    with pytest.raises(ValueError, match="exactly one"):
        DivGrad(1.0)
    with pytest.raises(ValueError, match="exactly one"):
        DivGrad(1.0, h=0.1, coords=[np.linspace(0, 1, 5)])
    with pytest.raises(ValueError, match="average"):
        DivGrad(1.0, h=0.1, average="geometric")
    with pytest.raises(ValueError, match="one array per axis"):
        DivGrad([np.ones(4)], h=[0.1, 0.1])
    with pytest.raises(ValueError, match="axes"):
        DivGrad(np.ones((3, 3)), h=0.1)
    with pytest.raises(ValueError, match="entries"):
        DivGrad(1.0, h=[0.1, 0.1], periodic=[True])
    # periodic and period per axis
    x = np.linspace(0, 1, 10, endpoint=False)
    np.testing.assert_allclose(
        DivGrad(1.0, h=[0.1], periodic=[True])(np.sin(2 * np.pi * x)),
        DivGrad(1.0, h=0.1, periodic=True)(np.sin(2 * np.pi * x)),
    )
    with pytest.raises(NotImplementedError, match="acc"):
        DivGrad(1.0, h=0.1).set_accuracy(4)
    assert str(DivGrad(1.0, h=0.1)) == "div(a grad)"


# Convection


def _periodic(n=48):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return x, x[1] - x[0]


@pytest.mark.parametrize("acc", [2, 4])
def test_skew_form_is_antisymmetric(acc):
    x, h = _periodic()
    v = 1 + 0.5 * np.cos(x)
    C = Convection(v, h=h, form="skew", periodic=True, acc=acc).matrix(x.shape)
    C = C.toarray()
    np.testing.assert_allclose(C, -C.T, atol=1e-13 * np.abs(C).max())
    # so the energy sum(u^2) is conserved: u . C u = 0
    u = np.exp(np.sin(x))
    assert abs(u @ C @ u) < 1e-10 * np.abs(C).max()


def test_conservative_form_conserves_the_integral():
    x, h = _periodic()
    v = 1 + 0.5 * np.cos(x)
    u = np.exp(np.sin(x))
    assert abs(Convection(v, h=h, form="conservative", periodic=True)(u).sum()) < 1e-10
    assert abs(Convection(v, h=h, form="advective", periodic=True)(u).sum()) > 1e-3


@pytest.mark.parametrize("form", ["advective", "conservative", "skew"])
def test_forms_converge_to_their_exact_operators(form):
    errors = []
    for n in (32, 64, 128):
        x, h = _periodic(n)
        v = 1 + 0.5 * np.cos(x)
        u = np.sin(2 * x)
        advective = v * 2 * np.cos(2 * x)
        conservative = advective - 0.5 * np.sin(x) * u
        exact = {
            "advective": advective,
            "conservative": conservative,
            "skew": (advective + conservative) / 2,
        }[form]
        result = Convection(v, h=h, form=form, periodic=True, acc=4)(u)
        errors.append(np.abs(result - exact).max())
    assert np.all(_measured_orders(errors) > 3.8)


def test_convection_in_two_dimensions():
    x = np.linspace(0, 1, 11)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = X**2 * Y
    # v = (y, -x) is divergence free: all forms agree up to the error
    v = (Y, -X)
    advective = Y * 2 * X * Y - X * X**2
    for form in ("advective", "conservative", "skew"):
        result = Convection(v, h=[h, h], form=form)(u)
        np.testing.assert_allclose(result, advective, atol=1e-10)
    c = Convection((1.0, 2.0), h=[h, h])
    np.testing.assert_allclose(c(u), 2 * X * Y + 2 * X**2, atol=1e-10)
    assert c.matrix(u.shape).shape == (121, 121)


def test_convection_input_validation():
    with pytest.raises(ValueError, match="form"):
        Convection(1.0, h=0.1, form="flux")
    with pytest.raises(ValueError, match="one velocity component per axis"):
        Convection(np.ones((3, 3)), h=[0.1, 0.1])
    with pytest.raises(ValueError, match="components"):
        Convection((1.0,), h=[0.1, 0.1])
    assert str(Convection(1.0, h=0.1, form="skew")) == "Convection(form='skew')"
