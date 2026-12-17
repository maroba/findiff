import numpy as np
import pytest

from findiff import BoundaryConditions, Diff, Filter
from findiff.filters import filter_coefficients
from findiff.ivp import TimeDependentPDE


def test_coefficients_match_gaitonde_visbal():
    # tenth order filter from Gaitonde and Visbal (2000), table I
    alpha = 0.3
    expected = np.array(
        [
            (193 + 126 * alpha) / 256,
            (105 + 302 * alpha) / 256,
            15 * (-1 + 2 * alpha) / 64,
            45 * (1 - 2 * alpha) / 512,
            5 * (-1 + 2 * alpha) / 256,
            (1 - 2 * alpha) / 512,
        ]
    )
    np.testing.assert_allclose(filter_coefficients(10, alpha), expected)


def test_second_order_coefficients():
    alpha = 0.2
    np.testing.assert_allclose(
        filter_coefficients(2, alpha), [0.5 + alpha, 0.5 + alpha]
    )


@pytest.mark.parametrize("acc", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("alpha", [-0.2, 0.0, 0.45, 0.49])
def test_transfer_function(acc, alpha):
    filt = Filter(0, acc=acc, alpha=alpha)
    assert filt.transfer_function(0.0) == pytest.approx(1)
    assert filt.transfer_function(np.pi) == pytest.approx(0, abs=1e-12)
    omega = np.linspace(0, np.pi, 200)
    values = filt.transfer_function(omega)
    assert np.all(values <= 1 + 1e-12)
    assert np.all(values >= -1e-12)
    # 1 - T vanishes to order acc at omega = 0
    small = np.array([0.2, 0.1])
    defect = 1 - filt.transfer_function(small)
    order = np.log(defect[0] / defect[1]) / np.log(2)
    assert order == pytest.approx(acc, abs=0.2)


def test_sharper_filters_touch_fewer_waves():
    omega = np.pi / 2
    weak = Filter(0, acc=8, alpha=0.49).transfer_function(omega)
    strong = Filter(0, acc=8, alpha=0.3).transfer_function(omega)
    assert strong < weak < 1


@pytest.mark.parametrize("acc", [2, 4, 8])
def test_periodic_filter_acts_on_waves_by_transfer_function(acc):
    n = 32
    j = np.arange(n)
    filt = Filter(0, acc=acc, alpha=0.4, periodic=True)
    for k in (1, 5, 11, 16):
        omega = 2 * np.pi * k / n
        wave = np.cos(omega * j)
        np.testing.assert_allclose(
            filt(wave), filt.transfer_function(omega) * wave, atol=1e-12
        )


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_explicit_filter_keeps_polynomials_in_the_interior(acc):
    n = 30
    x = np.linspace(-1, 1, n)
    filt = Filter(0, acc=acc, alpha=0.0)
    inner = slice(acc // 2, n - acc // 2)
    for degree in range(acc):
        f = x**degree
        np.testing.assert_allclose(filt(f)[inner], f[inner], atol=1e-12)


@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("alpha", [0.0, 0.4])
def test_order_of_the_filter(acc, alpha):
    errors = []
    for n in (32, 64):
        x = np.linspace(0, 1, n, endpoint=False)
        f = np.exp(np.sin(2 * np.pi * x))
        filt = Filter(0, acc=acc, alpha=alpha, periodic=True)
        errors.append(np.abs(filt(f) - f).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(acc, abs=0.2)


def test_boundary_points_are_kept():
    rng = np.random.default_rng(1)
    f = rng.normal(size=20)
    g = Filter(0, acc=10, alpha=0.45)(f)
    assert g[0] == f[0] and g[-1] == f[-1]
    assert np.abs(g[1:-1] - f[1:-1]).max() > 0


def test_odd_even_noise_is_removed():
    n = 40
    x = np.linspace(0, 1, n, endpoint=False)
    smooth = np.sin(2 * np.pi * x)
    noise = 0.1 * (-1.0) ** np.arange(n)
    g = Filter(0, acc=8, alpha=0.45, periodic=True)(smooth + noise)
    assert np.abs(g - smooth).max() < 1e-4
    # without periodicity, the boundary points keep their noise, and its
    # influence decays away from the boundary
    x = np.linspace(0, 1, n)
    smooth = np.sin(2 * np.pi * x)
    g = Filter(0, acc=8, alpha=0.45)(smooth + noise)
    error = np.abs(g - smooth)
    assert error[0] == pytest.approx(0.1)
    assert np.all(np.diff(error[: n // 2]) < 0)
    assert error[15 : n - 15].max() < 1e-3


@pytest.mark.parametrize("periodic", [False, True])
def test_filter_never_amplifies(periodic):
    n = 40
    for acc in (2, 6, 10):
        matrix = Filter(0, acc=acc, alpha=0.49, periodic=periodic).matrix(n)
        eigenvalues = np.linalg.eigvals(matrix.toarray())
        assert np.abs(eigenvalues).max() <= 1 + 1e-10


def test_matrix_matches_application_in_2d():
    rng = np.random.default_rng(2)
    f = rng.normal(size=(9, 13))
    for axis, periodic in ((0, False), (1, True), (-1, False)):
        filt = Filter(axis, acc=4, alpha=0.3, periodic=periodic)
        np.testing.assert_allclose(
            filt.matrix(f.shape) @ f.reshape(-1), filt(f).reshape(-1), atol=1e-12
        )


def test_filter_along_second_axis_filters_each_line():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(4, 16))
    filt = Filter(1, acc=6, alpha=0.4, periodic=True)
    expected = np.array([Filter(0, acc=6, alpha=0.4, periodic=True)(row) for row in f])
    np.testing.assert_allclose(filt(f), expected)


def test_filter_complex_and_integer_input():
    filt = Filter(0, acc=4, alpha=0.3, periodic=True)
    re = np.cos(np.arange(10.0))
    im = np.sin(np.arange(10.0))
    np.testing.assert_allclose(filt(re + 1j * im), filt(re) + 1j * filt(im))
    integers = np.arange(10)
    np.testing.assert_allclose(filt(integers), filt(integers.astype(float)))


def test_filter_of_expression():
    x = np.linspace(0, 1, 21)
    d_dx = Diff(0, x[1] - x[0])
    filt = Filter(0, acc=4, alpha=0.4)
    np.testing.assert_allclose(filt(d_dx, x**2), filt(d_dx(x**2)))
    composed = filt * d_dx
    np.testing.assert_allclose(composed(x**2), filt(d_dx(x**2)))


def test_short_non_periodic_arrays_are_filtered_with_lower_order():
    for n in (1, 2, 3, 5):
        f = np.arange(float(n)) ** 2
        g = Filter(0, acc=10, alpha=0.4)(f)
        assert g.shape == f.shape
        assert np.all(np.isfinite(g))


def test_str():
    assert str(Filter(1, acc=6, alpha=0.4)) == "Filter(axis=1, acc=6, alpha=0.4)"


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"acc": 3}, ValueError),
        ({"acc": 0}, ValueError),
        ({"acc": True}, ValueError),
        ({"acc": 2.0}, ValueError),
        ({"alpha": 0.5}, ValueError),
        ({"alpha": -0.5}, ValueError),
        ({"alpha": "0.4"}, TypeError),
        ({"alpha": True}, TypeError),
        ({"periodic": 1}, TypeError),
        ({"axis": 1.0}, TypeError),
        ({"axis": True}, TypeError),
    ],
)
def test_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        Filter(**kwargs)


def test_wrong_axis_and_short_periodic_array():
    with pytest.raises(ValueError, match="axis 2"):
        Filter(2)(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="axis 1 of an array with 1 dimension"):
        Filter(1).matrix(10)
    with pytest.raises(ValueError, match="at least 9 points"):
        Filter(0, acc=8, periodic=True)(np.zeros(8))


def test_time_dependent_pde_with_filter_stays_stable():
    # inviscid-like Burgers equation with compact differences: without the
    # filter, the short waves at the steepening front grow without bound
    n = 64
    x = np.linspace(0, 1, n, endpoint=False)
    d_dx = Diff(0, x[1] - x[0], periodic=True, acc=6, compact=3)

    def rhs(u):
        return -u * d_dx(u) + 0.002 * d_dx(d_dx(u))

    t = np.linspace(0, 0.5, 301)
    u0 = 0.5 + np.sin(2 * np.pi * x)
    pde = TimeDependentPDE(rhs, u0, BoundaryConditions((n,)), t)
    with pytest.warns(RuntimeWarning, match="not finite"):
        with np.errstate(all="ignore"):
            pde.solve("rk4")
    u = pde.solve("rk4", filter=Filter(0, acc=8, alpha=0.45, periodic=True))
    assert np.all(np.isfinite(u))
    assert np.abs(u).max() < 1.6


def test_filter_keeps_dirichlet_values():
    # 2D heat equation: the filter along x also acts on the edges y = 0 and
    # y = 1, whose Dirichlet values must survive
    n = 11
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    L = Diff(0, h) ** 2 + Diff(1, h) ** 2
    bc = BoundaryConditions((n, n))
    edge = np.sin(np.pi * x) + 0.3 * (-1.0) ** np.arange(n)
    bc[:, 0] = edge
    bc[:, -1] = 0
    bc[0, :] = 0
    bc[-1, :] = 0
    t = np.linspace(0, 0.01, 11)
    u0 = np.zeros((n, n))
    calls = []

    def filt(u):
        calls.append(1)
        return Filter(0, acc=4, alpha=0.3)(u)

    u = TimeDependentPDE(L, u0, bc, t).solve(filter=filt)
    assert len(calls) == 10
    np.testing.assert_allclose(u[1:-1, 0], edge[1:-1])


def test_filter_in_second_order_problem_keeps_waves():
    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    bc = BoundaryConditions((n,))
    bc[0] = 0
    bc[-1] = 0
    t = np.linspace(0, 0.5, 201)
    u0 = np.sin(np.pi * x)
    v0 = np.zeros(n)
    pde = TimeDependentPDE(Diff(0, h) ** 2, u0, bc, t, v0=v0)
    plain = pde.solve("rk4", store_every=200)
    filtered = pde.solve("rk4", store_every=200, filter=Filter(0, acc=8, alpha=0.45))
    exact_u = np.cos(np.pi * 0.5) * u0
    exact_v = -np.pi * np.sin(np.pi * 0.5) * u0
    for solution in (plain, filtered):
        assert np.abs(solution.final - exact_u).max() < 1e-3
        assert np.abs(solution.v[-1] - exact_v).max() < 5e-3


def test_filter_must_be_callable():
    bc = BoundaryConditions((5,))
    pde = TimeDependentPDE(Diff(0, 1.0) ** 2, np.zeros(5), bc, [0, 0.1])
    with pytest.raises(TypeError, match="callable"):
        pde.solve(filter=0.4)
