import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

import findiff
from findiff import FinDiff

pytestmark = pytest.mark.filterwarnings(
    "ignore:FinDiff is deprecated:DeprecationWarning"
)


def test_findiff_should_raise_exception_when_applied_to_unevaluated_function():
    def f(x, y):
        return 5 * x**2 - 5 * x + 10 * y**2 - 10 * y  # pragma: no cover

    d_dx = FinDiff(1, 0.01)
    with pytest.raises(ValueError):
        d_dx(f)


def test_matrix_representation_doesnt_work_for_order_greater_2_issue_24():
    x = np.zeros(10)
    d3_dx3 = FinDiff((0, 1, 3))
    mat = d3_dx3.matrix(x.shape)

    assert pytest.approx(mat[0, 0]) == -2.5
    assert pytest.approx(mat[1, 1]) == -2.5
    assert pytest.approx(mat[2, 0]) == -0.5


def test_high_accuracy_results_in_type_error():
    # in issue 25 the following line resulted in a TypeError
    findiff.coefficients(deriv=1, acc=16)


def test_matrix_repr_with_different_accs():
    # issue 28
    shape = (11,)
    d1 = findiff.FinDiff(0, 1, 2).matrix(shape)
    d2 = findiff.FinDiff(0, 1, 2, acc=4).matrix(shape)

    assert np.max(np.abs((d1 - d2).toarray())) > 1

    x = np.linspace(0, 10, 11)
    f = x**2
    df = d2.dot(f)
    np.testing.assert_almost_equal(2 * np.ones_like(f), df)


def test_accuracy_should_be_passed_down_to_stencil():
    # issue 31

    shape = 11, 11
    dx = 1.0
    d1x = FinDiff(0, dx, 1, acc=4)
    stencil1 = d1x.stencil(shape)

    expected = {
        ("L", "L"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("L", "C"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("L", "H"): {
            (0, 0): -2.083333333333331,
            (1, 0): 3.9999999999999916,
            (2, 0): -2.999999999999989,
            (3, 0): 1.3333333333333268,
            (4, 0): -0.24999999999999858,
        },
        ("C", "L"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("C", "C"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("C", "H"): {
            (-2, 0): 0.08333333333333333,
            (-1, 0): -0.6666666666666666,
            (1, 0): 0.6666666666666666,
            (2, 0): -0.08333333333333333,
        },
        ("H", "L"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
        ("H", "C"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
        ("H", "H"): {
            (-4, 0): 0.24999999999999958,
            (-3, 0): -1.3333333333333313,
            (-2, 0): 2.9999999999999956,
            (-1, 0): -3.999999999999996,
            (0, 0): 2.0833333333333317,
        },
    }

    for char_pt in stencil1.data:
        stl = stencil1.data[char_pt]
        assert_dict_almost_equal(expected[char_pt], stl)

    d1x = FinDiff(0, dx, 1, acc=4)
    stencil1 = d1x.stencil(shape)
    for char_pt in stencil1.data:
        stl = stencil1.data[char_pt]
        assert_dict_almost_equal(expected[char_pt], stl)


def test_order_as_numpy_integer():

    order = np.ones(3, dtype=np.int32)[0]
    d_dx = FinDiff(0, 0.1, order)  # raised an AssertionError with the bug

    np.testing.assert_allclose(d_dx(np.linspace(0, 1, 11)), np.ones(11))


def assert_dict_almost_equal(first, second):
    for k in set(first) & set(second):
        assert first[k] == pytest.approx(second[k], rel=1.0e-8)
    # NOTE: missing item(s) should be zero
    for k in set(first) - set(second):
        assert first[k] == pytest.approx(0, abs=1.0e-8)
    for k in set(second) - set(first):
        assert 0 == pytest.approx(second[k], abs=1.0e-8)


class TestIssue90:
    def test_reproduce_issue90(self):

        x = np.array([0.0, 1.0, 1.5, 3.5, 4.0, 6.0])
        f1 = np.array([1, 2, 4, 7, 11, 16])
        f2 = np.sin(x)

        d_dx = FinDiff(0, x, acc=2)
        df_dx1 = d_dx(f1)
        df_dx2 = d_dx(f2)

        grad1 = np.gradient(f1, x, edge_order=2)
        grad2 = np.gradient(f2, x, edge_order=2)

        assert_array_almost_equal(df_dx2, grad2)
        assert_array_almost_equal(df_dx1, grad1)


# --- found by probing edge cases ------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("step", [1, 1000, 3000])
def test_integer_coordinates_do_not_overflow(acc, step):
    x = np.arange(40) * step
    assert x.dtype.kind == "i"
    f = np.sin(3 * x / x[-1])
    for order in (1, 2):
        expected = (findiff.Diff(0, x.astype(float), acc=acc) ** order)(f)
        actual = (findiff.Diff(0, x, acc=acc) ** order)(f)
        # values close to zero come from cancellation: compare with the size
        size = np.max(np.abs(expected))
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10 * size)
        matrix = (findiff.Diff(0, x, acc=acc) ** order).matrix(x.shape)
        np.testing.assert_allclose(matrix @ f, expected, rtol=1e-9, atol=1e-9 * size)


def test_integer_coordinates_in_coefficients_non_uni():
    from findiff.coefs import coefficients_non_uni

    x = np.arange(40) * 3000
    for idx in (0, 20, 39):
        with_int = coefficients_non_uni(2, 4, x, idx)
        with_float = coefficients_non_uni(2, 4, x.astype(float), idx)
        np.testing.assert_allclose(
            with_int["coefficients"], with_float["coefficients"], rtol=1e-12
        )


def test_lists_are_not_repeated_by_a_number_to_the_right():
    x = np.linspace(0, 1, 11)
    d_dx = findiff.Diff(0, x[1] - x[0])
    f = list(x**2)
    np.testing.assert_allclose((d_dx * 2)(f), 4 * x, atol=1e-12)
    np.testing.assert_allclose((d_dx + 2)(f), 2 * x + 2 * x**2, atol=1e-12)
    np.testing.assert_allclose((findiff.Identity() * 3)(tuple(f)), 3 * x**2)


def test_shape_given_as_a_number():
    d2_dx2 = findiff.Diff(0, 0.1) ** 2
    values, vectors = d2_dx2.eigs(30, k=2, sigma=-1.0)
    assert vectors.shape == (30, 2)
    periodic = findiff.Diff(0, 0.1, periodic=True) ** 2
    values, vectors = periodic.eigsh(30, k=2, sigma=-1.0)
    assert vectors.shape == (30, 2)
    assert d2_dx2.stencil(8).data == d2_dx2.stencil((8,)).data
    assert d2_dx2.stencil(8).apply_all(np.arange(8.0) ** 2) == pytest.approx(200)


def test_complex_multiple_of_the_identity_has_a_complex_matrix():
    from findiff.operators import ScalarOperator

    matrix = ScalarOperator(2j).matrix((2, 3))
    np.testing.assert_array_equal(matrix.toarray(), 2j * np.eye(6))
    assert ScalarOperator(2).matrix(3).dtype == float


@pytest.mark.parametrize("optimized, npts", [(7, 5), (9, 6), (9, 7), (11, 8)])
def test_optimized_stencil_on_a_grid_that_is_too_small(optimized, npts):
    d_dx = findiff.Diff(0, 0.1, optimized=optimized)
    with pytest.raises(findiff.GridSizeError, match="needs at least"):
        d_dx(np.arange(npts, dtype=float))
    with pytest.raises(findiff.GridSizeError, match="needs at least"):
        d_dx.matrix((npts,))
    # the smallest grid that fits has no interior points
    smallest = 2 * (optimized // 2)
    f = np.arange(smallest, dtype=float) ** 2 * 0.01
    np.testing.assert_allclose(d_dx(f), 0.2 * np.arange(smallest), atol=1e-12)
    np.testing.assert_allclose(d_dx.matrix((smallest,)) @ f, d_dx(f), atol=1e-12)


@pytest.mark.parametrize(
    "offsets, partials",
    [
        ([-1, 0, 1], {(3,): 1}),
        ([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], {(1, 1): 1}),
        # on the diagonals, the second derivatives along x and y are the same
        ([(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)], {(2, 0): 1}),
        ([(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)], {(2, 0): 1, (0, 2): 2}),
    ],
)
def test_stencil_that_cannot_represent_the_derivative(offsets, partials):
    with pytest.raises(ValueError, match="cannot represent"):
        findiff.Stencil(offsets, partials)


def test_stencil_with_equations_that_depend_on_each_other():
    # ... but their sum is fine
    diagonals = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    stencil = findiff.Stencil(diagonals, {(2, 0): 1, (0, 2): 1})
    assert stencil.values == pytest.approx(
        {(0, 0): -2, (1, 1): 0.5, (-1, -1): 0.5, (1, -1): 0.5, (-1, 1): 0.5}
    )
    stencil = findiff.Stencil([-1, 0, 1], {(2,): 1, (3,): 0})
    assert stencil.values == pytest.approx({(-1,): 1, (0,): -2, (1,): 1})


def test_stencil_needs_one_derivative_order_per_axis():
    cross = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    with pytest.raises(ValueError, match="one order per axis"):
        findiff.Stencil(cross, {(2,): 1})


@pytest.mark.parametrize("spacing", [1e-6, 1e-3, 1.0, 2e3, 1e5])
def test_accuracy_of_a_stencil_does_not_depend_on_the_spacing(spacing):
    assert findiff.Stencil([-1, 0, 1], {(2,): 1}, spacings=spacing).accuracy == 2
    assert findiff.Stencil(range(-2, 3), {(1,): 1}, spacings=spacing).accuracy == 4
    cross = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    laplace = findiff.Stencil(cross, {(2, 0): 1, (0, 2): 1}, spacings=[spacing, 1.0])
    assert laplace.accuracy == 2


def test_stencil_offsets_must_be_integers():
    with pytest.raises(ValueError, match="must be integers"):
        findiff.Stencil([-0.5, 0.5], {(1,): 1})
    with pytest.raises(ValueError, match="one entry per axis"):
        findiff.Stencil([(0, 0), (1,), (0, 1)], {(1, 0): 1})
    # integers written as floating point numbers are fine
    assert findiff.Stencil([-1.0, 0.0, 1.0], {(2,): 1}).values == pytest.approx(
        {(-1,): 1, (0,): -2, (1,): 1}
    )


def test_wide_stencil_with_large_powers_of_the_offsets():
    # 12**24 is not a 64 bit integer. The equations of so wide a stencil are
    # ill-conditioned, which limits the accuracy of its weights.
    stencil = findiff.Stencil(list(range(-12, 13)), {(2,): 1}, spacings=0.5)
    x = np.arange(-12, 13) * 0.5
    assert stencil(x**2, at=12) == pytest.approx(2, rel=1e-3)
    assert stencil(np.exp(x / 3), at=12) == pytest.approx(1 / 9, rel=1e-3)


def test_symbolic_derivative_on_a_non_equidistant_mesh():
    sympy = pytest.importorskip("sympy")
    mesh = findiff.SymbolicMesh("x", equidistant=False)
    x = mesh.coord[0]
    u = mesh.create_symbol("u")
    i = sympy.Symbol("i", integer=True)
    points = {
        -1: sympy.Rational(-3, 10),
        0: sympy.Integer(0),
        1: sympy.Rational(1, 2),
        2: sympy.Rational(6, 5),
    }
    t = sympy.Symbol("t")
    for degree, offsets in [
        (1, (-1, 0, 1)),
        (1, (-1, 0)),
        (1, (0, 1, 2)),
        (2, (-1, 0, 1)),
        (2, (-1, 0, 1, 2)),
    ]:
        formula = findiff.SymbolicDiff(mesh, axis=0, degree=degree)(
            u, at=i, offsets=offsets
        )
        # exact for the polynomials that the stencil can represent
        for power in range(len(offsets)):
            values = {x[i + k]: points[k] for k in offsets}
            values.update({u[i + k]: points[k] ** power for k in offsets})
            values[x[i]] = 0
            exact = sympy.diff(t**power, t, degree).subs(t, 0)
            assert sympy.simplify(formula.subs(values) - exact) == 0


def _decreasing_grid():
    x = np.linspace(0, 1, 51) ** 1.5
    return x, x[::-1].copy()


@pytest.mark.parametrize("upwind", [1, -1])
def test_upwind_derivative_on_decreasing_coordinates(upwind):
    x, x_down = _decreasing_grid()
    f = np.sin(3 * x)
    expected = findiff.Diff(0, x, upwind=upwind, acc=2)(f)
    actual = findiff.Diff(0, x_down, upwind=upwind, acc=2)(f[::-1].copy())
    np.testing.assert_allclose(actual[::-1], expected, rtol=1e-10, atol=1e-10)
    assert np.max(np.abs(expected - 3 * np.cos(3 * x))) < 0.01


def test_staggered_operators_on_decreasing_coordinates():
    x, x_down = _decreasing_grid()
    f = np.sin(3 * x)
    for make in (
        lambda grid: findiff.Diff(0, grid, to="midpoints"),
        lambda grid: findiff.Interpolation(0, grid),
    ):
        expected = make(x)(f)
        actual = make(x_down)(f[::-1].copy())
        np.testing.assert_allclose(actual[::-1], expected, rtol=1e-10, atol=1e-10)


def test_dask_chunks_with_a_small_last_chunk():
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 101)
    f = np.sin(x)
    d = findiff.Diff(0, x[1] - x[0])
    for chunks in (100, (50, 50, 1), (1, 100)):
        result = d(da.from_array(f, chunks=chunks)).compute()
        np.testing.assert_allclose(result, d(f), rtol=1e-12, atol=1e-12)


def test_dask_keeps_the_imaginary_part_of_a_coefficient():
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 11)
    f = x**2
    op = 1j * findiff.Diff(0, x[1] - x[0])
    lazy = op(da.from_array(f, chunks=5))
    assert lazy.dtype == complex
    np.testing.assert_allclose(lazy.compute(), op(f), atol=1e-12)


def test_dask_on_a_periodic_non_uniform_grid_with_another_accuracy_order():
    da = pytest.importorskip("dask.array")
    x = np.sort(np.random.default_rng(0).uniform(0, 1, 60))
    f = np.sin(2 * np.pi * x / 1.1)
    op = findiff.Diff(0, x, acc=2, period=1.1) ** 2
    chunked = op(da.from_array(f, chunks=10), acc=4).compute()
    np.testing.assert_allclose(chunked, op(f, acc=4), rtol=1e-8, atol=1e-6)


@pytest.mark.parametrize("acc", [2, 4])
@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("period", [None, 1.1])
def test_dask_on_a_non_uniform_grid_is_the_same_at_chunk_borders(acc, order, period):
    da = pytest.importorskip("dask.array")
    x = np.sort(np.random.default_rng(0).uniform(0, 1, 60))
    if period is None:
        f = np.sin(5 * x)
        op = findiff.Diff(0, x, acc=acc) ** order
    else:
        f = np.sin(2 * np.pi * x / period)
        op = findiff.Diff(0, x, acc=acc, period=period) ** order
    whole = op(f)
    chunked = op(da.from_array(f, chunks=10)).compute()
    np.testing.assert_allclose(
        chunked, whole, rtol=1e-8, atol=1e-8 * np.abs(whole).max()
    )


def test_named_derivatives_with_different_settings_are_not_merged():
    xr = pytest.importorskip("xarray")
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    u = xr.DataArray(np.sin(x), dims="x", coords={"x": x})
    periodic, one_sided = findiff.Diff("x", periodic=True), findiff.Diff("x")
    product = periodic * one_sided
    np.testing.assert_allclose(product(u), periodic(one_sided(u)), atol=1e-12)
    # the same settings are still merged into the second derivative
    merged = periodic * findiff.Diff("x", periodic=True)
    assert merged.order == 2
    np.testing.assert_allclose(merged(u), -np.sin(x), atol=1e-2)


def test_named_derivatives_are_merged_only_with_the_same_grid():
    x = np.linspace(0, 1, 11)

    def merged(left, right):
        return getattr(left * right, "order", None) == 2

    assert merged(findiff.Diff("x"), findiff.Diff("x"))
    assert merged(findiff.Diff("x", 0.1), findiff.Diff("x", 0.1))
    assert merged(findiff.Diff("x", x), findiff.Diff("x", x.copy()))
    assert not merged(findiff.Diff("x", 0.1), findiff.Diff("x", 0.2))
    assert not merged(findiff.Diff("x", x), findiff.Diff("x", x**2))
    assert not merged(findiff.Diff("x", x), findiff.Diff("x"))
    assert not merged(findiff.Diff("x", periodic=True), findiff.Diff("x"))


@pytest.mark.parametrize("value", [0.0, 1.0, 5.0, 0.1, 20.5])
def test_tv_derivative_of_constant_data(value):
    u = findiff.tv_derivative(np.full(201, value), 0.005, alpha=1e-3)
    np.testing.assert_array_equal(u, np.zeros(201))


def test_tv_derivative_of_data_that_are_constant_up_to_rounding():
    f = 20.5 + 1e-15 * np.random.default_rng(1).standard_normal(101)
    u = findiff.tv_derivative(f, 0.01, alpha=1e-3)
    assert np.all(np.isfinite(u))
    assert np.max(np.abs(u)) < 1e-10


def test_estimate_error_needs_a_derivative_with_an_accuracy_order():
    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    for op in (
        findiff.FractionalDiff(0, 0.5, h=h),
        findiff.SmoothDiff(0, h, window=11, degree=2),
    ):
        with pytest.raises(ValueError, match="cannot be estimated"):
            op.estimate_error(np.exp(x))


@pytest.mark.parametrize("method", ["RK45", "BDF"])
def test_scipy_integrator_with_complex_operator_and_real_initial_values(method):
    nx = 41
    x = np.linspace(-5, 5, nx)
    dx = x[1] - x[0]
    operator = 0.5j * findiff.Diff(0, dx) ** 2
    u0 = np.exp(-(x**2))
    bc = findiff.BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = 0
    options = {"rtol": 1e-9, "atol": 1e-11}
    real_start = findiff.TimeDependentPDE(operator, u0, bc, [0, 1]).solve(
        method, **options
    )
    complex_start = findiff.TimeDependentPDE(
        operator, u0.astype(complex), bc, [0, 1]
    ).solve(method, **options)
    assert np.iscomplexobj(real_start)
    np.testing.assert_allclose(real_start, complex_start, atol=1e-6)
    # the Schroedinger equation keeps the norm
    assert np.sum(np.abs(real_start) ** 2) == pytest.approx(np.sum(u0**2), rel=1e-4)


@pytest.mark.parametrize("periodic", [False, True])
def test_weno_of_an_array_of_zeros(periodic):
    h = 0.01
    np.testing.assert_array_equal(
        findiff.WENO(0, h, periodic=periodic)(np.zeros(8)), np.zeros(8)
    )
    burgers = findiff.WENO(
        0, h, periodic=periodic, flux=lambda u: u**2 / 2, speed=lambda u: u
    )
    np.testing.assert_array_equal(burgers(np.zeros(8)), np.zeros(8))


@pytest.mark.parametrize("size", [1e-200, 1e-30, 1.0, 1e30, 1e200])
def test_weno_does_not_depend_on_the_size_of_the_data(size):
    x = np.linspace(0, 1, 41)
    f = np.where(x < 0.5, 1.0, 0.0) + 0.1 * np.sin(7 * x)
    op = findiff.WENO(0, x[1] - x[0])
    expected = size * op(f)
    np.testing.assert_allclose(
        op(size * f), expected, rtol=1e-8, atol=1e-8 * np.max(np.abs(expected))
    )


def test_callback_stops_with_a_numpy_false():
    nx = 21
    x = np.linspace(0, 1, nx)
    bc = findiff.BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = 0
    pde = findiff.TimeDependentPDE(
        0.1 * findiff.Diff(0, x[1] - x[0]) ** 2,
        np.sin(np.pi * x),
        bc,
        np.linspace(0, 5, 501),
    )
    steps = {}
    for convert in (bool, lambda flag: flag):
        seen = []

        def keep_going(step, t, u, seen=seen, convert=convert):
            seen.append(step)
            return convert(np.abs(u).max() > 0.8)

        pde.solve(callback=keep_going)
        steps[convert] = len(seen)
    first, second = steps.values()
    assert first == second < 500


def test_mehrstellen_laplacian_refuses_another_accuracy_order():
    laplacian = findiff.MehrstellenLaplacian(h=[0.1, 0.1])
    with pytest.raises(NotImplementedError, match="fixed stencil"):
        laplacian.set_accuracy(4)
    with pytest.raises(NotImplementedError, match="fixed stencil"):
        (laplacian + findiff.Diff(0, 0.1)).set_accuracy(4)
    assert np.count_nonzero(laplacian.matrix((9, 9)).toarray()[40]) == 9


def test_div_grad_with_complex_coefficient_at_the_midpoints():
    n, h = 11, 0.1
    u = (np.arange(n) * h) ** 2
    a = 1 + 2j
    at_midpoints = findiff.DivGrad([a * np.ones(n - 1)], h=h)
    assert at_midpoints(u)[3] == pytest.approx(2 * a)
    assert at_midpoints.matrix((n,)).toarray()[3, 3] == pytest.approx(-200 * a)
    # integer coefficients are still converted
    assert findiff.DivGrad([np.ones(n - 1, dtype=int)], h=h)(u)[3] == pytest.approx(2)


def test_sums_of_strings_use_the_symbols_with_their_assumptions():
    sympy = pytest.importorskip("sympy")
    from findiff.calculus import euler_maclaurin, indefinite_sum

    k, n = sympy.symbols("k n", positive=True)
    assert sympy.simplify(indefinite_sum("k**2", k) - indefinite_sum(k**2, k)) == 0
    assert (
        sympy.simplify(
            euler_maclaurin("1/k", k, 1, n, terms=1)
            - euler_maclaurin(1 / k, k, 1, n, terms=1)
        )
        == 0
    )
    j = sympy.Symbol("j", integer=True)
    assert sympy.simplify(indefinite_sum("j", j) - j * (j - 1) / 2) == 0


@pytest.mark.parametrize("periodic", [False, True])
def test_compact_scheme_of_another_derivative_on_a_uniform_grid(periodic):
    scheme = findiff.CompactScheme(2, {-1: 0.1, 0: 1, 1: 0.1}, [-1, 0, 1])
    n = 64
    if periodic:
        x = np.arange(n) * 2 * np.pi / n
        f, df = np.sin(3 * x), 3 * np.cos(3 * x)
    else:
        x = np.linspace(0, 1, n)
        f, df = np.sin(3 * x), 3 * np.cos(3 * x)
    first = findiff.Diff(0, x[1] - x[0], scheme=scheme, periodic=periodic)
    # the scheme of the same family for the first derivative, of order 4
    assert np.max(np.abs(first(f) - df)) < 2e-4
    np.testing.assert_allclose(
        first.matrix(x.shape).toarray() @ f, first(f), rtol=1e-9, atol=1e-9
    )


def _robin_problem(nx, ny, alpha_of):
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    hx, hy = x[1] - x[0], y[1] - y[0]
    X, _ = np.meshgrid(x, y, indexing="ij")
    bc = findiff.BoundaryConditions(X.shape)
    bc[:, 0] = alpha_of(x, X), findiff.Diff(1, hy), 1.0, 1 + x
    bc[0, :] = 0
    bc[-1, :] = 1
    bc[:, -1] = X
    return findiff.PDE(findiff.Laplacian(h=[hx, hy]), np.zeros_like(X), bc).solve()


@pytest.mark.parametrize("shape", [(21, 21), (21, 22), (15, 9)])
def test_robin_coefficient_with_the_shape_of_the_selected_points(shape):
    on_grid = _robin_problem(*shape, lambda x, X: 1 + 5 * X)
    on_edge = _robin_problem(*shape, lambda x, X: 1 + 5 * x)
    np.testing.assert_allclose(on_edge, on_grid, rtol=1e-10, atol=1e-10)


def test_robin_coefficients_of_both_kinds_as_arrays():
    n = 17
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    solutions = []
    for alpha, beta in (
        (1 + X, 2 - X),
        (1 + x, 2 - x),
        ((1 + x).tolist(), 2 - x),
    ):
        bc = findiff.BoundaryConditions(X.shape)
        bc.set_boundary(0)
        bc[1:-1, 0] = (
            alpha[1:-1] if np.ndim(alpha) == 1 else alpha,
            findiff.Diff(1, h),
            beta[1:-1] if np.ndim(beta) == 1 else beta,
            1.0,
        )
        solutions.append(
            findiff.PDE(findiff.Laplacian(h=[h, h]), np.ones_like(X), bc).solve()
        )
    np.testing.assert_allclose(solutions[1], solutions[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(solutions[2], solutions[0], rtol=1e-10, atol=1e-10)


def test_four_boundary_values_as_a_tuple_are_not_a_robin_condition():
    bc = findiff.BoundaryConditions((4, 4))
    with pytest.raises(ValueError, match="Pass several boundary values as an array"):
        bc[0, :] = (1.0, 2.0, 3.0, 4.0)


def test_time_dependent_values_along_edges_that_share_corners():
    nx, ny = 11, 13
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    def g(t):
        return np.sin(t) * X + np.cos(t) * Y

    operator = findiff.Diff(0, x[1] - x[0]) ** 2 + findiff.Diff(1, y[1] - y[0]) ** 2
    t = np.linspace(0, 0.1, 11)

    on_grid = findiff.BoundaryConditions((nx, ny))
    on_grid[0, :] = g
    on_grid[-1, :] = g
    on_grid[:, 0] = g
    on_grid[:, -1] = g
    reference = findiff.TimeDependentPDE(operator, g(0.0), on_grid, t).solve(
        "crank-nicolson"
    )

    on_edges = findiff.BoundaryConditions((nx, ny))
    on_edges[0, :] = lambda t: g(t)[0, :]
    on_edges[-1, :] = lambda t: g(t)[-1, :]
    on_edges[:, 0] = lambda t: g(t)[:, 0]
    on_edges[:, -1] = lambda t: g(t)[:, -1]
    u = findiff.TimeDependentPDE(operator, g(0.0), on_edges, t).solve("crank-nicolson")
    np.testing.assert_allclose(u, reference, rtol=1e-12, atol=1e-12)


def _poisson_error(pde, exact):
    return np.max(np.abs(pde.solve() - exact))


def test_pde_follows_changes_of_its_operator():
    n = 21
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    exact = np.sin(3 * x)
    bc = findiff.BoundaryConditions((n,))
    bc[0] = exact[0]
    bc[-1] = exact[-1]
    operator = findiff.Diff(0, h) ** 2
    pde = findiff.PDE(operator, -9 * exact, bc)
    second = _poisson_error(pde, exact)
    assert pde._L is not None
    cached = pde._L
    pde.solve()
    assert pde._L is cached  # the matrix is still built only once
    operator.set_accuracy(4)
    fourth = _poisson_error(pde, exact)
    assert fourth < second / 20
    assert fourth == pytest.approx(
        _poisson_error(findiff.PDE(operator, -9 * exact, bc), exact), rel=1e-6
    )
    # another operator
    other = findiff.Diff(0, h) ** 2 - 100
    pde.lhs = other
    np.testing.assert_allclose(
        pde.solve(), findiff.PDE(other, -9 * exact, bc).solve(), atol=1e-12
    )


def test_pde_follows_changes_of_the_grid_shape():
    def problem(shape):
        x, y = np.indices(shape, dtype=float)
        exact = x**2 + 3 * y**2
        bc = findiff.BoundaryConditions(shape)
        for edge in (0, -1):
            bc[edge, :] = exact
            bc[:, edge] = exact
        return bc, exact

    laplacian = findiff.Diff(0, 1.0) ** 2 + findiff.Diff(1, 1.0) ** 2
    bc, exact = problem((7, 9))
    pde = findiff.PDE(laplacian, 8, bc)
    np.testing.assert_allclose(pde.solve(), exact, atol=1e-12)
    # The number of points is unchanged, but the neighbours are different.
    pde.bcs, exact = problem((9, 7))
    np.testing.assert_allclose(pde.solve(), exact, atol=1e-12)


def test_adjoint_follows_the_accuracy_order_of_the_operator():
    d = findiff.Diff(0, 0.1)
    w = np.random.default_rng(0).standard_normal(9)
    adjoint = d.adjoint()
    linear_operator = d.aslinearoperator((9,))
    adjoint(w)
    linear_operator.rmatvec(w)
    d.set_accuracy(4)
    transpose = d.matrix((9,)).T
    np.testing.assert_allclose(adjoint(w), transpose @ w, atol=1e-12)
    np.testing.assert_allclose(linear_operator.rmatvec(w), transpose @ w, atol=1e-12)


@pytest.mark.parametrize("size", [1.0, 1e-12, 1e-20, 1e12])
def test_bicgstab_does_not_depend_on_the_size_of_the_right_hand_side(size):
    n = 30
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    bc = findiff.BoundaryConditions((n, n))
    bc.set_boundary(0)
    f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    laplacian = findiff.Laplacian(h=[h, h])
    reference = findiff.PDE(laplacian, f, bc).solve()
    seen = []
    u = findiff.PDE(laplacian, size * f, bc).solve(
        "bicgstab", preconditioner="ilu", rtol=1e-10, callback=seen.append
    )
    np.testing.assert_allclose(u, size * reference, rtol=1e-6, atol=1e-7 * size)
    # the callback sees the iterates of the problem as it was posed
    if seen:
        assert np.max(np.abs(seen[-1])) == pytest.approx(
            size * np.max(np.abs(reference)), rel=1e-3
        )
    # an initial guess and an absolute tolerance refer to that problem, too
    again = findiff.PDE(laplacian, size * f, bc).solve(
        "bicgstab", rtol=1e-10, atol=1e-12 * size, x0=0.9 * size * reference
    )
    np.testing.assert_allclose(again, size * reference, rtol=1e-6, atol=1e-7 * size)


@pytest.mark.parametrize("shape", [(4, 17), (17, 4), (4, 4), (4,), (4, 4, 5)])
def test_fft_solver_with_two_inner_points_along_an_axis(shape):
    spacings = [1.0 / (n - 1) for n in shape]
    rng = np.random.default_rng(3)
    f = rng.standard_normal(shape)
    bc = findiff.BoundaryConditions(shape)
    bc.set_boundary(0)
    laplacian = findiff.Laplacian(h=spacings)
    pde = findiff.PDE(laplacian, f, bc)
    np.testing.assert_allclose(pde.solve("fft"), pde.solve(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["neumann", "robin"])
def test_fft_preconditioner_with_other_conditions_than_dirichlet(kind):
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    bc = findiff.BoundaryConditions(X.shape)
    bc.set_boundary(0)
    if kind == "neumann":
        bc[-1, 1:-1] = findiff.Diff(0, h), 0
    else:
        bc[-1, 1:-1] = 1.0, findiff.Diff(0, h), 1.0, 0
    pde = findiff.PDE(findiff.Laplacian(h=[h, h]), np.sin(3 * X) * np.cos(2 * Y), bc)
    u = pde.solve("gmres", preconditioner="fft", rtol=1e-11)
    np.testing.assert_allclose(u, pde.solve(), atol=1e-7)
    # the solver itself still needs Dirichlet conditions
    with pytest.raises(ValueError, match="not all of Dirichlet type"):
        pde.solve("fft")


def test_fft_preconditioner_does_not_recommend_itself():
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    bc = findiff.BoundaryConditions((33, 33))
    bc.set_boundary(0)
    bc[14:18, 14:18] = 0
    pde = findiff.PDE(findiff.Laplacian(h=[h, h]), np.ones((33, 33)), bc)
    with pytest.raises(ValueError, match="Use another preconditioner"):
        pde.solve("gmres", preconditioner="fft")


@pytest.mark.parametrize(
    "solver, options",
    [
        ("multigrid", {}),
        ("gmres", {"preconditioner": "multigrid"}),
        ("bicgstab", {"preconditioner": "multigrid"}),
    ],
)
@pytest.mark.parametrize("acc", [2, 4])
def test_pin_with_multigrid(solver, options, acc):
    n = 33
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.cos(np.pi * X) * np.cos(2 * np.pi * Y)
    bc = findiff.BoundaryConditions(X.shape)
    bc[0, :] = findiff.Diff(0, h), 0
    bc[-1, :] = findiff.Diff(0, h), 0
    bc[1:-1, 0] = findiff.Diff(1, h), 0
    bc[1:-1, -1] = findiff.Diff(1, h), 0
    laplacian = findiff.Laplacian(h=[h, h], acc=acc)
    pde = findiff.PDE(laplacian, -5 * np.pi**2 * exact, bc)
    pin = ((16, 16), exact[16, 16])
    reference = pde.solve(pin=pin)
    u = pde.solve(solver, pin=pin, rtol=1e-10, **options)
    np.testing.assert_allclose(u, reference, atol=1e-6)


def test_embedded_domain_with_complex_right_hand_side_and_boundary_values():
    x = np.linspace(-1.2, 1.2, 33)
    X, _ = np.meshgrid(x, x, indexing="ij")

    def level(X, Y):
        return X**2 + Y**2 - 1

    disk = findiff.EmbeddedDomain([x, x], level, boundary=0.0)
    operator = disk.laplacian() + (20 + 5j)
    f = np.exp(3j * X)
    u = disk.solve(operator, f)
    rhs = np.where(disk.inside, f - disk.boundary_terms(operator), 0)
    reference = findiff.PDE(operator, rhs, disk.boundary_conditions()).solve()
    np.testing.assert_allclose(u[disk.inside], reference[disk.inside], atol=1e-12)
    assert np.max(np.abs(u[disk.inside].imag)) > 1e-3
    # a complex number as right-hand side
    constant = disk.solve(operator, 1j)
    np.testing.assert_allclose(
        constant[disk.inside], 1j * disk.solve(operator, 1.0)[disk.inside], atol=1e-12
    )
    # complex boundary values: u = 2j solves the Laplace equation
    complex_disk = findiff.EmbeddedDomain([x, x], level, boundary=2j)
    harmonic = complex_disk.solve(complex_disk.laplacian(), 0.0)
    np.testing.assert_allclose(harmonic[complex_disk.inside], 2j, atol=1e-10)


def _cell_error(n, acc, left):
    def exact(s):
        return np.sin(2 * s + 0.3) + s

    def slope(s):
        return 2 * np.cos(2 * s + 0.3) + 1

    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    faces = np.arange(n + 1) * h
    bc = findiff.CellBoundaryConditions(n)
    if left == "dirichlet":
        bc.dirichlet(0, 0, exact(0.0))
    else:
        bc.neumann(0, 0, slope(0.0))
    bc.dirichlet(0, -1, exact(1.0))
    operator = findiff.DivGrad([1 + faces**2], h=h, location="cells", acc=acc)
    f = 2 * x * slope(x) - (1 + x**2) * 4 * np.sin(2 * x + 0.3)
    return np.max(np.abs(findiff.PDE(operator, f, bc).solve() - exact(x)))


@pytest.mark.parametrize("left", ["dirichlet", "neumann"])
@pytest.mark.parametrize("acc", [2, 4, 6])
def test_cells_keep_the_order_with_a_curved_coefficient(acc, left):
    coarse, fine = _cell_error(20, acc, left), _cell_error(40, acc, left)
    assert np.log2(coarse / fine) > acc - 0.3


def test_upwind_derivative_with_velocity_array_on_cells():
    n = 20
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    u = np.sin(x)
    results = []
    for velocity in (1.0, np.ones(n)):
        bc = findiff.CellBoundaryConditions(n)
        bc.dirichlet(0, 0, 0.0)
        bc.dirichlet(0, -1, np.sin(1.0))
        results.append(bc.apply(findiff.Diff(0, h, upwind=velocity, acc=1), u))
    np.testing.assert_allclose(results[1], results[0], atol=1e-13)


@pytest.mark.parametrize("second_order", [False, True])
def test_crank_nicolson_is_of_second_order_with_neumann_and_robin(second_order):
    nx = 41
    x = np.linspace(0, 1, nx)
    d1 = findiff.Diff(0, x[1] - x[0])
    u0 = np.ones(nx)  # does not fulfil the Robin condition
    options = {"v0": np.zeros(nx)} if second_order else {}

    def conditions():
        bc = findiff.BoundaryConditions((nx,))
        bc[0] = d1, 0.0
        bc[-1] = 2.0, d1, 1.0, 0.0
        return bc

    reference = findiff.TimeDependentPDE(
        d1**2, u0, conditions(), [0, 0.1], **options
    ).solve("Radau", rtol=1e-11, atol=1e-13)
    errors = [
        np.max(
            np.abs(
                findiff.TimeDependentPDE(
                    d1**2, u0, conditions(), np.linspace(0, 0.1, steps + 1), **options
                ).solve("crank-nicolson")
                - reference
            )
        )
        for steps in (100, 200)
    ]
    assert np.log2(errors[0] / errors[1]) > 1.8


def test_verlet_with_a_filter_that_works_in_place():
    n = 100
    x = np.linspace(0, 1, n, endpoint=False)
    operator = findiff.Diff(0, x[1] - x[0], periodic=True) ** 2
    u0 = np.sin(2 * np.pi * x) + 0.2 * np.sin(40 * np.pi * x)
    smooth = findiff.Filter(0, kind="shapiro", acc=2, strength=0.5, periodic=True)

    def in_place(u):
        u[...] = smooth(u)
        return u

    t = np.linspace(0, 0.025, 11)
    results = [
        findiff.TimeDependentPDE(operator, u0, None, t, v0=0 * x).solve(
            "verlet", filter=filter
        )
        for filter in (smooth, in_place)
    ]
    np.testing.assert_allclose(results[1], results[0], rtol=1e-13, atol=1e-13)


def test_defect_correction_refuses_parts_with_a_fixed_accuracy_order():
    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    bc = findiff.BoundaryConditions((n,))
    bc[0] = 0
    bc[-1] = 0
    f = np.ones(n)
    # the coefficient inside DivGrad stays of order 2, so there is no gain
    for operator in (
        findiff.DivGrad(1 + x**2, h=h),
        findiff.DivGrad(1 + x**2, h=h) + findiff.Diff(0, h),
    ):
        with pytest.raises(ValueError, match="fixed accuracy order"):
            findiff.PDE(operator, f, bc).solve(correct=4)
    # operators of plain derivatives are corrected as before
    exact = np.sin(np.pi * x)
    plain = (1 + x**2) * findiff.Diff(0, h) ** 2 + 2 * x * findiff.Diff(0, h)
    rhs = -(np.pi**2) * (1 + x**2) * exact + 2 * x * np.pi * np.cos(np.pi * x)
    second = np.max(np.abs(findiff.PDE(plain, rhs, bc).solve() - exact))
    fourth = np.max(np.abs(findiff.PDE(plain, rhs, bc).solve(correct=4) - exact))
    assert fourth < second / 50


class _ValueOfTheNeighbor:
    """A condition on the value at the next point inside the grid, whose
    row does not contain the boundary point itself."""

    def __init__(self, step):
        self.step = step

    def matrix(self, shape):
        from scipy import sparse

        size = int(np.prod(shape))
        return sparse.eye(size, k=self.step, format="csr")


def test_fft_preconditioner_needs_the_boundary_point_in_its_condition():
    x = np.linspace(0, 1, 17)
    h = x[1] - x[0]
    bc = findiff.BoundaryConditions((17, 17))
    bc.set_boundary(0)
    bc[-1, 1:-1] = _ValueOfTheNeighbor(-17), 0.0
    pde = findiff.PDE(findiff.Laplacian(h=[h, h]), np.ones((17, 17)), bc)
    with pytest.raises(ValueError, match="value at their own point"):
        pde.solve("gmres", preconditioner="fft")


def test_implicit_method_with_a_condition_that_does_not_fix_the_boundary_point():
    nx = 21
    x = np.linspace(0, 1, nx)
    bc = findiff.BoundaryConditions((nx,))
    bc[0] = 0
    bc[-1] = _ValueOfTheNeighbor(-1), 0.0  # u = 0 at the last point but one
    u = findiff.TimeDependentPDE(
        findiff.Diff(0, x[1] - x[0]) ** 2,
        np.sin(np.pi * x),
        bc,
        np.linspace(0, 0.01, 11),
    ).solve("backward-euler")
    assert np.all(np.isfinite(u))
    assert abs(u[-2]) < 1e-12
