"""Properties that must hold for every operator, whatever its settings.

The cases are drawn at random from a fixed seed, so the tests are
deterministic but cover combinations nobody would write down by hand.
"""

import math

import numpy as np
import pytest

from findiff import PDE, BoundaryConditions, Diff, Identity, coefficients

SEEDS = range(40)


def random_shape(rng, ndim, min_points):
    return tuple(int(n) for n in rng.integers(min_points, min_points + 6, size=ndim))


def minimal_points(order, acc):
    stencils = coefficients(order, acc)
    return len(stencils["center"]["offsets"]) // 2 + max(stencils["forward"]["offsets"])


def random_diff(rng, ndim, shape=None):
    """Returns a random partial derivative together with a shape it fits on."""
    axis = int(rng.integers(ndim))
    order = int(rng.integers(1, 5))
    acc = int(rng.choice([2, 4, 6]))
    kind = rng.choice(["uniform", "centered", "periodic", "nonuniform", "compact"])
    min_points = max(minimal_points(order, acc), order + acc, 9)
    if shape is None:
        shape = random_shape(rng, ndim, min_points)
    n = shape[axis]
    h = float(rng.uniform(0.05, 0.5))
    if kind == "uniform":
        d = Diff(axis, h, acc=acc)
    elif kind == "centered":
        d = Diff(axis, h, acc=acc, boundary="centered")
    elif kind == "periodic":
        d = Diff(axis, h, acc=acc, periodic=True)
    elif kind == "nonuniform":
        d = Diff(axis, np.cumsum(rng.uniform(0.5, 1.5, size=n)) * h, acc=acc)
    else:
        order = min(order, 2)
        d = Diff(axis, h, acc=4, compact=3, periodic=bool(rng.integers(2)))
    return d**order, shape, kind


def scale_of(result):
    return max(1.0, float(np.abs(result).max()))


@pytest.mark.parametrize("seed", SEEDS)
def test_matrix_agrees_with_applying_the_operator(seed):
    rng = np.random.default_rng(seed)
    ndim = int(rng.integers(1, 4))
    d, shape, kind = random_diff(rng, ndim)
    f = rng.standard_normal(shape)

    applied = d(f)
    by_matrix = (d.matrix(shape) @ f.reshape(-1)).reshape(shape)

    np.testing.assert_allclose(
        by_matrix, applied, atol=1e-9 * scale_of(applied), rtol=1e-9
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_operators_are_linear_and_do_not_modify_their_input(seed):
    rng = np.random.default_rng(seed)
    d, shape, kind = random_diff(rng, int(rng.integers(1, 4)))
    f, g = rng.standard_normal(shape), rng.standard_normal(shape)
    a, b = rng.standard_normal(2)
    f_before = f.copy()

    combined = d(a * f + b * g)
    separate = a * d(f) + b * d(g)

    np.testing.assert_array_equal(f, f_before)
    np.testing.assert_allclose(
        combined, separate, atol=1e-9 * scale_of(separate), rtol=1e-9
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_complex_arrays_are_differentiated_componentwise(seed):
    rng = np.random.default_rng(seed)
    d, shape, kind = random_diff(rng, int(rng.integers(1, 3)))
    f, g = rng.standard_normal(shape), rng.standard_normal(shape)

    result = d(f + 1j * g)

    expected = d(f) + 1j * d(g)
    np.testing.assert_allclose(
        result, expected, atol=1e-9 * scale_of(expected), rtol=1e-9
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_derivative_of_a_constant_vanishes(seed):
    rng = np.random.default_rng(seed)
    d, shape, kind = random_diff(rng, int(rng.integers(1, 4)))
    c = float(rng.uniform(1, 10))

    result = d(np.full(shape, c))
    row_sums = np.asarray(d.matrix(shape).sum(axis=1)).ravel()

    scale = np.abs(d.matrix(shape)).max()
    np.testing.assert_allclose(result, 0, atol=1e-9 * scale * c)
    np.testing.assert_allclose(row_sums, 0, atol=1e-9 * scale)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("acc", [2, 4, 6, 8])
@pytest.mark.parametrize("grid", ["uniform", "nonuniform"])
def test_polynomials_are_differentiated_exactly_at_every_point(order, acc, grid):
    """A scheme of accuracy order p is exact for polynomials of degree
    order + p - 1, also at and next to the boundary."""
    rng = np.random.default_rng(1000 * order + acc)
    n = max(minimal_points(order, acc), order + acc) + 4
    if grid == "uniform":
        x = np.linspace(-1, 1, n)
        d = Diff(0, x[1] - x[0], acc=acc) ** order
    else:
        x = np.sort(rng.uniform(-1, 1, size=n))
        x = x + np.linspace(0, 0.5, n)  # keep the points apart
        d = Diff(0, x, acc=acc) ** order
    degree = order + acc - 1
    poly = np.polynomial.Polynomial(rng.uniform(-1, 1, size=degree + 1))

    result = d(poly(x))

    expected = poly.deriv(order)(x)
    h_min = np.diff(x).min()
    atol = 1e-13 * math.factorial(degree) / h_min**order
    np.testing.assert_allclose(result, expected, atol=atol)
    np.testing.assert_allclose(d.matrix(x.shape) @ poly(x), expected, atol=atol)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize(
    "kwargs", [{}, {"periodic": True}], ids=["one-sided", "periodic"]
)
def test_error_decreases_with_the_requested_order(order, acc, kwargs):
    """Halving the grid spacing must reduce the maximum error, including the
    points at the boundary, by about 2**acc."""
    errors = []
    for n in (32, 64):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        f = np.sin(x)
        exact = [np.cos(x), -np.sin(x), -np.cos(x)][order - 1]
        d = Diff(0, x[1] - x[0], acc=acc, **kwargs) ** order
        errors.append(np.abs(d(f) - exact).max())

    observed = np.log2(errors[0] / errors[1])

    assert observed > acc - 0.7, (errors, observed)


@pytest.mark.parametrize("seed", SEEDS)
def test_partial_derivatives_along_different_axes_commute(seed):
    rng = np.random.default_rng(seed)
    shape = random_shape(rng, 3, 12)
    a, b = rng.choice(3, size=2, replace=False)
    acc_a, acc_b = (int(v) for v in rng.choice([2, 4, 6], size=2))
    d_a = Diff(int(a), float(rng.uniform(0.1, 0.5)), acc=acc_a) ** int(
        rng.integers(1, 3)
    )
    d_b = Diff(int(b), float(rng.uniform(0.1, 0.5)), acc=acc_b) ** int(
        rng.integers(1, 3)
    )
    f = rng.standard_normal(shape)

    ab, ba = (d_a * d_b)(f), (d_b * d_a)(f)

    np.testing.assert_allclose(ab, ba, atol=1e-9 * scale_of(ab), rtol=1e-9)
    np.testing.assert_allclose(ab, d_a(d_b(f)), atol=1e-9 * scale_of(ab), rtol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_periodic_operators_commute_with_shifts(seed):
    rng = np.random.default_rng(seed)
    shape = random_shape(rng, 2, 12)
    axis = int(rng.integers(2))
    d = Diff(axis, 0.1, acc=int(rng.choice([2, 4, 6])), periodic=True) ** int(
        rng.integers(1, 4)
    )
    f = rng.standard_normal(shape)
    shift = int(rng.integers(1, shape[axis]))

    shifted_first = d(np.roll(f, shift, axis=axis))
    shifted_last = np.roll(d(f), shift, axis=axis)

    np.testing.assert_allclose(
        shifted_first, shifted_last, atol=1e-9 * scale_of(shifted_last)
    )
    # Summation by parts on a periodic grid: the derivative has zero mean.
    np.testing.assert_allclose(
        d(f).sum(axis=axis), 0, atol=1e-8 * scale_of(shifted_last)
    )


def random_expression(rng, shape, depth=0):
    """Builds a random operator expression together with a reference
    implementation that only uses the elementary derivatives."""
    kind = rng.choice(
        ["diff", "sum", "product", "scaled", "field", "negated", "shifted"]
    )
    if depth >= 3 or kind == "diff":
        d, _, _ = random_diff(rng, len(shape), shape)
        return d, d
    left, left_ref = random_expression(rng, shape, depth + 1)
    if kind == "sum":
        right, right_ref = random_expression(rng, shape, depth + 1)
        return left + right, lambda f: left_ref(f) + right_ref(f)
    if kind == "product":
        right, right_ref = random_expression(rng, shape, depth + 1)
        return left * right, lambda f: left_ref(right_ref(f))
    if kind == "scaled":
        c = rng.choice([np.float64(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)), 3])
        return c * left, lambda f: c * left_ref(f)
    if kind == "field":
        coef = rng.uniform(0.5, 1.5, size=shape)
        return coef * left, lambda f: coef * left_ref(f)
    if kind == "negated":
        return -left, lambda f: -left_ref(f)
    c = float(rng.uniform(-2, 2))
    return left - c * Identity(), lambda f: left_ref(f) - c * f


@pytest.mark.parametrize("seed", SEEDS)
def test_expressions_agree_with_their_parts_and_their_matrix(seed):
    rng = np.random.default_rng(seed)
    shape = random_shape(rng, int(rng.integers(1, 3)), 14)
    expr, reference = random_expression(rng, shape)
    f = rng.standard_normal(shape)

    expected = reference(f)
    scale = scale_of(expected)

    np.testing.assert_allclose(expr(f), expected, atol=1e-8 * scale, rtol=1e-8)
    np.testing.assert_allclose(
        (expr.matrix(shape) @ f.reshape(-1)).reshape(shape),
        expected,
        atol=1e-8 * scale,
        rtol=1e-8,
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_pde_solution_satisfies_equation_and_boundary_conditions(seed):
    rng = np.random.default_rng(seed)
    ndim = int(rng.integers(1, 3))
    acc = int(rng.choice([2, 4]))
    shape = random_shape(rng, ndim, 12)
    spacings = rng.uniform(0.05, 0.2, size=ndim)
    L = sum(Diff(k, float(spacings[k]), acc=acc) ** 2 for k in range(ndim))
    L = L - float(rng.uniform(0.5, 2)) * Identity()  # keeps the problem well-posed
    rhs = rng.standard_normal(shape)

    bc = BoundaryConditions(shape)
    for axis in range(ndim):
        for end in (0, -1):
            key = [slice(None)] * ndim
            key[axis] = end
            key = tuple(key)
            face_shape = np.empty(shape)[key].shape
            values = rng.standard_normal(face_shape)
            kind = (
                rng.choice(["dirichlet", "neumann", "robin"])
                if end == -1
                else "dirichlet"
            )
            d_n = Diff(axis, float(spacings[axis]), acc=acc)
            if kind == "dirichlet":
                bc[key] = values
            elif kind == "neumann":
                bc[key] = d_n, values
            else:
                bc[key] = 1.0, d_n, 0.5, values

    u = PDE(L, rhs, bc).solve()

    rows = np.unique(bc.row_inds())
    interior = np.setdiff1d(np.arange(u.size), rows)
    residual = L.matrix(shape) @ u.reshape(-1) - rhs.reshape(-1)
    bc_residual = bc.lhs.tocsr() @ u.reshape(-1) - bc.rhs.toarray().ravel()
    scale = np.abs(L.matrix(shape)).max() * scale_of(u)
    np.testing.assert_allclose(residual[interior], 0, atol=1e-9 * scale)
    np.testing.assert_allclose(bc_residual[rows], 0, atol=1e-9 * scale)
