import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from findiff import PDE, BoundaryConditions, Diff, Identity
from findiff.operators import Add, FieldOperator, Mul, ScalarOperator


def test_applying_identity():

    f = np.array([1, 2, 3])
    identity = Identity()

    assert np.array_equal(identity(f), f)


def test_add_identities():

    f = np.array([1, 2, 3])
    identity = Identity()

    assert np.array_equal((identity + identity + identity)(f), 3 * f)


def test_add_scalar_to_identity():

    f = np.array([1, 2, 3])
    identity = Identity()

    Ip1 = identity + 2

    assert isinstance(Ip1, Add)
    assert isinstance(Ip1.left, Identity)
    assert isinstance(Ip1.right, FieldOperator)
    assert np.array_equal(Ip1(f), 3 * f)

    Ip1 = 2 + identity

    assert isinstance(Ip1, Add)
    assert isinstance(Ip1.left, Identity)
    assert isinstance(Ip1.right, FieldOperator)
    assert np.array_equal(Ip1(f), 3 * f)


def test_add_scalars():

    f = np.array([1, 2, 3])
    S = FieldOperator(2)

    assert np.array_equal((S + S)(f), 4 * f)


def test_sub_scalars():

    f = np.array([1, 2, 3])
    S = FieldOperator(2)

    actual = (S - 2 * S)(f)
    expected = -2 * f
    np.testing.assert_array_almost_equal(actual, expected)


def test_multiply_scalars():

    f = np.array([1, 2, 3])
    S = FieldOperator(3)

    assert np.array_equal((S * S)(f), 9 * f)


def test_multiply_scalar_with_number():

    f = np.array([1, 2, 3])
    S = FieldOperator(3)

    assert np.array_equal((S * 2)(f), 6 * f)
    assert np.array_equal((2 * S)(f), 6 * f)


def test_multiply_scalar_with_field():

    f = np.array([1, 2, 3])
    g = np.array([-1, 1, -1])
    S = FieldOperator(3)

    assert np.array_equal((S * g)(f), [-3, 6, -9])
    assert np.array_equal((g * S)(f), [-3, 6, -9])


def test_mix_addition_and_multiplication():
    f = np.array([1, 2, 3])
    S2 = FieldOperator(2)
    S3 = FieldOperator(3)

    assert np.array_equal((S2 + S3 * 4)(f), 2 * f + 3 * 4 * f)


def test_simple_derivatives():

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]
    f = x**3

    d_dx = Diff(0, dx)

    actual = d_dx(f)
    np.testing.assert_array_almost_equal(actual, 3 * x**2, decimal=3)

    actual = d_dx(f, acc=4)
    np.testing.assert_array_almost_equal(actual, 3 * x**2)

    d_dx = Diff(0, dx)

    actual = d_dx(f, acc=4)
    np.testing.assert_array_almost_equal(actual, 3 * x**2)

    d2_dx2 = Diff(0, dx) ** 2

    actual = d2_dx2(f, acc=4)
    np.testing.assert_array_almost_equal(actual, 6 * x)


def test_pow_diff():

    d = Diff(0)
    assert d.order == 1

    d2 = d**2

    assert d2.order == 2
    assert d.order == 1


def test_chained_derivatives():

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]
    f = x**3

    d_dx = Diff(0, dx)

    d2_dx2 = d_dx * d_dx
    actual = d2_dx2(f, acc=4)
    np.testing.assert_array_almost_equal(actual, 6 * x)


def test_set_grid_lazily():

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]
    f = x**3

    # no grid defined here:
    d_dx = Diff(0)

    diff_op = d_dx * d_dx + d_dx

    # now set grid for complete differential operator
    diff_op.set_grid({0: dx})

    actual = diff_op(f, acc=4)
    np.testing.assert_array_almost_equal(actual, 6 * x + 3 * x**2)


def test_harmonic():

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]
    f = x**3

    T = -0.5 * Diff(0, dx) ** 2
    V = 0.5 * x**2
    H = T + V

    actual = H(f, acc=4)
    Tf = T(f, acc=4)
    Vf = FieldOperator(V)(f)
    np.testing.assert_array_almost_equal(Tf, -3 * x)
    np.testing.assert_array_almost_equal(Vf, 0.5 * x**2 * f)
    np.testing.assert_array_almost_equal(actual, -3 * x + 0.5 * x**2 * f)


def test_partial_diff():
    nx = 100
    x = np.linspace(0, np.pi, nx)
    u = np.sin(x)
    ux_ex = np.cos(x)
    dx = x[1] - x[0]
    fd = Diff(0, dx, acc=4)

    ux = fd(u)

    assert_array_almost_equal(ux, ux_ex, decimal=5)

    ny = 80
    y = np.linspace(0, np.pi, ny)
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    u = np.sin(X) * np.sin(Y)
    uxy_ex = np.cos(X) * np.cos(Y)

    # mixed partial derivative d2_dxdy
    fd = Diff(0, dx) * Diff(1, dy)

    uxy = fd(u, acc=4)

    assert_array_almost_equal(uxy, uxy_ex, decimal=5)


def test_matrix_1d():

    x = np.linspace(0, 6, 7)
    d2_dx2 = Diff(0, x[1] - x[0]) ** 2
    u = x**2

    mat = d2_dx2.matrix(u.shape)

    np.testing.assert_array_almost_equal(2 * np.ones_like(x), mat.dot(u.reshape(-1)))


def test_matrix_2d():
    thr = np.get_printoptions()["threshold"]
    lw = np.get_printoptions()["linewidth"]
    np.set_printoptions(threshold=np.inf)
    np.set_printoptions(linewidth=500)
    x, y = [np.linspace(0, 4, 5)] * 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    laplace = Diff(0, x[1] - x[0]) ** 2 + Diff(0, y[1] - y[0]) ** 2
    # d = FinDiff(1, y[1]-y[0], 2)
    u = X**2 + Y**2

    mat = laplace.matrix(u.shape)

    np.testing.assert_array_almost_equal(
        4 * np.ones_like(X).reshape(-1), mat.dot(u.reshape(-1))
    )

    np.set_printoptions(threshold=thr)
    np.set_printoptions(linewidth=lw)


def test_matrix_2d_mixed():
    x, y = [np.linspace(0, 5, 6), np.linspace(0, 6, 7)]
    X, Y = np.meshgrid(x, y, indexing="ij")
    d2_dxdy = Diff(0, x[1] - x[0]) * Diff(1, y[1] - y[0])
    u = X**2 * Y**2

    mat = d2_dxdy.matrix(u.shape)
    expected = d2_dxdy(u).reshape(-1)

    actual = mat.dot(u.reshape(-1))
    np.testing.assert_array_almost_equal(expected, actual)


def test_matrix_1d_coeffs():
    shape = (11,)
    x = np.linspace(0, 10, 11)
    dx = x[1] - x[0]

    L = x * Diff(0, dx) ** 2

    u = np.random.rand(*shape).reshape(-1)

    actual = L.matrix(shape).dot(u)
    expected = L(u).reshape(-1)
    np.testing.assert_array_almost_equal(expected, actual)


class TestRepr:
    def test_diff_first_order(self):
        d = Diff(0, 0.1)
        assert str(d) == "d/dx"
        assert repr(d) == "d/dx"

    def test_diff_second_order(self):
        d = Diff(0, 0.1) ** 2
        assert str(d) == "d2/dx2"

    def test_diff_third_axis(self):
        d = Diff(3, 0.1)
        assert str(d) == "d/dw"

    def test_diff_high_axis(self):
        d = Diff(8, 0.1)
        assert str(d) == "d/dx8"

    def test_identity_str(self):
        assert str(Identity()) == "I"

    def test_add_str(self):
        d_dx = Diff(0, 0.1)
        d_dy = Diff(1, 0.1)
        op = d_dx + d_dy
        assert str(op) == "d/dx + d/dy"

    def test_mul_str(self):
        d_dx = Diff(0, 0.1)
        d_dy = Diff(1, 0.1)
        op = d_dx * d_dy
        assert str(op) == "d/dx * d/dy"

    def test_scalar_mul_str(self):
        d_dx = Diff(0, 0.1)
        op = 3 * d_dx
        assert str(op) == "3 * d/dx"

    def test_complex_expression_str(self):
        d_dx = Diff(0, 0.1)
        d_dy = Diff(1, 0.1)
        op = d_dx**2 + d_dy**2
        assert str(op) == "d2/dx2 + d2/dy2"

    def test_mul_with_add_parentheses(self):
        d_dx = Diff(0, 0.1)
        d_dy = Diff(1, 0.1)
        op = d_dx * (d_dy + d_dx)
        assert str(op) == "d/dx * (d/dy + d/dx)"


def test_rsub_operator():
    dx = 0.1
    d_dx = Diff(0, dx)
    result = 2 - d_dx
    x = np.linspace(0, 1, 30)
    f = x**2
    val = result(f)
    assert val.shape == f.shape


def test_rsub_scalar_minus_operator():
    x = np.arange(5.0)
    d_dx = Diff(0, 1.0)

    assert_array_almost_equal((3 - d_dx)(x), 3 * x - 1)
    assert_array_almost_equal((d_dx - 3)(x), 1 - 3 * x)


def test_rsub_array_minus_operator():
    x = np.linspace(0, 1, 30)
    dx = x[1] - x[0]
    d_dx = Diff(0, dx)
    g = np.cos(x)
    f = x**2

    assert_array_almost_equal((g - d_dx)(f), g * f - 2 * x)


def test_rsub_matrix():
    shape = (10,)
    d_dx = Diff(0, 0.1)
    expected = 3 * np.eye(10) - d_dx.matrix(shape).toarray()

    assert_array_almost_equal((3 - d_dx).matrix(shape).toarray(), expected)


def test_scalar_operator_invalid_type_raises():
    with pytest.raises(ValueError):
        ScalarOperator("not a number")


def test_scalar_operator_str():
    s = ScalarOperator(3)
    assert str(s) == "3"


def test_mul_str_with_add_as_left():
    d_dx = Diff(0, 0.1)
    d_dy = Diff(1, 0.1)
    d_dz = Diff(2, 0.1)
    op = (d_dx + d_dy) * d_dz
    s = str(op)
    assert s.startswith("(")


def test_eigs_with_sigma():
    n = 20
    dx = 1.0 / (n - 1)
    L = Diff(0, dx) ** 2
    vals, vecs = L.eigs((n,), k=3, which="LM", sigma=0)
    assert len(vals) == 3


def test_eigsh_with_sigma():
    n = 20
    dx = 1.0 / (n - 1)
    L = Diff(0, dx) ** 2
    bc = BoundaryConditions((n,))
    bc[0] = 0
    bc[-1] = 0
    vals, vecs = L.eigsh((n,), k=3, which="LM", sigma=0, bc=bc)
    assert len(vals) == 3
    np.testing.assert_allclose(vals, -(np.pi**2) * np.array([9, 4, 1]), rtol=0.05)


@pytest.mark.parametrize("method", ["eigs", "eigsh"])
def test_shift_invert_finds_the_eigenvalues_closest_to_sigma(method):
    # without `which`, the eigenvalues closest to sigma are returned
    x = np.linspace(0, np.pi, 101)
    dx = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    L = Diff(0, dx) ** 2

    vals, vecs = getattr(L, method)(x.shape, k=3, sigma=-1.5, bc=bc)

    np.testing.assert_allclose(np.sort(np.real(vals)), [-9, -4, -1], rtol=1e-3)
    assert vecs.shape == (101, 3)


def test_default_which_without_sigma_is_unchanged():
    x = np.linspace(0, np.pi, 101)
    dx = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    L = Diff(0, dx) ** 2

    vals, _ = L.eigsh(x.shape, k=2, bc=bc)  # smallest magnitude
    np.testing.assert_allclose(np.sort(vals), [-4, -1], rtol=1e-3)
    vals, _ = L.eigs(x.shape, k=2, bc=bc)  # smallest real part
    assert np.real(vals).max() < -0.9 * 4 / dx**2


def test_diff_compact_and_scheme_raises():
    from findiff import Diff
    from findiff.compact import CompactScheme

    scheme = CompactScheme.from_accuracy(2, 1, 3)
    with pytest.raises(ValueError):
        Diff(0, compact=3, scheme=scheme)


def test_diff_compact_even_raises():
    with pytest.raises(ValueError):
        Diff(0, compact=2)


class TestSetAccuracyAfterCall:
    """Changing the accuracy must take effect on operators that were already applied."""

    def setup_method(self):
        self.x = np.linspace(0, 2 * np.pi, 101)
        self.dx = self.x[1] - self.x[0]
        self.f = np.sin(self.x)

    def test_diff(self):
        d_dx = Diff(0, self.dx)
        d_dx(self.f)
        d_dx.set_accuracy(4)

        assert_array_almost_equal(d_dx(self.f), Diff(0, self.dx, acc=4)(self.f))

    def test_diff_matrix(self):
        shape = self.x.shape
        d_dx = Diff(0, self.dx)
        d_dx.matrix(shape)
        d_dx.set_accuracy(4)

        expected = Diff(0, self.dx, acc=4).matrix(shape).toarray()
        assert_array_almost_equal(d_dx.matrix(shape).toarray(), expected)

    def test_expression(self):
        L = Diff(0, self.dx) ** 2 + Diff(0, self.dx)
        L(self.f)
        L.set_accuracy(6)

        expected = (Diff(0, self.dx, acc=6) ** 2 + Diff(0, self.dx, acc=6))(self.f)
        assert_array_almost_equal(L(self.f), expected)

    def test_acc_keyword_after_set_accuracy(self):
        d_dx = Diff(0, self.dx)
        d_dx(self.f)
        d_dx.set_accuracy(4)

        assert_array_almost_equal(d_dx(self.f, acc=2), Diff(0, self.dx)(self.f))


def test_chained_higher_order_mul():
    x = np.linspace(0, 1, 50)
    dx = x[1] - x[0]
    d_dx = Diff(0, dx, acc=4)

    d3 = d_dx * d_dx * d_dx
    assert d3.order == 3
    assert_array_almost_equal(d3(x**3), np.full_like(x, 6.0))

    d4 = (d_dx**2) * (d_dx**2)
    assert d4.order == 4
    assert_array_almost_equal(d4(x**4), np.full_like(x, 24.0))


def test_mul_updates_compact_scheme():
    x = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    dx = x[1] - x[0]
    f = np.sin(x)

    d_dx = Diff(0, dx, periodic=True, compact=3, acc=4)
    d2_mul = d_dx * d_dx
    d2_pow = d_dx**2

    assert d2_mul.scheme.deriv == 2
    assert_array_almost_equal(d2_mul(f), d2_pow(f))


def test_mul_merges_equal_operators_created_separately():
    x = np.linspace(0, 1, 50)
    dx = x[1] - x[0]

    d2_dx2 = Diff(0, dx, acc=4) * Diff(0, dx, acc=4)

    assert not isinstance(d2_dx2, Mul)
    assert d2_dx2.order == 2
    assert_array_almost_equal(d2_dx2(x**2), np.full_like(x, 2.0))


@pytest.mark.parametrize(
    "left, right",
    [
        (dict(acc=2), dict(acc=6)),
        (dict(acc=6), dict(acc=2)),
        (dict(acc=4), dict(acc=4, boundary="centered")),
        (dict(acc=4), dict(acc=4, compact=3)),
        (dict(acc=4, compact=3), dict(acc=4)),
        (dict(acc=4, compact=3), dict(acc=6, compact=5)),
        (dict(acc=4, compact=5), dict(acc=4, compact=5, spectral=True)),
        (dict(acc=2), dict(acc=2, periodic=True)),
    ],
)
def test_mul_keeps_settings_of_both_operators(left, right):
    x = np.linspace(0, 1, 50)
    dx = x[1] - x[0]
    f = np.sin(x)
    d_left, d_right = Diff(0, dx, **left), Diff(0, dx, **right)

    product = d_left * d_right

    assert isinstance(product, Mul)
    assert_array_almost_equal(product(f), d_left(d_right(f)), decimal=12)


def test_mul_does_not_merge_different_grids():
    x = np.linspace(0, 1, 50)

    assert isinstance(Diff(0, 0.1) * Diff(0, 0.2), Mul)
    assert isinstance(Diff(0) * Diff(0, 0.1), Mul)
    assert isinstance(Diff(0, x**2) * Diff(0, x**3), Mul)

    assert (Diff(0) * Diff(0)).order == 2
    assert (Diff(0, x**2) * Diff(0, x**2)).order == 2


def test_compact_mul_does_not_depend_on_grouping():
    x = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    d_dx = Diff(0, x[1] - x[0], periodic=True, compact=3, acc=4)
    expected = (d_dx**4).scheme

    for d4_dx4 in (d_dx * d_dx * d_dx * d_dx, (d_dx**3) * d_dx, (d_dx**2) ** 2):
        assert d4_dx4.order == 4
        assert d4_dx4.scheme.left == expected.left
        assert d4_dx4.scheme.right == expected.right


class TestCoefficientTypes:
    """Coefficients come in many guises; all of them must work in all code paths."""

    n = 21

    def setup_method(self):
        self.x = np.linspace(0, 1, self.n)
        self.dx = self.x[1] - self.x[0]
        self.f = np.sin(self.x)

    @pytest.mark.parametrize(
        "coef",
        [
            3,
            3.0,
            np.float64(3),
            np.float32(3),
            np.int64(3),
            np.sqrt(9.0),
            np.array(3.0),
            np.array([3.0]),
            np.full(n, 3.0),
            3 + 0j,
        ],
        ids=lambda c: type(c).__name__ + str(np.shape(c)),
    )
    def test_matrix_agrees_with_call(self, coef):
        op = coef * Diff(0, self.dx) ** 2 + Diff(0, self.dx) * coef

        expected = 3 * (Diff(0, self.dx) ** 2)(self.f) + 3 * Diff(0, self.dx)(self.f)
        assert_array_almost_equal(op(self.f), expected)
        assert op.matrix(self.f.shape).shape == (self.n, self.n)
        assert_array_almost_equal(op.matrix(self.f.shape) @ self.f, expected)

    def test_grid_spacing_from_array_as_coefficient(self):
        # x[1] - x[0] is a numpy scalar, a very common coefficient.
        op = self.dx**2 * Diff(0, self.dx) ** 2

        mat = op.matrix(self.f.shape)

        assert_array_almost_equal(
            mat @ self.f, self.dx**2 * (Diff(0, self.dx) ** 2)(self.f)
        )

    def test_numpy_scalar_coefficient_in_pde(self):
        bc = BoundaryConditions(self.x.shape)
        bc[0] = 0
        bc[-1] = 0
        pde = PDE(np.float64(0.5) * Diff(0, self.dx) ** 2, np.ones(self.n), bc)

        u = pde.solve()

        assert_array_almost_equal(u, self.x * (self.x - 1))

    def test_broadcastable_coefficient_array_2d(self):
        x = np.linspace(0, 1, 9)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing="ij")
        f = np.sin(X) * np.cos(Y)
        d_dx = Diff(0, x[1] - x[0])

        along_x = x[:, None] * d_dx
        along_y = y * d_dx
        full = X * d_dx

        assert_array_almost_equal(along_x(f), full(f))
        assert_array_almost_equal(
            along_x.matrix(f.shape).toarray(), full.matrix(f.shape).toarray()
        )
        assert_array_almost_equal(
            along_y.matrix(f.shape) @ f.reshape(-1), (Y * d_dx(f)).reshape(-1)
        )

    def test_coefficient_array_of_wrong_shape_raises_in_matrix(self):
        op = np.ones(5) * Diff(0, self.dx)
        with pytest.raises(ValueError, match="does not fit the grid shape"):
            op.matrix((self.n,))

    def test_zero_dimensional_coefficient_is_printed_as_number(self):
        assert str(FieldOperator(np.array(2.5))) == "2.5"
        assert str(FieldOperator(np.ones(3))) == "f(x)"

    def test_field_operator_applied_to_expression(self):
        d = Diff(0, self.dx)
        assert_array_almost_equal(FieldOperator(self.x)(d, self.f), self.x * d(self.f))


class TestOperatorAlgebra:
    def setup_method(self):
        self.x = np.linspace(0, 1, 31)
        self.dx = self.x[1] - self.x[0]
        self.f = np.exp(self.x)
        self.d = Diff(0, self.dx)

    def test_negation(self):
        op = -self.d
        assert_array_almost_equal(op(self.f), -self.d(self.f))
        assert_array_almost_equal(
            op.matrix(self.f.shape).toarray(), -self.d.matrix(self.f.shape).toarray()
        )

    def test_negation_of_expression(self):
        op = -(self.d**2 + 2 * self.d)
        assert_array_almost_equal(op(self.f), -(self.d**2)(self.f) - 2 * self.d(self.f))

    def test_unary_plus(self):
        assert +self.d is self.d

    @pytest.mark.parametrize("divisor", [2, 2.0, np.float64(2), np.array(2.0)])
    def test_division_by_number(self, divisor):
        op = self.d / divisor
        assert_array_almost_equal(op(self.f), self.d(self.f) / 2)
        assert_array_almost_equal(op.matrix(self.f.shape) @ self.f, self.d(self.f) / 2)

    def test_division_by_array(self):
        op = (self.d**2) / (1 + self.x)
        assert_array_almost_equal(op(self.f), (self.d**2)(self.f) / (1 + self.x))
        assert_array_almost_equal(
            op.matrix(self.f.shape) @ self.f, (self.d**2)(self.f) / (1 + self.x)
        )

    def test_division_by_operator_raises(self):
        with pytest.raises(TypeError):
            self.d / self.d
        with pytest.raises(TypeError):
            1 / self.d

    def test_power_of_sum(self):
        op = (self.d + Identity()) ** 2
        expected = self.d(self.d(self.f)) + 2 * self.d(self.f) + self.f
        assert_array_almost_equal(op(self.f), expected)
        mat = (self.d.matrix(self.f.shape) + Identity().matrix(self.f.shape)).toarray()
        assert_array_almost_equal(op.matrix(self.f.shape).toarray(), mat @ mat)

    def test_power_of_product(self):
        op = (self.x * self.d) ** 3
        g = self.f
        for _ in range(3):
            g = self.x * self.d(g)
        assert_array_almost_equal(op(self.f), g)

    def test_power_zero_is_identity(self):
        for op in (self.d, self.d**2, self.d + 1, 2 * self.d):
            assert isinstance(op**0, Identity)
            assert_array_almost_equal((op**0)(self.f), self.f)

    def test_power_one(self):
        assert (self.d**1).order == 1
        op = self.d + 1
        assert op**1 is op

    def test_integral_float_power(self):
        assert (self.d**2.0).order == 2
        assert_array_almost_equal((self.d**2.0)(self.f), (self.d**2)(self.f))

    @pytest.mark.parametrize("power", [-1, 0.5, "2", None, True])
    def test_invalid_power_raises(self, power):
        with pytest.raises(ValueError, match="non-negative integer"):
            self.d**power
        with pytest.raises(ValueError, match="non-negative integer"):
            (self.d + 1) ** power
