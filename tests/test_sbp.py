import numpy as np
import pytest

from findiff import PDE, SBP, BoundaryConditions, Diff, TimeDependentPDE

ACCS = [2, 4, 6]


def minimum_points(acc):
    return {2: 5, 4: 13, 6: 19}[acc]


@pytest.mark.parametrize("acc", ACCS)
@pytest.mark.parametrize("extra", [0, 1, 30])
def test_summation_by_parts_property(acc, extra):
    n = minimum_points(acc) + extra
    h = 0.1
    sbp = SBP(n, h=h, acc=acc)
    H = np.diag(sbp.norm)
    D = sbp.diff().matrix(n).toarray()
    Q = H @ D
    B = np.zeros((n, n))
    B[0, 0], B[-1, -1] = -1, 1
    np.testing.assert_allclose(Q + Q.T, B, atol=1e-13)
    # the second derivative: H D2 = -M + B S with M symmetric and >= 0
    D2 = sbp.diff(2).matrix(n).toarray()
    S = np.zeros((n, n))
    S[0] = sbp._boundary_derivative["left"]
    S[-1] = sbp._boundary_derivative["right"]
    M = -H @ D2 + B @ S
    np.testing.assert_allclose(M, M.T, atol=1e-10)
    assert np.linalg.eigvalsh(M).min() > -1e-10


@pytest.mark.parametrize("acc", ACCS)
def test_accuracy_of_the_operators(acc):
    n = 41
    x = np.linspace(0, 2, n)
    sbp = SBP(n, h=x[1] - x[0], acc=acc)
    boundary_order = acc // 2
    # exact for polynomials up to the boundary order, also at the boundary
    for k in range(1, boundary_order + 1):
        np.testing.assert_allclose(sbp.diff()(x**k), k * x ** (k - 1), atol=1e-11)
    for k in range(2, boundary_order + 2):
        np.testing.assert_allclose(
            sbp.diff(2)(x**k), k * (k - 1) * x ** (k - 2), atol=1e-9
        )
    # of order acc in the interior
    errors = []
    for n in (41, 81):
        x = np.linspace(0, 2, n)
        sbp = SBP(n, h=x[1] - x[0], acc=acc)
        inner = slice(n // 4, -(n // 4))
        errors.append(np.abs(sbp.diff()(np.sin(x)) - np.cos(x))[inner].max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(acc, abs=0.3)


@pytest.mark.parametrize("acc", ACCS)
def test_the_norm_is_a_quadrature_rule(acc):
    x = np.linspace(0, 1, 61)
    sbp = SBP(len(x), h=x[1] - x[0], acc=acc)
    for k in range(acc):
        assert sbp.integrate(x**k) == pytest.approx(1 / (k + 1), rel=1e-12)
    assert sbp.integrate(np.exp(x)) == pytest.approx(np.e - 1, rel=1e-4)


@pytest.mark.parametrize("acc", ACCS)
@pytest.mark.parametrize("n_extra", [0, 3, 50])
def test_inflow_sat_is_stable(acc, n_extra):
    n = minimum_points(acc) + n_extra
    sbp = SBP(n, h=1 / (n - 1), acc=acc)
    for side, speed in (("left", 2.0), ("right", -0.5)):
        L = (-speed * sbp.diff() + sbp.inflow(side, 0, speed)).matrix(n).toarray()
        # energy estimate: H L + (H L)^T <= 0
        A = np.diag(sbp.norm) @ L
        assert np.linalg.eigvalsh(A + A.T).max() < 1e-10
        assert np.linalg.eigvals(L).real.max() < 0


def test_strong_inflow_with_one_sided_stencils_is_unstable():
    # the reason for SBP-SAT: one-sided stencils of order 4 and higher with
    # a strongly imposed inflow value have eigenvalues with positive real
    # part, which grow with the number of points
    n = 81
    L = -Diff(0, 1 / (n - 1), acc=4).matrix((n,)).toarray()[1:, 1:]
    assert np.linalg.eigvals(L).real.max() > 10
    sbp = SBP(n, h=1 / (n - 1), acc=4)
    L = (-sbp.diff() + sbp.inflow("left", 0, 1)).matrix(n).toarray()
    assert np.linalg.eigvals(L).real.max() < 0


@pytest.mark.parametrize("acc", ACCS)
@pytest.mark.parametrize("n_extra", [0, 1, 2, 50])
def test_dirichlet_and_neumann_sat_are_stable_and_symmetric(acc, n_extra):
    n = minimum_points(acc) + n_extra
    sbp = SBP(n, h=1 / (n - 1), acc=acc)
    H = np.diag(sbp.norm)
    for left, right in (("dirichlet", "dirichlet"), ("neumann", "neumann")):
        L = (
            0.3 * sbp.diff(2)
            + getattr(sbp, left)("left", 0, coefficient=0.3)
            + getattr(sbp, right)("right", 0, coefficient=0.3)
        ).matrix(n)
        A = H @ L.toarray()
        assert np.linalg.eigvalsh(A + A.T).max() < 1e-9
        # self-adjoint with respect to the norm, like the continuous problem
        np.testing.assert_allclose(A, A.T, atol=1e-9 * np.abs(A).max())


def advection_error(n, acc):
    x = np.linspace(0, 1, n)
    sbp = SBP(n, h=x[1] - x[0], acc=acc)
    sat = sbp.inflow("left", lambda t: np.sin(-2 * np.pi * t), speed=1)
    t = np.linspace(0, 1, int(np.ceil(5 / (x[1] - x[0]))) + 1)
    u = TimeDependentPDE(
        -sbp.diff() + sat, np.sin(2 * np.pi * x), None, t, source=sat.source
    ).solve(method="rk4")
    return np.abs(u - np.sin(2 * np.pi * (x - 1))).max()


@pytest.mark.parametrize("acc", ACCS)
def test_advection_converges_with_the_boundary_order_plus_one(acc):
    errors = [advection_error(n, acc) for n in (41, 81)]
    assert np.log2(errors[0] / errors[1]) > acc // 2 + 1 - 0.3


def heat_error(n, acc, kind):
    x = np.linspace(0, 1, n)
    sbp = SBP(n, h=x[1] - x[0], acc=acc)

    def exact(t):
        return np.exp(-(np.pi**2) * t) * np.cos(np.pi * x) + x

    if kind == "dirichlet":
        sat = sbp.dirichlet("left", lambda t: np.exp(-(np.pi**2) * t)) + sbp.dirichlet(
            "right", lambda t: 1 - np.exp(-(np.pi**2) * t)
        )
    else:
        sat = sbp.neumann("left", 1.0) + sbp.neumann("right", 1.0)
    t = np.linspace(0, 0.1, 801)
    u = TimeDependentPDE(sbp.diff(2) + sat, exact(0), None, t, source=sat.source).solve(
        method="crank-nicolson"
    )
    return np.abs(u - exact(0.1)).max()


@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
@pytest.mark.parametrize("acc", [2, 4])
def test_heat_equation_converges(kind, acc):
    errors = [heat_error(n, acc, kind) for n in (21, 41)]
    assert errors[1] < 2e-3
    assert np.log2(errors[0] / errors[1]) > acc // 2 + 0.5


def test_wave_equation_keeps_its_energy():
    # u_tt = u_xx with u = 0 at both ends, weakly: the operator is
    # symmetric and negative definite in the norm H, so the waves neither
    # grow nor decay
    n = 61
    x = np.linspace(0, 1, n)
    sbp = SBP(n, h=x[1] - x[0], acc=4)
    L = sbp.diff(2) + sbp.dirichlet("left", 0) + sbp.dirichlet("right", 0)
    values = np.linalg.eigvals(L.matrix(n).toarray())
    assert np.abs(values.imag).max() < 1e-8 and values.real.max() < 0
    t = np.linspace(0, 2, 2001)
    u = TimeDependentPDE(L, np.sin(np.pi * x), None, t, v0=np.zeros(n)).solve(
        method="verlet"
    )
    # after one period the string is back where it started
    np.testing.assert_allclose(u, np.sin(np.pi * x), atol=2e-3)


def test_two_dimensions_with_arrays_on_the_faces():
    # u_t + u_x + 2 u_y = 0 with inflow at x = 0 and y = 0
    n = 41
    x = y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    h = x[1] - x[0]
    along_x = SBP((n, n), axis=0, h=h, acc=4)
    along_y = SBP((n, n), axis=1, h=h, acc=4)

    def exact(t):
        return np.sin(2 * np.pi * (X - t)) * np.cos(np.pi * (Y - 2 * t))

    # the boundary values on the faces: arrays of the face shape
    sat = along_x.inflow("left", lambda t: exact(t)[0], speed=1) + along_y.inflow(
        "left", lambda t: exact(t)[:, 0], speed=2
    )
    L = -along_x.diff() - 2 * along_y.diff() + sat
    assert sat.source(0.3).shape == (n, n)
    np.testing.assert_allclose(sat.source(0.3)[1:-1, 1:-1], 0)
    t = np.linspace(0, 0.25, 201)
    u = TimeDependentPDE(L, exact(0), None, t, source=sat.source).solve(method="rk4")
    assert np.abs(u - exact(0.25)).max() < 5e-3


def test_boundary_value_problem_with_penalties():
    # u'' = -pi^2 sin(pi x) + 2 with u(0) = 0 and u'(1) = -pi + 2
    n = 41
    x = np.linspace(0, 1, n)
    sbp = SBP(n, h=x[1] - x[0], acc=4)
    sat = sbp.dirichlet("left", 0.0) + sbp.neumann("right", -np.pi + 2)
    rhs = -(np.pi**2) * np.sin(np.pi * x) + 2 - sat.source()
    u = PDE(sbp.diff(2) + sat, rhs, BoundaryConditions((n,))).solve()
    assert np.abs(u - (np.sin(np.pi * x) + x**2)).max() < 1e-4


def test_apply_agrees_with_matrix():
    shape = (13, 15)
    rng = np.random.default_rng(1)
    f = rng.standard_normal(shape)
    sbp = SBP(shape, axis=1, h=0.2, acc=4)
    sat = sbp.dirichlet("right", np.arange(13.0), coefficient=2) + sbp.neumann(
        "left", 1.0
    )
    for op in (sbp.diff(), sbp.diff(2), sat, 2 * sbp.diff(2) + sat):
        np.testing.assert_allclose(
            op(f).reshape(-1), op.matrix(shape) @ f.reshape(-1), atol=1e-10
        )
    # a penalty plus another operator, and operators applied to operators
    D = sbp.diff()
    np.testing.assert_allclose((sat + D)(f), sat(f) + D(f), atol=1e-12)
    np.testing.assert_allclose(D(D, f), D(D(f)), atol=1e-12)
    np.testing.assert_allclose(sat(D, f), sat(D(f)), atol=1e-12)
    # the boundary values only sit on their faces
    source = sat.source()
    np.testing.assert_allclose(source[:, 4:-6], 0)
    assert np.any(source[:, -1] != 0) and np.any(source[:, 0] != 0)


def test_representation():
    sbp = SBP((7, 21), axis=-1, h=0.5, acc=6)
    assert sbp.axis == 1 and repr(sbp) == "SBP(shape=(7, 21), axis=1, h=0.5, acc=6)"
    assert str(sbp.diff(2)) == "d2/dx12[SBP, acc=6]"
    sat = sbp.inflow("right", 0, -1) + sbp.dirichlet("left", 1)
    assert str(sat) == "SAT[inflow(right) + dirichlet(left)]"
    assert sbp.integrate(np.ones((7, 21))).shape == (7,)


def test_errors():
    with pytest.raises(ValueError, match="acc = 2, 4 and 6"):
        SBP(41, acc=8)
    with pytest.raises(ValueError, match="at least 13 points"):
        SBP(12, acc=4)
    with pytest.raises(TypeError, match="shape"):
        SBP(4.5)
    with pytest.raises(TypeError, match="axis"):
        SBP(41, axis=0.0)
    with pytest.raises(ValueError, match="out of range"):
        SBP(41, axis=1)
    with pytest.raises(ValueError, match="`h` must be a positive number"):
        SBP(41, h=0)
    sbp = SBP((20, 30), axis=0, h=0.1)
    with pytest.raises(ValueError, match="order 1 or 2"):
        sbp.diff(3)
    with pytest.raises(ValueError, match="'left'"):
        sbp.dirichlet("top", 0)
    with pytest.raises(ValueError, match="positive at the left"):
        sbp.inflow("left", 0, -1)
    with pytest.raises(ValueError, match="negative at the right"):
        sbp.inflow("right", 0, 1)
    with pytest.raises(ValueError, match="coefficient"):
        sbp.neumann("left", 0, coefficient=-1)
    with pytest.raises(ValueError, match="face has shape"):
        sbp.dirichlet("left", np.zeros(20))
    with pytest.raises(ValueError, match="returned by the callable"):
        sbp.dirichlet("left", lambda t: np.zeros(3)).source(0)
    with pytest.raises(TypeError, match="numeric"):
        sbp.dirichlet("left", "zero")
    with pytest.raises(ValueError, match="shape"):
        sbp.diff()(np.zeros((30, 20)))
    with pytest.raises(ValueError, match="shape"):
        sbp.diff().matrix((30, 20))
    with pytest.raises(ValueError, match="shape"):
        sbp.integrate(np.zeros(20))
    with pytest.raises(ValueError, match="shape"):
        sbp.dirichlet("left", 0)(np.zeros(5))
    with pytest.raises(ValueError, match="cannot be added"):
        sbp.dirichlet("left", 0) + SBP(20).dirichlet("left", 0)
    with pytest.raises(TypeError, match="grid"):
        sbp.diff().set_grid({0: 0.1})
    with pytest.raises(TypeError, match="grid"):
        sbp.neumann("left", 0).set_grid({0: 0.1})
