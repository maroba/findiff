"""Regression tests for fixes in the special operators and the geometry
modules: DivGrad next to jumps of the coefficient, the number of axes of the
Laplacian, the operators in a ball next to the origin and the axis, the
Laplacian of curvilinear grids next to a boundary, conservation on cell
grids of higher order and compact schemes with given coefficients."""

import numpy as np
import pytest

from findiff import (
    PDE,
    Biharmonic,
    BoundaryConditions,
    CellBoundaryConditions,
    CurvilinearGrid,
    CylindricalGrid,
    Diff,
    DirectionalDerivative,
    DivGrad,
    Interpolation,
    Laplacian,
    PolarGrid,
    SphericalGrid,
)
from findiff.compact import CompactScheme
from findiff.operators import FieldOperator


def orders(errors, sizes):
    errors = np.asarray(errors, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    return np.log(errors[:-1] / errors[1:]) / np.log(sizes[1:] / sizes[:-1])


def flux_coefficients(div_grad):
    """The coefficient arrays between the two derivatives of a DivGrad, one
    per axis."""
    found = []

    def walk(operator):
        if isinstance(operator, FieldOperator):
            found.append(np.asarray(operator.value))
        for child in getattr(operator, "children", []):
            walk(child)

    walk(div_grad._expression)
    return found


# --- DivGrad: the coefficient at the midpoints next to a jump -----------------


@pytest.mark.parametrize("acc", [2, 4, 6])
@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
def test_div_grad_stays_negative_semidefinite_at_a_jump(acc, average):
    n = 40
    a = np.where(np.arange(n) < n // 2, 1.0, 100.0)
    div_grad = DivGrad(a, h=1 / n, acc=acc, average=average, periodic=True)

    (at_midpoints,) = flux_coefficients(div_grad)
    assert at_midpoints.min() >= 0.5
    assert at_midpoints.max() <= 200.0

    A = div_grad.matrix((n,)).toarray()
    scale = np.abs(A).max()
    np.testing.assert_allclose(A, A.T, rtol=0, atol=1e-12 * scale)
    eigenvalues = np.linalg.eigvalsh((A + A.T) / 2)
    assert eigenvalues.max() <= 1e-10 * scale
    assert eigenvalues.min() < -0.1 * scale


def _random_grid(rng, n, uniform):
    if uniform:
        return {"h": [0.1, 0.1]}
    return {"coords": [np.cumsum(rng.uniform(0.5, 1.5, size=m)) for m in n]}


@pytest.mark.parametrize("location", ["nodes", "cells"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
def test_div_grad_coefficient_of_a_rough_positive_coefficient_is_positive(
    location, periodic, uniform, average
):
    rng = np.random.default_rng(3)
    shape = (12, 14)
    # values between about 1e-4 and 1e4 that jump from point to point
    a = np.exp(3 * rng.normal(size=shape))
    # the coordinates are those of the faces of a cell-centered grid
    points = [m + (location == "cells" and not periodic) for m in shape]
    grid = _random_grid(rng, points, uniform)
    if periodic and not uniform:
        grid["period"] = [c[-1] - c[0] + 1.0 for c in grid["coords"]]
    for acc in (2, 4, 6):
        div_grad = DivGrad(
            a, acc=acc, average=average, periodic=periodic, location=location, **grid
        )
        for axis, coefficient in enumerate(flux_coefficients(div_grad)):
            assert np.all(np.isfinite(coefficient))
            assert coefficient.max() <= 2.0 * a.max() * (1 + 1e-12)
            if location == "cells" and not periodic and average == "arithmetic":
                # a coefficient may fall to zero at a boundary face
                assert coefficient.min() >= 0
                coefficient = np.take(coefficient, np.arange(1, shape[axis]), axis)
            assert coefficient.min() >= 0.5 * a.min() * (1 - 1e-12)
        assert div_grad(rng.normal(size=shape)).shape == shape


def test_div_grad_boundary_face_of_cells_stays_positive():
    # the face at the boundary has one neighbor only, and both the
    # interpolation of order acc and that of order 2 extrapolate to it
    a = np.array([1.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 3.0])
    for acc in (2, 4):
        for average in ("arithmetic", "harmonic"):
            div_grad = DivGrad(a, h=0.1, location="cells", acc=acc, average=average)
            (faces,) = flux_coefficients(div_grad)
            assert faces.shape == (9,)
            assert 0.5 <= faces[0] <= 2.0
            assert 1.5 <= faces[-1] <= 6.0
            assert faces.min() >= 0.5


@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
@pytest.mark.parametrize("acc", [4, 6])
def test_div_grad_boundary_face_of_cells_ignores_a_jump_further_inside(acc, average):
    # the extrapolation of order acc reaches across the jump: to 100 at the
    # left face and to 1 at the right one for acc=4
    a = np.array([1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 100.0, 100.0])
    div_grad = DivGrad(a, h=0.1, location="cells", acc=acc, average=average)
    (faces,) = flux_coefficients(div_grad)
    assert faces[0] == pytest.approx(1.0)
    assert faces[-1] == pytest.approx(100.0)
    assert faces.min() >= 0.5


@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
@pytest.mark.parametrize("acc", [2, 4, 6])
def test_div_grad_on_cells_with_a_jump_next_to_the_boundary_is_stable(acc, average):
    # the face coefficients are continued into the ghost cells; a polynomial
    # through the jump gave values like -6000 there
    n = 30
    for cells_before_jump in (1, 2, 3, 5):
        a = np.where(np.arange(n) < cells_before_jump, 1.0, 100.0)
        div_grad = DivGrad(a, h=1 / n, location="cells", acc=acc, average=average)
        for kind in ("dirichlet", "neumann"):
            bc = CellBoundaryConditions(n)
            getattr(bc, kind)(0, 0, 0.0)
            bc.dirichlet(0, -1, 0.0)
            matrix, _ = bc.matrix(div_grad)
            eigenvalues = np.linalg.eigvals(matrix.toarray())
            # between -80 and -800, where the largest absolute value is 5e5
            assert eigenvalues.real.max() < 0, (cells_before_jump, kind)


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
def test_div_grad_keeps_a_coefficient_that_vanishes_at_the_boundary(power, average):
    # (r^p u')' on cells between the axis r = 0 and r = 1: the coefficient at
    # the face on the axis is zero and continues smoothly into the ghost
    # cells, with the other sign for p = 1
    errors = []
    sizes = (20, 40, 80)
    for n in sizes:
        h = 1 / n
        r = (np.arange(n) + 0.5) * h
        a = r**power
        u = np.cos(2 * r)
        f = -2 * power * r ** (power - 1) * np.sin(2 * r) - 4 * a * u
        div_grad = DivGrad(a, h=h, location="cells", acc=4, average=average)
        (faces,) = flux_coefficients(div_grad)
        if average == "arithmetic":
            assert 0 <= faces[0] <= 1e-9 * a[0]
            np.testing.assert_allclose(faces[1:], (np.arange(1, n + 1) * h) ** power)
        bc = CellBoundaryConditions(n)
        bc.neumann(0, 0, 0.0)
        bc.dirichlet(0, -1, np.cos(2.0))
        matrix, offset = bc.matrix(div_grad)
        solution = np.linalg.solve(matrix.toarray(), f - offset)
        errors.append(np.abs(solution - u).max())
    if average == "arithmetic":
        # measured: 3.92 and 3.97 for p = 1, 3.71 and 3.76 for p = 2
        assert np.all(orders(errors, sizes) > 3.4)
    else:
        # the harmonic mean of a coefficient that vanishes is of low order
        assert errors[-1] < errors[0]


def test_cell_ghost_values_of_coefficients_stay_in_range_at_a_jump():
    from findiff.cells import _pad_polynomial

    jump = np.array([1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 1.0, 1.0])
    padded = _pad_polynomial(jump, 0, 3, 3, degree=3)
    np.testing.assert_array_equal(padded[3:-3], jump)
    np.testing.assert_array_equal(padded[:3], 1.0)
    np.testing.assert_array_equal(padded[-3:], 1.0)

    # a polynomial is continued exactly, and each line of an array by itself
    j = np.arange(-3.0, 11.0)
    cubic = 2 - j + 0.3 * j**2 + 0.05 * j**3
    np.testing.assert_allclose(
        _pad_polynomial(cubic[3:-3], 0, 3, 3, degree=3), cubic, rtol=1e-12
    )
    both = np.stack([jump, cubic[3:-3]])
    padded = _pad_polynomial(both, 1, 3, 3, degree=3)
    np.testing.assert_array_equal(padded[0, :3], 1.0)
    np.testing.assert_allclose(padded[1], cubic, rtol=1e-12)


@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
@pytest.mark.parametrize("acc", [4, 6])
def test_div_grad_keeps_the_interpolation_of_a_smooth_coefficient(acc, average):
    errors = []
    sizes = (16, 32, 64)
    for n in sizes:
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        h = x[1] - x[0]
        a = 3 + np.cos(2 * x)  # with maxima and minima
        div_grad = DivGrad(a, h=h, acc=acc, average=average, periodic=True)

        to_midpoints = Interpolation(0, h, acc=acc, periodic=True)
        expected = (
            to_midpoints(a) if average == "arithmetic" else 1 / to_midpoints(1 / a)
        )
        np.testing.assert_allclose(flux_coefficients(div_grad)[0], expected, rtol=1e-13)

        u = np.cos(2 * x)
        exact = 4 * np.sin(2 * x) ** 2 - 4 * a * np.cos(2 * x)
        errors.append(np.abs(div_grad(u) - exact).max())
    assert orders(errors, sizes)[-1] > acc - 0.8


def test_div_grad_bounds_real_and_imaginary_part_of_a_complex_coefficient():
    n = 40
    jump = np.where(np.arange(n) < n // 2, 1.0, 100.0)
    for average in ("arithmetic", "harmonic"):
        real = DivGrad(jump, h=1 / n, acc=4, average=average, periodic=True)
        rotated = DivGrad(
            (1 + 0.5j) * jump, h=1 / n, acc=4, average=average, periodic=True
        )
        (expected,) = flux_coefficients(real)
        (found,) = flux_coefficients(rotated)
        assert np.iscomplexobj(found)
        np.testing.assert_allclose(found, (1 + 0.5j) * expected, rtol=1e-12)
        assert found.real.min() >= 0.5

    # a smooth complex coefficient is interpolated as before
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    to_midpoints = Interpolation(0, x[1], acc=4, periodic=True)
    a = 2 + np.sin(x) + 1j * (1 + 0.5 * np.cos(2 * x))
    (found,) = flux_coefficients(DivGrad(a, h=x[1], acc=4, periodic=True))
    np.testing.assert_allclose(found, to_midpoints(a), rtol=1e-13)

    # a jump of the imaginary part leaves the smooth real part as it is
    a = 2 + np.sin(x) + 1j * jump
    (found,) = flux_coefficients(DivGrad(a, h=x[1], acc=4, periodic=True))
    np.testing.assert_allclose(found.real, to_midpoints(2 + np.sin(x)), rtol=1e-13)
    assert found.imag.min() >= 0.5
    assert to_midpoints(jump).min() < 0


def test_div_grad_of_a_negative_coefficient_mirrors_the_positive_one():
    rng = np.random.default_rng(5)
    a = np.exp(2 * rng.normal(size=30))
    for average in ("arithmetic", "harmonic"):
        plus = DivGrad(a, h=0.1, acc=4, average=average).matrix((30,)).toarray()
        minus = DivGrad(-a, h=0.1, acc=4, average=average).matrix((30,)).toarray()
        np.testing.assert_allclose(
            minus, -plus, rtol=0, atol=1e-12 * np.abs(plus).max()
        )


# --- Laplacian and the other sums over the axes: the number of axes -----------


def test_laplacian_refuses_arrays_with_more_axes_than_spacings():
    x = np.linspace(0, 1, 11)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = X**2 + Y**3

    for laplacian in (Laplacian(h=0.1), Laplacian(h=[0.1]), Laplacian()):
        with pytest.raises(ValueError, match="1 axis.*2 axes"):
            laplacian(f)
        with pytest.raises(ValueError, match="1 axis.*2 axes"):
            laplacian.matrix(f.shape)
    with pytest.raises(ValueError, match="2 axes.*1 axis"):
        Laplacian(h=[0.1, 0.1])(x**2)
    with pytest.raises(ValueError, match="2 axes.*1 axis"):
        Laplacian(h=[0.1, 0.1]).matrix(11)
    with pytest.raises(ValueError, match="2 axes.*3 axes"):
        Laplacian(coords=[x, x]).matrix((11, 11, 11))


def test_laplacian_with_one_entry_per_axis_still_works():
    x = np.linspace(0, 1, 11)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = X**2 + Y**3

    np.testing.assert_allclose(Laplacian(h=[0.1, 0.1])(f)[5, 5], 5.0, atol=1e-10)
    np.testing.assert_allclose(Laplacian(coords=[x, x])(f)[5, 5], 5.0, atol=1e-10)
    # one axis: a number, a list with one entry, the shape as a number
    np.testing.assert_allclose(Laplacian(h=0.1)(x**2), 2.0, atol=1e-10)
    np.testing.assert_allclose(Laplacian(h=[0.1])(x**2), 2.0, atol=1e-10)
    np.testing.assert_allclose(Laplacian(h=[0.1])(list(x**2)), 2.0, atol=1e-10)
    assert Laplacian(h=0.1).matrix(11).shape == (11, 11)
    assert Laplacian(h=[0.1]).matrix((11,)).shape == (11, 11)
    assert Laplacian(h=[0.1, 0.1]).matrix((11, 11)).shape == (121, 121)

    bc = BoundaryConditions(f.shape)
    for side in (
        (0, slice(None)),
        (-1, slice(None)),
        (slice(None), 0),
        (slice(None), -1),
    ):
        bc[side] = f[side]
    u = PDE(Laplacian(h=[0.1, 0.1]), 2 + 6 * Y, bc).solve()
    np.testing.assert_allclose(u, f, atol=1e-10)


def test_biharmonic_and_directional_derivative_check_the_number_of_axes():
    x = np.linspace(0, 1, 11)
    X, Y = np.meshgrid(x, x, indexing="ij")

    with pytest.raises(ValueError, match="Biharmonic.*1 axis.*2 axes"):
        Biharmonic(h=0.1)(X**4)
    with pytest.raises(ValueError, match="Biharmonic.*1 axis.*2 axes"):
        Biharmonic(h=[0.1]).matrix(X.shape)
    with pytest.raises(ValueError, match="DirectionalDerivative.*1 axis.*2 axes"):
        DirectionalDerivative([1.0], h=[0.1])(X)

    np.testing.assert_allclose(Biharmonic(h=0.1)(x**4), 24.0, atol=1e-6)
    np.testing.assert_allclose(
        Biharmonic(h=[0.1, 0.1])(X**2 * Y**2)[5, 5], 8.0, atol=1e-6
    )
    np.testing.assert_allclose(
        DirectionalDerivative([1, 1], h=[0.1, 0.1])(X + 2 * Y), 3 / np.sqrt(2)
    )
    assert DirectionalDerivative([1.0], h=[0.1]).matrix(11).shape == (11, 11)


# --- polar, cylindrical and spherical grids: the first Fourier mode -----------


@pytest.mark.parametrize("acc", [2, 4])
def test_angular_derivatives_are_exact_for_the_first_fourier_mode(acc):
    polar = PolarGrid.disk(1.0, 5, 12, acc=acc)
    cylinder = CylindricalGrid.cylinder(1.0, 5, 12, np.linspace(0, 1, 6), acc=acc)
    sphere = SphericalGrid.ball(1.0, 5, 6, 12, acc=acc)
    for grid in (polar, cylinder, sphere):
        cos, sin = np.cos(grid.Phi), np.sin(grid.Phi)
        np.testing.assert_allclose(grid.diff("phi")(cos), -sin, atol=1e-12)
        np.testing.assert_allclose(grid.diff("phi", 2)(sin), -sin, atol=1e-12)
        # constants and the order of the stencil for other modes stay
        np.testing.assert_allclose(grid.diff("phi")(np.ones(grid.shape)), 0, atol=1e-12)
        error = np.abs(
            grid.diff("phi")(np.cos(2 * grid.Phi)) + 2 * np.sin(2 * grid.Phi)
        )
        assert 1e-6 < error.max() < (0.6 if acc == 2 else 0.2)
    # along the great circle over the poles
    cos, sin = np.cos(sphere.Theta), np.sin(sphere.Theta)
    np.testing.assert_allclose(sphere.diff("theta")(cos), -sin, atol=1e-12)
    np.testing.assert_allclose(sphere.diff("theta", 2)(cos), -cos, atol=1e-12)


def _spherical_basis(grid):
    T, P = grid.Theta, grid.Phi
    return (
        np.array([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)]),
        np.array([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T)]),
        np.array([-np.sin(P), np.cos(P), 0 * P]),
    )


def _project(vector, basis):
    return np.array([sum(v * e for v, e in zip(vector, unit)) for unit in basis])


def test_laplacian_in_a_ball_converges_next_to_the_origin_and_the_axis():
    errors = []
    sizes = (8, 16)
    for n in sizes:
        grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=2)
        u = grid.X * np.exp(grid.Z)  # its own Laplacian
        error = np.abs(grid.laplacian()(u) - u)
        errors.append(error[:4].max())  # the four rings next to the origin
    # of first order there; it did not converge (1.19 on both grids)
    assert errors[-1] < 0.4
    assert orders(errors, sizes)[0] > 0.6


@pytest.mark.parametrize("acc, expected", [(2, 2), (4, 4)])
def test_divergence_and_curl_in_a_ball_of_fields_that_do_not_vanish_at_the_origin(
    acc, expected
):
    sizes = (8, 16)
    errors = {"divergence": [], "curl": []}
    for n in sizes:
        grid = SphericalGrid.ball(1.0, n, n, 2 * n, acc=acc)
        X, Y, Z = grid.X, grid.Y, grid.Z
        basis = _spherical_basis(grid)
        F = np.array([Y * Z + np.cos(Y), X**2 + np.exp(Z + X), np.sin(X) * Z + Y])
        curl = np.array(
            [
                1 - np.exp(Z + X),
                Y - np.cos(X) * Z,
                2 * X + np.exp(Z + X) - Z + np.sin(Y),
            ]
        )
        components = _project(F, basis)
        errors["divergence"].append(
            np.abs(grid.divergence(components) - np.sin(X)).max()
        )
        errors["curl"].append(
            np.abs(grid.curl(components) - _project(curl, basis)).max()
        )
    for name, values in errors.items():
        # the errors were 3.0 for acc=2 on both grids
        assert values[-1] < (0.3 if acc == 2 else 0.02), name
        assert orders(values, sizes)[0] > expected - 0.6, name


@pytest.mark.parametrize("acc", [2, 4])
def test_divergence_and_curl_in_a_disk_keep_their_order_at_the_origin(acc):
    sizes = (16, 32)
    errors = {"divergence": [], "curl": []}
    for n in sizes:
        grid = PolarGrid.disk(1.0, n, 2 * n, acc=acc)
        X, Y = grid.X, grid.Y
        e_r = np.array([np.cos(grid.Phi), np.sin(grid.Phi)])
        e_phi = np.array([-np.sin(grid.Phi), np.cos(grid.Phi)])
        F = np.array([np.cos(Y) + X, np.exp(X) + Y * X])
        components = [F[0] * e_r[0] + F[1] * e_r[1], F[0] * e_phi[0] + F[1] * e_phi[1]]
        errors["divergence"].append(np.abs(grid.divergence(components) - 1 - X).max())
        errors["curl"].append(
            np.abs(grid.curl(components) - np.exp(X) - Y - np.sin(Y)).max()
        )
    for name, values in errors.items():
        # one order less before, from the first ring
        assert orders(values, sizes)[0] > acc - 0.4, name


# --- curvilinear grids: the Laplacian next to a boundary ----------------------


def _wavy_grid(n, acc):
    s = np.linspace(0, 1, n)
    S, T = np.meshgrid(s, s, indexing="ij")
    X = S + 0.05 * np.sin(2 * S + 1) * np.cos(T)
    Y = T + 0.05 * np.cos(S) * np.sin(2 * T + 0.5)
    return CurvilinearGrid([X, Y], acc=acc, h=[s[1], s[1]])


def test_curvilinear_laplacian_of_second_order_up_to_the_boundary():
    sizes = (21, 41, 81)
    lines = {"line 0": [], "line 1": [], "corner": [], "all": []}
    for n in sizes:
        grid = _wavy_grid(n, acc=2)
        X, Y = grid.coords
        f = np.sin(2 * X) * np.exp(Y / 2)
        error = np.abs(grid.laplacian()(f) + 3.75 * f)
        q = n // 4
        lines["line 0"].append(error[0, q:-q].max())
        lines["line 1"].append(error[1, q:-q].max())
        lines["corner"].append(error[:3, :3].max())
        lines["all"].append(error.max())
    for name, errors in lines.items():
        # line 1 was of first order, line 0 and the corner did not converge
        assert orders(errors, np.array(sizes) - 1)[-1] > 1.7, name


def test_curvilinear_laplacian_of_fourth_order_in_the_interior():
    sizes = (21, 41)
    errors = []
    for n in sizes:
        grid = _wavy_grid(n, acc=4)
        X, Y = grid.coords
        f = np.sin(2 * X) * np.exp(Y / 2)
        error = np.abs(grid.laplacian()(f) + 3.75 * f)
        errors.append(error[4:-4, 4:-4].max())
    assert orders(errors, np.array(sizes) - 1)[0] > 3.6


def test_curvilinear_laplacian_on_a_grid_too_small_for_wider_metric_stencils():
    # 4 points take the differences of order 2, but not those of order 4
    s = np.linspace(0, 1, 4)
    S, T = np.meshgrid(s, 2 * s, indexing="ij")
    grid = CurvilinearGrid([S, T], acc=2)
    f = S**2 + S * T + 3 * T**2
    np.testing.assert_allclose(grid.laplacian()(f)[1:-1, 1:-1], 8.0, atol=1e-10)
    np.testing.assert_array_equal(grid._flux_metric()[0], grid.jacobian)

    # with enough points, the coefficients come from the wider stencils,
    # and the attributes of the grid keep the order acc
    grid = _wavy_grid(11, acc=2)
    jacobian, metric = grid._flux_metric()
    assert not np.allclose(jacobian, grid.jacobian, rtol=1e-8)
    plain = Diff(0, grid.h[0], acc=2)(grid.coords[0])
    np.testing.assert_allclose(grid.jacobian_matrix[..., 0, 0], plain, rtol=1e-13)


# --- cell-centered grids: conservation for higher orders ----------------------


def _neumann_problem(n, acc):
    h = 1 / n
    faces = np.linspace(0, 1, n + 1)
    centers = (faces[:-1] + faces[1:]) / 2
    a_faces = 1 + faces**2
    bc = CellBoundaryConditions(n)
    bc.neumann(0, 0, 2 * np.cos(0.0))
    bc.neumann(0, -1, 2 * np.cos(2.0))
    operator = DivGrad([a_faces], h=h, location="cells", acc=acc)
    flux = a_faces[-1] * 2 * np.cos(2.0) - a_faces[0] * 2 * np.cos(0.0)
    return bc, operator, np.sin(2 * centers), flux, h


def test_cell_grid_of_second_order_balances_the_boundary_flux_to_rounding():
    bc, operator, u, flux, h = _neumann_problem(20, acc=2)
    assert abs(bc.apply(operator, u).sum() * h - flux) < 1e-11 * abs(flux)


@pytest.mark.parametrize("acc", [4, 6])
def test_cell_grid_of_higher_order_balances_the_boundary_flux_to_second_order(acc):
    differences = []
    for n in (20, 40):
        bc, operator, u, flux, h = _neumann_problem(n, acc)
        differences.append(abs(bc.apply(operator, u).sum() * h - flux))
        # the fluxes through the inner faces cancel: only the cells next to
        # the boundary contribute to the sum
        A, _ = bc.matrix(operator)
        columns = np.asarray(A.sum(axis=0)).ravel()
        assert np.abs(columns[acc:-acc]).max() < 1e-10 * np.abs(columns).max()
    # as the midpoint rule for the integral of the divergence: 5.6e-04, 1.4e-04
    assert 2e-4 < differences[0] < 1.5e-3
    assert 3.5 < differences[0] / differences[1] < 4.5


# --- compact schemes with given coefficients ----------------------------------


def test_compact_scheme_reports_that_given_coefficients_do_not_fit():
    alphas = {-1: 0.25, 0: 1, 1: 0.25}
    offsets = [-1, 0, 1]

    assert CompactScheme(1, alphas, offsets).get_accuracy(1) == 4
    fitting = CompactScheme(1, alphas, offsets, coefficients=[-0.75, 0, 0.75])
    assert fitting.get_accuracy(1) == 4

    # the derivative of x is not 1: the error does not fall with the spacing
    scaled = CompactScheme(1, alphas, offsets, coefficients=[-0.5, 0, 0.5])
    assert scaled.get_accuracy(1) == 0
    errors = []
    for n in (50, 100):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        d_dx = Diff(0, x[1] - x[0], scheme=scaled, periodic=True)
        errors.append(np.abs(d_dx(np.sin(x)) - np.cos(x)).max())
    assert errors[0] > 0.3 and 0.9 < errors[1] / errors[0] < 1.1

    # the derivative of a constant is not 0: the error grows like 1/h
    assert (
        CompactScheme(1, alphas, offsets, coefficients=[1, 1, 1]).get_accuracy(1) == -1
    )
    second = CompactScheme(
        2, {-1: 0.1, 0: 1, 1: 0.1}, offsets, coefficients=[1.2, -2.4, 1.3]
    )
    assert second.get_accuracy(2) == -2
    # for another derivative, the coefficients are computed and fit
    assert scaled.get_accuracy(2) == 2


@pytest.mark.parametrize("deriv", [1, 2, 3])
def test_compact_schemes_of_the_package_keep_their_accuracy(deriv):
    for acc in (4, 6):
        for staggered in (False, True):
            scheme = CompactScheme.from_accuracy(acc, deriv, 3, staggered=staggered)
            assert scheme.get_accuracy(deriv) >= acc
    spectral = CompactScheme.spectral(deriv, 5, 7, acc=4)
    assert spectral.coefficients is not None
    assert spectral.get_accuracy(deriv) == 4


def test_div_grad_with_an_integer_coefficient_array():
    n = 24
    x = np.linspace(0, 1, n, endpoint=False)
    h = x[1] - x[0]
    coefficient = np.where(x < 0.5, 1, 3)
    u = np.sin(2 * np.pi * x)
    for average in ("arithmetic", "harmonic"):
        options = dict(periodic=True, acc=4, average=average)
        integers = DivGrad(coefficient, h, **options)(u)
        floats = DivGrad(coefficient.astype(float), h, **options)(u)
        assert np.array_equal(integers, floats)


def test_angular_stencils_on_the_coarsest_circles():
    from findiff.coordinates import _circle_matrix, _line_matrix

    # on two points, the first derivative of cos and sin vanishes at the
    # points, and the stencil stays as it is
    step = np.pi
    plain = _line_matrix(step * np.arange(2), 1, 2, periodic=True)
    assert np.array_equal(_circle_matrix(2, 1, 2).toarray(), plain.toarray())
    # from three points on, the stencils are exact for cos and sin
    for n in (3, 4, 6):
        phi = 2 * np.pi * np.arange(n) / n
        assert np.allclose(_circle_matrix(n, 1, 2) @ np.cos(phi), -np.sin(phi))
        assert np.allclose(_circle_matrix(n, 2, 2) @ np.sin(phi), -np.sin(phi))
