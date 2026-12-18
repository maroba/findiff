"""Richardson extrapolation and defect correction."""

import warnings

import numpy as np
import pytest

from findiff import (
    PDE,
    BlockOperator,
    BoundaryConditions,
    Diff,
    Identity,
    Laplacian,
    richardson,
)


def _orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


# ---------------------------------------------------------------- richardson


def _periodic_derivative(n):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return x, Diff(0, x[1] - x[0], periodic=True)(np.sin(x))


def test_richardson_raises_order_two_to_four_on_periodic_grid():
    errors_low, errors_high = [], []
    for n in (16, 32, 64, 128):
        x, coarse = _periodic_derivative(n)
        _, fine = _periodic_derivative(2 * n)
        errors_low.append(np.abs(coarse - np.cos(x)).max())
        errors_high.append(np.abs(richardson(coarse, fine, order=2) - np.cos(x)).max())
    assert np.all(np.abs(_orders(errors_low) - 2) < 0.05)
    assert np.all(np.abs(_orders(errors_high) - 4) < 0.1)


def test_richardson_of_second_derivative_with_boundaries():
    errors_low, errors_high = [], []
    for n in (11, 21, 41):
        x = np.linspace(0, 1, n)
        fine_x = np.linspace(0, 1, 2 * n - 1)
        coarse = (Diff(0, x[1] - x[0]) ** 2)(np.exp(x))
        fine = (Diff(0, fine_x[1] - fine_x[0]) ** 2)(np.exp(fine_x))
        inner = slice(2, -2)
        errors_low.append(np.abs(coarse - np.exp(x))[inner].max())
        extrapolated = richardson(coarse, fine, order=2)
        errors_high.append(np.abs(extrapolated - np.exp(x))[inner].max())
    assert np.all(_orders(errors_low) > 1.85)
    assert np.all(_orders(errors_high) > 3.8)


def test_richardson_of_boundary_value_problem_reaches_order_four():
    def solve(n):
        x = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, x, indexing="ij")
        exact = np.exp(X) * np.sin(2 * Y) + X**5
        f = -3 * np.exp(X) * np.sin(2 * Y) + 20 * X**3
        bc = BoundaryConditions(X.shape)
        bc.set_boundary(exact)
        h = x[1] - x[0]
        return PDE(Laplacian(h=[h, h]), f, bc).solve(), exact

    errors = []
    for n in (9, 17, 33):
        coarse, exact = solve(n)
        fine, _ = solve(2 * n - 1)
        errors.append(np.abs(richardson(coarse, fine, order=2) - exact).max())
    assert np.all(_orders(errors) > 3.8)


def test_richardson_of_scalars_is_romberg_step():
    def trapezoid(n):
        x = np.linspace(0, 1, n + 1)
        y = np.exp(x)
        return (x[1] - x[0]) * (y.sum() - (y[0] + y[-1]) / 2)

    exact = np.e - 1
    errors = [
        abs(richardson(trapezoid(n), trapezoid(2 * n), 2) - exact) for n in (4, 8, 16)
    ]
    assert np.all(np.abs(_orders(errors) - 4) < 0.1)
    result = richardson(1.0, 2.0, 2)
    assert np.ndim(result) == 0
    assert result == pytest.approx(7 / 3)


def test_richardson_of_first_order_differences_with_ratio_three():
    def forward(n):
        x = np.linspace(0, 1, n)
        h = x[1] - x[0]
        return x[:-1], (np.exp(x[1:]) - np.exp(x[:-1])) / h

    errors = []
    for n in (11, 21, 41):
        x, coarse = forward(n)
        # the fine grid with a third of the step; the last coarse point
        # has no forward difference on either grid
        fine_x = np.linspace(0, 1, 3 * (n - 1) + 1)
        fine = (np.exp(fine_x[1:]) - np.exp(fine_x[:-1])) / (fine_x[1] - fine_x[0])
        fine_at_coarse = fine[::3]
        errors.append(
            np.abs(
                richardson(coarse, fine_at_coarse, order=1, ratio=3) - np.exp(x)
            ).max()
        )
    assert np.all(_orders(errors) > 1.9)


def test_richardson_takes_restricted_fine_values_and_any_ratio():
    coarse = np.array([1.0, 2.0])
    fine = np.array([1.5, 2.5])
    np.testing.assert_allclose(
        richardson(coarse, fine, order=2, ratio=1.5),
        (2.25 * fine - coarse) / 1.25,
    )


def test_richardson_restricts_both_kinds_of_fine_grids():
    coarse = np.zeros((3, 4))
    nodes = np.arange(5 * 7, dtype=float).reshape(5, 7)
    periodic = np.arange(6 * 8, dtype=float).reshape(6, 8)
    np.testing.assert_allclose(richardson(coarse, nodes, 2), 4 / 3 * nodes[::2, ::2])
    np.testing.assert_allclose(
        richardson(coarse, periodic, 2), 4 / 3 * periodic[::2, ::2]
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"order": 0}, "positive integer"),
        ({"order": 1.5}, "positive integer"),
        ({"order": True}, "positive integer"),
        ({"order": 2, "ratio": 1}, "greater than 1"),
        ({"order": 2, "ratio": True}, "number greater than 1"),
        ({"order": 2, "ratio": "2"}, "number greater than 1"),
    ],
)
def test_richardson_rejects_invalid_order_and_ratio(kwargs, message):
    with pytest.raises(ValueError, match=message):
        richardson(np.zeros(3), np.zeros(5), **kwargs)


def test_richardson_rejects_shapes_that_do_not_fit():
    with pytest.raises(ValueError, match="must have 5 points"):
        richardson(np.zeros(3), np.zeros(7), 2)
    with pytest.raises(ValueError, match="2 axes"):
        richardson(np.zeros(3), np.zeros((5, 5)), 2)
    with pytest.raises(ValueError, match="not an integer"):
        richardson(np.zeros(3), np.zeros(5), 2, ratio=2.5)


# --------------------------------------------------------- defect correction


def _poisson(n, acc=2):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.exp(X) * np.sin(2 * Y) + X**5
    f = -3 * np.exp(X) * np.sin(2 * Y) + 20 * X**3
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(exact)
    return PDE(Laplacian(h=[h, h], acc=acc), f, bc), exact


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"solver": "fft"},
        {"solver": "gmres", "preconditioner": "multigrid", "rtol": 1e-12},
    ],
)
def test_defect_correction_raises_order_two_to_four(options):
    errors_low, errors_high = [], []
    for n in (17, 33, 65):
        pde, exact = _poisson(n)
        errors_low.append(np.abs(pde.solve(**dict(options)) - exact).max())
        errors_high.append(np.abs(pde.solve(correct=4, **dict(options)) - exact).max())
    assert np.all(np.abs(_orders(errors_low) - 2) < 0.1)
    assert np.all(_orders(errors_high) > 3.9)


def test_defect_correction_raises_order_four_to_six():
    errors = []
    for n in (17, 33, 65):
        pde, exact = _poisson(n, acc=4)
        errors.append(np.abs(pde.solve(correct=6) - exact).max())
    assert _orders(errors)[-1] > 5.7


def test_defect_correction_gains_at_most_the_order_of_the_operator():
    # one correction from order 2 reaches 2p = 4, not 6
    errors = []
    for n in (17, 33, 65):
        pde, exact = _poisson(n)
        errors.append(np.abs(pde.solve(correct=6) - exact).max())
    assert np.all(np.abs(_orders(errors) - 4) < 0.2)


def test_defect_correction_with_variable_coefficients_and_neumann_condition():
    def solve(n, **kwargs):
        x = np.linspace(0, 1, n)
        h = x[1] - x[0]
        exact = np.sin(2 * x) + x**3
        a = 1 + x**2
        # (a u')' = a u'' + 2 x u'
        f = a * (-4 * np.sin(2 * x) + 6 * x) + 2 * x * (2 * np.cos(2 * x) + 3 * x**2)
        L = a * Diff(0, h) ** 2 + 2 * x * Diff(0, h)
        bc = BoundaryConditions(x.shape)
        bc[0] = exact[0]
        bc[-1] = Diff(0, h, acc=6), 2 * np.cos(2.0) + 3
        return np.abs(PDE(L, f, bc).solve(**kwargs) - exact).max()

    sizes = (21, 41, 81, 161)
    assert np.all(np.abs(_orders([solve(n) for n in sizes]) - 2) < 0.15)
    assert np.all(_orders([solve(n, correct=4) for n in sizes]) > 3.8)


def _neumann_problem(n):
    x = np.linspace(0, 2 * np.pi, n)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = Diff(0, h, acc=4), 0
    bc[-1] = Diff(0, h, acc=4), 0
    return PDE(Diff(0, h) ** 2, -np.cos(x), bc), np.cos(x)


def test_defect_correction_with_pin_and_initial_guess():
    errors = []
    for n in (33, 65, 129):
        pde, exact = _neumann_problem(n)
        u = pde.solve(correct=4, pin=(n // 2, exact[n // 2]))
        errors.append(np.abs(u - exact).max())
    assert np.all(_orders(errors) > 3.9)

    n = 33
    pde, exact = _neumann_problem(n)
    u = pde.solve(correct=4, pin=(n // 2, exact[n // 2]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        v = pde.solve(
            "gmres",
            correct=4,
            pin=(n // 2, exact[n // 2]),
            x0=u,
            rtol=1e-12,
            restart=100,
        )
    np.testing.assert_allclose(v, u, atol=1e-8)


def test_defect_correction_warns_about_missing_conditions():
    x = np.linspace(0, 1, 21)
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    pde = PDE(Diff(0, x[1] - x[0]) ** 2, np.ones_like(x), bc)
    with pytest.warns(RuntimeWarning, match="singular"):
        pde.solve(correct=4)


def test_defect_correction_rejects_unsuitable_requests():
    pde, _ = _poisson(9)
    for correct, message in [
        (3, "even accuracy order higher"),
        (2, "even accuracy order higher"),
        (True, "even accuracy order"),
        (4.0, "even accuracy order"),
    ]:
        with pytest.raises(ValueError, match=message):
            pde.solve(correct=correct)
    with pytest.raises(ValueError, match="matrix_free"):
        pde.solve("gmres", correct=4, matrix_free=True)
    with pytest.raises(ValueError, match="solver_options"):
        pde.solve(correct=4, rtol=1e-8)

    x = np.linspace(0, 1, 9)
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0
    with pytest.raises(ValueError, match="has none"):
        PDE(3 * Identity(), np.ones_like(x), bc).solve(correct=4)
    compact = Diff(0, x[1] - x[0], compact=3, acc=4) ** 2
    with pytest.raises(ValueError, match="compact"):
        PDE(compact, np.ones_like(x), bc).solve(correct=6)

    periodic = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    d2 = Diff(0, periodic[1] - periodic[0], periodic=True) ** 2
    pbc = BoundaryConditions(periodic.shape)
    with pytest.raises(ValueError, match="needs no correction"):
        PDE(d2, np.sin(periodic), pbc).solve("fft", correct=4, pin=(0, 0.0))

    system = BlockOperator([[Diff(0, x[1] - x[0]) ** 2, None], [None, Identity()]])
    with pytest.raises(ValueError, match="systems"):
        PDE(system, (np.ones_like(x), np.ones_like(x)), (bc, bc)).solve(correct=4)


def test_defect_correction_leaves_the_operator_unchanged():
    pde, _ = _poisson(9)
    pde.solve(correct=4)
    assert all(leaf.acc == 2 for leaf in pde.lhs._diff_leaves())
