"""A script that uses the public interface as a user would.

It is not run, but checked with mypy against the installed package (see the
job "typing" in .github/workflows/check.yml): correct calls must pass, and
each line marked with "type: ignore" must be reported as an error.
"""

from __future__ import annotations

from typing import Any, assert_type

import numpy as np

from findiff import (
    ENO,
    PDE,
    PML,
    SBP,
    TVD,
    WENO,
    Biharmonic,
    BlockOperator,
    BoundaryConditions,
    ButcherTableau,
    CellBoundaryConditions,
    Convection,
    CurvilinearGrid,
    CylindricalGrid,
    Diff,
    DirectionalDerivative,
    Dissipation,
    DivGrad,
    EmbeddedDomain,
    ErrorEstimate,
    FastPoisson,
    Filter,
    FractionalDiff,
    Gradient,
    GridOperator,
    Hessian,
    Identity,
    Interpolation,
    Jacobian,
    Laplacian,
    MehrstellenLaplacian,
    Multigrid,
    NonlinearPDE,
    PolarGrid,
    SphericalGrid,
    StencilSet,
    TimeDependentPDE,
    VectorLaplacian,
    calculus,
    coefficients,
    richardson,
)
from findiff.analysis import (
    ErrorTerm,
    courant_number,
    leading_error_term,
    modified_equation,
    modified_wavenumber,
    resolving_efficiency,
    stability_function,
    stable_time_step,
    symbol,
)
from findiff.coefs import optimized_coefficients
from findiff.fractional import fractional_weights
from findiff.ivp import MOLSolution
from findiff.operators import Expression

x = np.linspace(0, 1, 21)
dx = float(x[1] - x[0])
f = np.sin(x)

# derivatives
d_dx = Diff(0, dx, acc=4)
assert_type(d_dx(f), np.ndarray)
assert_type(d_dx.estimate_error(f), ErrorEstimate)
assert_type(d_dx**2 + 2 * d_dx - d_dx / 2, Expression)
Diff(0, x, periodic=False, boundary="centered")
Diff(-1, dx, compact=3, acc=4)
Diff(0, dx, compact=3, acc=6, to="midpoints")

# staggered grids
d_mid = Diff(0, dx, acc=4, to="midpoints")
assert_type(d_mid(f), np.ndarray)
assert_type(d_mid.output_shape(f.shape), tuple[int, ...])
assert_type(d_mid.estimate_error(f), ErrorEstimate)
assert_type(d_mid.stencil(f.shape), StencilSet)
assert_type(Diff(0, dx, compact=3).estimate_error(f), ErrorEstimate)
assert_type(Interpolation(0, acc=4, to="nodes")(f[:-1]), np.ndarray)

# upwind and WENO
assert_type(Diff(0, dx, acc=3, upwind=-1.0)(f), np.ndarray)
assert_type(Diff(0, dx, upwind=np.cos(x))(f), np.ndarray)
assert_type(WENO(0, dx, periodic=True)(f), np.ndarray)
WENO(0, dx, flux=lambda u: u**2 / 2, speed=lambda u: u)
assert_type(ENO(0, dx, order=2)(f), np.ndarray)
assert_type(TVD(0, dx, limiter="MC")(f), np.ndarray)
TVD(0, dx, limiter=lambda r: np.maximum(0, np.minimum(1, r)), upwind=-1)

# vector calculus
laplace = Laplacian(h=[dx, dx], acc=4)
assert_type(laplace + d_dx, Expression)
Gradient(h=[dx, dx])

# boundary value problems
bc = BoundaryConditions((21,))
bc.set_boundary(0)
bc[0] = 1.0
bc[-1] = (d_dx, 0.0)
assert_type(PDE(d_dx**2, np.zeros(21), bc).solve(), np.ndarray)

# time-dependent problems
pde = TimeDependentPDE(d_dx**2, f, bc, np.linspace(0, 1, 5))
solution = pde.solve(method="crank-nicolson", store_every=1)
if isinstance(solution, MOLSolution):
    assert_type(solution.u, np.ndarray)
    assert_type(solution.final, np.ndarray)

pde.solve(method="rk4", filter=lambda u: u)
pde.solve(method="ssprk3")

# nonlinear problems
d2 = Diff(0, dx) ** 2
nonlinear = NonlinearPDE(
    lambda u: d2(u) + np.exp(u), 0.0, bc, jacobian=lambda u: d2 + np.exp(u) * Identity()
)
assert_type(nonlinear.solve(np.zeros(21), tol=1e-8, maxiter=20), np.ndarray)
assert_type(nonlinear.residual_norms, list[float])
NonlinearPDE(lambda u: d2(u) - u**3, np.zeros(21), bc, sparsity=d2)
TimeDependentPDE(
    lambda u, t: d2(u) + u * (1 - u), f, bc, np.linspace(0, 1, 5), sparsity=d2
).solve(method="backward-euler", newton_tol=1e-8, newton_maxiter=10)

# IMEX, ADI and the integrators of SciPy
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5), explicit=lambda u: u * (1 - u)).solve(
    method="imex-rk2"
)
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(method="adi")
TimeDependentPDE(d2, f, bc, [0.0, 1.0]).solve(method="BDF", rtol=1e-8, atol=1e-10)
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(method="bdf4")
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(method="leapfrog", asselin=0.05)
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(asselin="strong")  # type: ignore[arg-type]

# fast solvers with the FFT
fast = FastPoisson((21, 21), 0.05, bc=("dirichlet", "periodic"))
assert_type(fast.solve(np.zeros((21, 21)), boundary=1.0), np.ndarray)
assert_type(fast.eigenvalues, np.ndarray)
FastPoisson((21, 21), 0.05, bc=0)  # type: ignore[arg-type]
PDE(d2, f, bc).solve(solver="fft")
PDE(d2, f, bc).solve(solver="gmres", preconditioner="fft")

# matrix-free operators
assert_type(d2.adjoint(), Expression)
assert_type(d2.adjoint()(np.zeros(21)), np.ndarray)
operator = d2.aslinearoperator((21,))
assert_type(operator.matvec(np.zeros(21)), Any)
assert_type(fast.aslinearoperator().matvec(np.zeros(21 * 21)), Any)
PDE(d2, f, bc).solve(solver="gmres", matrix_free=True)
d2.aslinearoperator()  # type: ignore[call-arg]

# Richardson extrapolation and defect correction
assert_type(richardson(np.zeros(3), np.zeros(5), 2), Any)
richardson(1.0, 2.0, order=2, ratio=3)
PDE(d2, f, bc).solve(correct=4)
richardson(np.zeros(3), np.zeros(5))  # type: ignore[call-arg]
PDE(d2, f, bc).solve(correct="high")  # type: ignore[arg-type]

# further Runge-Kutta methods and Butcher tableaux
heun = ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5])
assert_type(heun.order, int)
assert_type(heun.stages, int)
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(method="ssprk104")
TimeDependentPDE(d2, f, bc, np.linspace(0, 1, 5)).solve(method=heun)
assert_type(stable_time_step(d_dx**2, 21, heun), float)
ButcherTableau([[0, 0], [1, 0]])  # type: ignore[call-arg]

# perfectly matched and absorbing layers
layer = PML([x, x], width=0.2)
assert_type(layer.laplacian(5.0), Expression)
assert_type(layer.damping(speed=2.0), np.ndarray)
assert_type(layer.interior, np.ndarray)
TimeDependentPDE(
    d2, f, bc, [0.0, 0.1], v0=np.zeros_like(f), damping=PML(x, width=0.2).damping()
)

# multigrid
poisson = PDE(Diff(0, dx) ** 2, f, bc)
poisson.solve(solver="multigrid", rtol=1e-10, smoother="gauss-seidel", cycle="W")
poisson.solve(solver="gmres", preconditioner="multigrid")
multigrid = Multigrid(Diff(0, dx).matrix(x.shape), x.shape, rows=[0, 20])
assert_type(multigrid.solve(f, rtol=1e-6), np.ndarray)
assert_type(multigrid.cycle(f), np.ndarray)
assert_type(multigrid.grids, list[tuple[int, ...]])
assert_type(multigrid.residual_norms, list[float])
multigrid.aslinearoperator()
second = Diff(0, dx, acc=4) ** 2
low = Diff(0, dx) ** 2
multigrid = Multigrid(
    second.matrix(x.shape), x.shape, approximation=low.matrix(x.shape)
)
assert_type(multigrid.solve(f, maxiter=50), np.ndarray)

# the calculus of finite differences
table = calculus.DifferenceInterpolation(f, x0=0.0, h=dx, formula="bessel", degree=3)
assert_type(table(0.5), np.ndarray)
assert_type(calculus.gregory_weights(5, order=2), np.ndarray)
calculus.gregory(f, h=dx, order=4)
assert_type(
    calculus.stencil(calculus.operator_series("D**2", "delta", 4)), dict[Any, Any]
)

# filters and the Mehrstellen Laplacian
filt = Filter(0, acc=8, alpha=0.45, periodic=True)
Filter(0, acc=6, kind="shapiro", strength=0.5)
assert_type(Filter(0, kind="bogey-bailly", periodic=True)(f), np.ndarray)
damping = Dissipation(0, h=dx, order=6, strength=0.5, periodic=True)
assert_type(damping(f), np.ndarray)
TimeDependentPDE(
    -1 * Diff(0, dx, periodic=True) + damping, f, None, np.linspace(0, 1, 5)
)
assert_type(filt(f), np.ndarray)
assert_type(filt.transfer_function(np.linspace(0, np.pi, 5)), np.ndarray)
mehrstellen = MehrstellenLaplacian(h=[dx, dx], periodic=[True, False])
assert_type(mehrstellen.rhs(np.zeros((5, 5))), np.ndarray)
assert_type(mehrstellen + 1, Expression)

# periodic non-uniform and curvilinear grids
theta = np.linspace(0, 6, 20)
Diff(0, theta, period=2 * np.pi, acc=4)
R, PHI = np.meshgrid(np.linspace(1, 2, 9), theta, indexing="ij")
curved = CurvilinearGrid([R * np.cos(PHI), R * np.sin(PHI)], periodic=[False, True])
assert_type(curved.diff(0), Expression)
assert_type(curved.laplacian(), Expression)
assert_type(curved.gradient(R), np.ndarray)
assert_type(curved.divergence([R, PHI]), np.ndarray)

# embedded boundaries
xs = np.linspace(-1.5, 1.5, 13)
domain = EmbeddedDomain([xs, xs], lambda X, Y: X**2 + Y**2 - 1, boundary=1.0)
assert_type(domain.laplacian(), Expression)
assert_type(domain.diff(0, order=2), Expression)
assert_type(domain.solve(domain.laplacian(), 4), np.ndarray)
assert_type(domain.boundary_terms(domain.laplacian()), np.ndarray)
assert_type(domain.boundary_conditions(), BoundaryConditions)

# summation-by-parts operators with penalties
sbp = SBP(41, h=0.025, acc=4)
penalty = sbp.inflow("left", lambda t: np.sin(t), speed=1.0) + sbp.neumann("right", 0.0)
assert_type(sbp.diff(2), Expression)
assert_type(sbp.norm, np.ndarray)
assert_type(penalty.source(0.5), np.ndarray)
TimeDependentPDE(
    -sbp.diff() + penalty, np.zeros(41), None, [0.0, 0.1], source=penalty.source
)

# fractional derivatives
half = FractionalDiff(0, 0.5, h=dx, kind="caputo", acc=3, exponents=[0, 0.5, 1])
assert_type(half(f), np.ndarray)
assert_type(half + Identity(), Expression)
assert_type(fractional_weights(0.5, 10, acc=2), np.ndarray)

coefficients(deriv=1, acc=2)
coefficients(0, offsets=[-1.5, -0.5, 0.5, 1.5], symbolic=True)
coefficients(1, offsets=np.array([-1, 0, 1]))

# wrong calls
coefficients(0, offsets=0.5)  # type: ignore[arg-type]
FractionalDiff(0, 0.5, h=dx, shifted="yes")  # type: ignore[arg-type]
Diff(0, dx, acc="high")  # type: ignore[arg-type]
PDE(d_dx, np.zeros(21))  # type: ignore[call-overload]
bc.set_boundary()  # type: ignore[call-arg]

# analysis of schemes
assert_type(modified_wavenumber(d_dx, np.linspace(0, np.pi, 5)), np.ndarray)
symbol(d_dx**2 + Diff(1, dx) ** 2, (np.zeros(3), np.ones(3)))
assert_type(stability_function("rk4")(-1.0), Any)
assert_type(stable_time_step(d_dx**2, 21, "forward-euler"), float)
assert_type(courant_number(np.ones(3), 0.1, dx), float)
assert_type(leading_error_term(d_dx), ErrorTerm)
assert_type(modified_equation(-d_dx, "rk4", 0.01), dict[int, complex])
assert_type(resolving_efficiency(Diff(0, dx, acc=4, optimized=7), tol=0.01), float)
assert_type(optimized_coefficients(1, [-3, -2, -1, 0, 1, 2, 3], 4), dict[Any, Any])

# conservative form
div_grad = DivGrad(1 + np.arange(21.0), h=dx, average="harmonic")
assert_type(div_grad(f), np.ndarray)
DivGrad([np.ones(20)], coords=[np.linspace(0, 1, 21)], acc=4)
convection = Convection(
    [np.ones((21, 21)), 0.5], h=(dx, dx), form="skew", periodic=True
)
assert_type(convection.matrix((21, 21)), Any)
TimeDependentPDE(
    -1 * Convection(1.0, h=dx, periodic=True), f, None, np.linspace(0, 1, 11)
)

# more vector calculus
X2, Y2 = np.meshgrid(x, x, indexing="ij")
assert_type(Hessian(h=[dx, dx], acc=4)(X2 * Y2), np.ndarray)
assert_type(Jacobian(h=[dx, dx])([X2, Y2, X2 * Y2]), np.ndarray)
assert_type(VectorLaplacian(h=[dx, dx])(np.array([X2, Y2])), np.ndarray)
VectorLaplacian(h=[dx, dx]).matrix(X2.shape, components=3)
assert_type(DirectionalDerivative([1.0, X2], h=[dx, dx])(X2), np.ndarray)
assert_type(Biharmonic(h=[dx, dx], acc=4)(X2**2 * Y2**2), np.ndarray)
Biharmonic(coords=[x]).matrix(x.shape)

# systems of equations
system = BlockOperator([[d_dx**2, -1], [1, d_dx**2]])
assert_type(system((f, f)), tuple[np.ndarray, ...])
system.matrix([x.shape, x.shape])
bc_u = BoundaryConditions(x.shape)
bc_u[0] = 0
bc_u[-1] = 0
assert_type(PDE(system, (f, f), (bc_u, bc_u)).solve(), tuple[np.ndarray, ...])
assert_type(PDE(d_dx**2, f, bc_u).solve(), np.ndarray)
assert_type(
    (system - 2 * system).eigs([x.shape, x.shape], k=2, bcs=[bc_u, bc_u])[0], np.ndarray
)
PDE(system, (f, f), bc_u)  # type: ignore[call-overload]
assert_type(
    PDE(system, (f, f), (bc_u, bc_u)).solve(pin=(1, 3, 0.0)), tuple[np.ndarray, ...]
)
assert_type(PDE(d_dx**2, f, bc_u).solve(pin=[(3, 0.0), (4, 1.0)]), np.ndarray)
PDE(d_dx**2, f, bc_u).solve(pin=3)  # type: ignore[arg-type]

# time-dependent systems
wave = BlockOperator([[None, 1], [d_dx**2, None]])
waves = TimeDependentPDE(wave, (f, f), (bc_u, bc_u), np.linspace(0, 1, 5))
assert_type(waves.solve(), tuple[np.ndarray, ...] | MOLSolution[tuple[np.ndarray, ...]])
stored = waves.solve(store_every=1)
if isinstance(stored, MOLSolution):
    assert_type(stored.final, tuple[np.ndarray, ...])
TimeDependentPDE(
    lambda fields: (fields[1], d_dx**2 * fields[0]),
    (f, f),
    (bc_u, None),
    [0.0, 0.1],
    mass=(1, 0),
).solve("backward-euler")
TimeDependentPDE(wave, f, (bc_u, bc_u), [0.0, 0.1])  # type: ignore[call-overload]

# cell-centered grids
faces = np.linspace(0, 1, 11)
d_cells = Diff(0, faces, location="cells")
cell_bc = CellBoundaryConditions(10)
cell_bc.dirichlet(0, 0, 1.0)
cell_bc.neumann(0, -1, np.zeros(()))
assert_type(cell_bc.apply(d_cells**2, np.ones(10)), np.ndarray)
cell_matrix, cell_rhs = cell_bc.matrix(DivGrad(1.0, h=0.1, location="cells"))
assert_type(cell_rhs, np.ndarray)
assert_type(PDE(d_cells**2, np.ones(10), cell_bc).solve(), np.ndarray)
cell_bc.dirichlet(0, "left", 1.0)  # type: ignore[arg-type]

# polar, cylindrical and spherical coordinates
disk = PolarGrid.disk(1.0, n_r=8, n_phi=16, acc=4)
assert_type(disk.laplacian(), GridOperator)
assert_type(disk.laplacian()(disk.X), np.ndarray)
assert_type(disk.gradient(disk.X), np.ndarray)
assert_type(disk.divergence([disk.X, disk.Y]), np.ndarray)
assert_type(disk.curl([disk.X, disk.Y]), np.ndarray)
assert_type(disk.diff("phi", 2), GridOperator)
pipe = CylindricalGrid.cylinder(1.0, 8, 16, np.linspace(0, 1, 5))
assert_type(pipe.curl([pipe.X, pipe.Y, pipe.Z]), np.ndarray)
sphere = SphericalGrid(np.linspace(1, 2, 5), 8, 16, acc=2)
assert_type(SphericalGrid.ball(1.0, 8, 8, 16).laplacian(), GridOperator)
assert_type(sphere.gradient(sphere.R), np.ndarray)
disk.diff(1.5)  # type: ignore[arg-type]

# grid generation
from findiff.grids import (  # noqa: E402
    chebyshev_nodes,
    geometric,
    tanh_stretched,
    transfinite,
)

assert_type(tanh_stretched(0, 1, 11, strength=2, cluster="start"), np.ndarray)
assert_type(geometric(0, 1, 11, ratio=1.1), np.ndarray)
assert_type(chebyshev_nodes(-1, 1, 11), np.ndarray)
assert_type(transfinite([0, 1], [1, 2], [0, 1], [1, 2]), list[np.ndarray])

# derivatives of functions
from findiff import derivative  # noqa: E402
from findiff.functions import (  # noqa: E402
    DerivativeResult,
    gradient,
    hessian,
    jacobian,
)

assert_type(derivative(np.sin, 1.0), DerivativeResult)
assert_type(derivative(np.exp, np.linspace(0, 1, 5), n=2, acc=4).value, Any)
assert_type(derivative(np.exp, 1.0, method="complex", step=1e-30), DerivativeResult)
assert_type(
    gradient(lambda v: v[0] * v[1], [1.0, 2.0], richardson=True), DerivativeResult
)
assert_type(jacobian(lambda v: v, [1.0, 2.0]).error, Any)
assert_type(hessian(lambda v: v[0] ** 2, [1.0], acc=4), DerivativeResult)
derivative(np.sin, 1.0, acc="high")  # type: ignore[arg-type]

# derivatives of noisy data
from findiff import SmoothDiff, tikhonov_derivative, tv_derivative  # noqa: E402
from findiff.coefs import least_squares_coefficients  # noqa: E402

smooth = SmoothDiff(0, 0.1, window=11, degree=3, deriv=1)
assert_type(smooth(np.ones(20)), np.ndarray)
assert_type(smooth.noise_gain, float)
assert_type(
    SmoothDiff(0, np.linspace(0, 1, 20), periodic=False) + Diff(0, 0.1), Expression
)
assert_type(least_squares_coefficients(1, [-2, -1, 0, 1, 2], degree=2), dict[Any, Any])
assert_type(tikhonov_derivative(np.ones(10), 0.1, alpha=1e-3), np.ndarray)
assert_type(tv_derivative(np.ones(10), 0.1, 1e-3, iterations=50, tol=1e-8), np.ndarray)
tv_derivative(np.ones(10), 0.1, 1e-3, iterations="many")  # type: ignore[arg-type]

# dimensions by name, for xarray DataArrays
assert_type(Diff("x"), Diff)
assert_type(Diff("lat", 0.25, acc=4) ** 2 + Diff("lon"), Expression)
Diff(1.5)  # type: ignore[arg-type]
