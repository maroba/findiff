"""
findiff is a Python package for finite difference numerical derivatives
and partial differential equations in any number of dimensions.

Features:

- Differentiate arrays of any number of dimensions along any axis with any desired accuracy order
- Accurate treatment of grid boundary
- Includes standard operators from vector calculus like gradient, divergence, curl,
  Hessian, Jacobian, directional derivative and biharmonic operator
- Diffusion and convection operators in conservative form
- Explicit filters (Shapiro, Bogey and Bailly) and artificial dissipation (Kreiss and Oliger)
- Can handle uniform and non-uniform grids
- Can handle arbitrary linear combinations of derivatives with constant and variable coefficients
- Fully vectorized for speed
- Calculate raw finite difference coefficients for any order and accuracy for uniform and non-uniform grids, and interpolation weights
- Generate matrix representations of arbitrary linear differential operators
- Solve partial differential equations with Dirichlet, Neumann or Robin boundary conditions,
  also systems of equations for several fields
- Generate differential operators for generic stencils
- Analyze schemes: symbol, modified wavenumber, stable time steps, truncation error and modified equation
- Works with xarray DataArrays (dimensions by name, grids from coordinates) and, chunk by chunk,
  with dask arrays
- Derivatives of noisy data: Savitzky-Golay operators, Tikhonov and total variation regularization
- Derivatives, gradients, Jacobians and Hessians of Python functions, with a step chosen to
  balance truncation and round-off, error estimates, Ridders' extrapolation and the complex step
- Create symbolic representations of finite difference schemes
- Version 0.11.*: Completely remodeled API (backward compatibility is maintained, though)
- Version 0.12.*: Periodic boundary conditions for differential operators and PDEs
- Version 0.13.*: Compact finite difference schemes for interior and boundary points
- Version 0.14.*: Time-dependent PDEs, eigenvalue problems, iterative solvers, error estimation, GPU / JAX / CuPy backends
- Version 0.15.*: Compact schemes on non-uniform grids, optimal and spectral-like compact schemes
- Version 0.16.*: Wave equations, time-dependent boundary values and sources, stable high-order operators
- Version 0.17.*: Staggered grids, upwind, TVD, ENO and WENO schemes, compact filters, Mehrstellen Laplacian,
  periodic non-uniform, curvilinear and cell-centered grids, polar, cylindrical and
  spherical coordinates, grid generation, embedded boundaries, summation-by-parts
  operators with SAT boundary conditions, nonlinear problems with Newton's method, more time
  integrators (multistep, strong-stability-preserving and low-storage Runge-Kutta methods,
  Butcher tableaux), absorbing layers, multigrid, fast Poisson solvers (FFT),
  matrix-free operators and adjoints, Richardson extrapolation and defect correction, the
  calculus of finite differences, fractional derivatives, derivatives of functions and of
  noisy data, xarray and dask arrays
"""

__version__ = "0.17.1"


from .cells import CellBoundaryConditions
from .coefs import coefficients
from .compact import CompactScheme
from .compatible import Coef, Coefficient, FinDiff, Id
from .conservative import Convection, DivGrad
from .coordinates import CylindricalGrid, GridOperator, PolarGrid, SphericalGrid
from .curvilinear import CurvilinearGrid
from .embedded import EmbeddedDomain
from .extrapolation import richardson
from .fast_poisson import FastPoisson
from .filters import Dissipation, Filter
from .findiff import GridSizeError
from .fractional import FractionalDiff
from .functions import derivative
from .interface import Diff, Interpolation
from .ivp import MOLSolution, TimeDependentPDE
from .mehrstellen import MehrstellenLaplacian
from .multigrid import Multigrid
from .nonlinear import NonlinearPDE
from .operators import ErrorEstimate, Identity
from .pde import PDE, BoundaryConditions
from .pml import PML
from .runge_kutta import ButcherTableau
from .sbp import SBP
from .smoothing import SmoothDiff, tikhonov_derivative, tv_derivative
from .stencils import Stencil, StencilSet
from .systems import BlockOperator
from .vector import (
    Biharmonic,
    Curl,
    DirectionalDerivative,
    Divergence,
    Gradient,
    Hessian,
    Jacobian,
    Laplacian,
    VectorLaplacian,
)
from .weno import ENO, TVD, WENO

__all__ = [
    "BlockOperator",
    "CellBoundaryConditions",
    "CylindricalGrid",
    "GridOperator",
    "PolarGrid",
    "SphericalGrid",
    "ButcherTableau",
    "coefficients",
    "CompactScheme",
    "CurvilinearGrid",
    "Coef",
    "Coefficient",
    "Convection",
    "DivGrad",
    "Dissipation",
    "ErrorEstimate",
    "FastPoisson",
    "richardson",
    "derivative",
    "SmoothDiff",
    "tikhonov_derivative",
    "tv_derivative",
    "FinDiff",
    "Filter",
    "FractionalDiff",
    "GridSizeError",
    "Id",
    "Diff",
    "EmbeddedDomain",
    "Interpolation",
    "Identity",
    "MOLSolution",
    "Multigrid",
    "PDE",
    "PML",
    "NonlinearPDE",
    "BoundaryConditions",
    "TimeDependentPDE",
    "Stencil",
    "StencilSet",
    "SymbolicDiff",
    "SymbolicMesh",
    "Biharmonic",
    "Curl",
    "DirectionalDerivative",
    "Divergence",
    "Gradient",
    "Hessian",
    "Jacobian",
    "Laplacian",
    "MehrstellenLaplacian",
    "VectorLaplacian",
    "SBP",
    "ENO",
    "TVD",
    "WENO",
]


# The symbolic classes need sympy, whose import takes a noticeable part of
# the time to import findiff. They are loaded on first access.
_LAZY = {"SymbolicDiff": "symbolic", "SymbolicMesh": "symbolic"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module("." + _LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(__all__))
