# <img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/findiff_logo.png" width="100px"> findiff

[![PyPI version](https://img.shields.io/pypi/v/findiff.svg)](https://pypi.org/project/findiff/)
[![Python versions](https://img.shields.io/pypi/pyversions/findiff.svg)](https://pypi.org/project/findiff/)
[![build](https://github.com/maroba/findiff/actions/workflows/check.yml/badge.svg)](https://github.com/maroba/findiff/actions/workflows/check.yml)
[![Coverage](https://img.shields.io/codecov/c/github/maroba/findiff/master.svg)](https://codecov.io/gh/maroba/findiff)
[![Doc Status](https://github.com/maroba/findiff/actions/workflows/docs.yml/badge.svg)](https://maroba.github.io/findiff/)
[![PyPI downloads](https://img.shields.io/pypi/dm/findiff.svg)](https://pypi.org/project/findiff/)
[![Downloads](https://static.pepy.tech/personalized-badge/findiff?period=total&units=international_system&left_color=black&right_color=blue&left_text=Downloads)](https://pepy.tech/project/findiff)

**Finite difference derivatives for NumPy arrays: any order, any accuracy, any number of
dimensions.**

<p align="center">
  <img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/derivatives.png" width="840" alt="A function on a two-dimensional grid and three of its derivatives">
</p>
<p align="center">
  <em>A function on a grid and three of its derivatives. Each one is a line of code.</em>
</p>

## Quick Start

```
pip install --upgrade findiff
```

```python
import numpy as np
from findiff import Diff

x = y = np.linspace(-3, 3, 200)
dx = dy = x[1] - x[0]
X, Y = np.meshgrid(x, y, indexing="ij")
f = np.sin(2 * X) * np.cos(Y) * np.exp(-(X**2 + Y**2) / 4)

d_dx = Diff(0, dx)  # the derivative along axis 0
d_dy = Diff(1, dy)  # the derivative along axis 1

df_dx = d_dx(f)
d2f_dxdy = (d_dx * d_dy)(f)
laplace_f = (d_dx**2 + d_dy**2)(f)
```

`Diff` is a first derivative along one axis. Everything else is built from it with `+`, `*` and
`**`, the way you write the math, also with coefficients that vary over the grid. This is
`2x ∂³/∂x²∂z + 3 sin(y) z² ∂³/∂x∂y²` in three dimensions:

```python
x = y = z = np.linspace(0, 1, 40)
dx = dy = dz = x[1] - x[0]
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
f = np.sin(X) * np.cos(Y) * Z**2

L = (
    2 * X * Diff(0, dx) ** 2 * Diff(2, dz)
    + 3 * np.sin(Y) * Z**2 * Diff(0, dx) * Diff(1, dy) ** 2
)
result = L(f, acc=4)  # fourth order accurate
```

## Features

* **Derivatives** of any order along any axis of an array with any number of dimensions
* **Any even accuracy order**, kept up to the boundary of the grid by one-sided stencils
* **Grids**: uniform, non-uniform, periodic (also non-uniform), staggered, cell-centered (finite
  volumes, with conditions on the faces) and curvilinear; polar, cylindrical and spherical
  coordinates through the origin and the poles; stretched, geometric and Chebyshev grids and
  grids from their boundary curves;
  domains with curved boundaries embedded in rectangular grids
* **Operators**: arbitrary linear combinations of derivatives with constant or variable
  coefficients; gradient, divergence, curl, Laplacian, Hessian, Jacobian, directional derivative
  and biharmonic operator; diffusion with a jumping coefficient
  and convection in conservative form
* **Compact finite differences** with spectral-like resolution, dispersion-optimized stencils
  (Tam and Webb), compact and explicit **filters** and artificial dissipation;
  **upwind**, **TVD** (flux limiters), **ENO** and **WENO** schemes for advection and shocks; the fourth-order **Mehrstellen**
  Laplacian
* **Building blocks**: raw finite difference coefficients and interpolation weights, sparse matrix representations,
  custom stencils and symbolic schemes, and the classical calculus of finite differences
  (operator series, Newton and Stirling interpolation, Gregory's formula, Euler-Maclaurin)
* **Analysis of schemes**: symbol and modified wavenumber (dispersion and dissipation), stable
  time steps and Courant numbers, leading truncation error terms and modified equations
* **Noisy data**: derivatives from local least squares polynomials (Savitzky-Golay) as an
  operator, on uniform and non-uniform grids, and derivatives regularized by Tikhonov's penalty
  or the total variation, which keeps jumps sharp
* **Derivatives of functions**: `derivative` of a Python function at any point, and its
  gradient, Jacobian and Hessian, with a step chosen to balance truncation and round-off, an
  error estimate, Ridders' extrapolation and the complex step
* **Error control**: error estimates from two accuracy orders, Richardson extrapolation from two
  grids, and defect correction to a higher order
* **Fractional derivatives** of Grünwald-Letnikov, Riemann-Liouville, Caputo and Riesz type, of
  accuracy order up to 6
* **xarray and dask**: `Diff("x")` differentiates a DataArray along the dimension `"x"` with the
  grid from its coordinate; dask arrays are differentiated chunk by chunk, lazily, with the same
  result as for the whole array
* **GPU**: operators accept JAX and CuPy arrays and work with `jax.jit`
* Fully vectorized and typed; depends on NumPy, SciPy and SymPy only
* On top of that, a solver for differential equations: linear boundary value, eigenvalue and
  time-dependent problems, also systems of equations for several fields such as the Stokes
  equations on staggered grids or reaction-diffusion systems, with summation-by-parts operators
  that are stable for any order, nonlinear problems with Newton's method, multistep
  (Adams-Bashforth, BDF, leapfrog), strong-stability-preserving and low-storage Runge-Kutta,
  IMEX, ADI and adaptive (SciPy) time integrators, perfectly
  matched layers for waves, and multigrid, FFT and matrix-free solvers for large elliptic problems

Is *findiff* the right tool for your problem?
[When to use findiff](https://maroba.github.io/findiff/comparison.html) compares it with
`numpy.gradient`, automatic differentiation and other packages.

## Gallery

<p align="center">
  <a href="https://maroba.github.io/findiff/gallery/critical_points.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/critical_points_preview.png" width="32%" alt="Critical points of a landscape"></a>
  <a href="https://maroba.github.io/findiff/gallery/field_lines.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/field_lines_preview.png" width="32%" alt="Field lines of three charges"></a>
  <a href="https://maroba.github.io/findiff/gallery/vortices.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/vortices_preview.png" width="32%" alt="Vortices in a flow"></a>
  <a href="https://maroba.github.io/findiff/gallery/kepler.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/kepler_preview.png" width="32%" alt="Acceleration of a planet from its orbit"></a>
  <a href="https://maroba.github.io/findiff/gallery/stencils.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/stencils_preview.png" width="32%" alt="Stencils at the boundary"></a>
  <a href="https://maroba.github.io/findiff/gallery/drum.html"><img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/drum_preview.png" width="32%" alt="Vibration modes of a drum"></a>
</p>

The [gallery](https://maroba.github.io/findiff/gallery.html) has these and more examples, each
with the picture, an explanation and the complete program: accuracy orders, error estimates,
non-uniform grids, compact schemes, curvature, edges in an image, polar coordinates and more.

## Documentation

The documentation is at **https://maroba.github.io/findiff/**:

* [Getting started](https://maroba.github.io/findiff/getting-started/index.html)
* [Gallery](https://maroba.github.io/findiff/gallery.html) of examples with pictures and code
* [User guide](https://maroba.github.io/findiff/guides/index.html) with a page for every
  feature
* [API reference](https://maroba.github.io/findiff/api/index.html)
* [Changelog](https://github.com/maroba/findiff/blob/master/CHANGES.md)

The rest of this page is a short tour.

## Derivatives

The accuracy order is second by default. Set it when you define the operator or when you apply
it. Higher derivatives are powers of `Diff`:

```python
x = np.linspace(0, 2 * np.pi, 50)
dx = x[1] - x[0]
f = np.sin(x)

d2_dx2 = Diff(0, dx) ** 2

abs(d2_dx2(f) + np.sin(x)).max()         # 2.1e-03
abs(d2_dx2(f, acc=6) + np.sin(x)).max()  # 1.7e-06
```

At the boundary of the grid *findiff* switches to one-sided stencils of the same accuracy order,
so the order holds for the whole array. For comparison: applying `numpy.gradient` twice gives an
error of 9.6e-02 on this grid.

For a periodic axis or a non-uniform grid, say so in the definition:

```python
d_dx = Diff(0, dx, periodic=True)

x_nonuniform = np.pi * (1 - np.cos(np.linspace(0, np.pi, 50)))
d_dx = Diff(0, x_nonuniform)  # pass the coordinates instead of the spacing
```

The operators of vector calculus are available as shortcuts:

```python
from findiff import Curl, Divergence, Gradient, Laplacian

x = y = z = np.linspace(0, 1, 40)
h = x[1] - x[0]
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
f = np.sin(X) * np.cos(Y) * Z**2

grad_f = Gradient(h=[h, h, h])(f)        # shape (3, 40, 40, 40)
laplace_f = Laplacian(h=[h, h, h])(f)
curl_grad_f = Curl(h=[h, h, h])(grad_f)  # zero up to rounding errors
```

## Building Blocks

### Finite Difference Coefficients

The raw coefficients for any derivative and accuracy order, as floats or exact fractions:

```python
import findiff

findiff.coefficients(deriv=2, acc=4, symbolic=True)["center"]
# {'coefficients': [-1/12, 4/3, -5/2, 4/3, -1/12], 'offsets': [-2, -1, 0, 1, 2], 'accuracy': 4}

findiff.coefficients(deriv=2, offsets=[-2, 1, 0, 2, 3, 4, 7], symbolic=True)
# {'coefficients': [187/1620, -122/27, 9/7, 103/20, -13/5, 31/54, -19/2835],
#  'offsets': [-2, 1, 0, 2, 3, 4, 7], 'accuracy': 5}
```

### Matrix Representation

Every operator has a sparse matrix representation, which is the starting point for your own
solvers:

```python
matrix = (Diff(0, 1.0) ** 2).matrix((6,))  # a SciPy sparse matrix
matrix.toarray()
# [[ 2. -5.  4. -1.  0.  0.]
#  [ 1. -2.  1.  0.  0.  0.]
#  [ 0.  1. -2.  1.  0.  0.]
#  [ 0.  0.  1. -2.  1.  0.]
#  [ 0.  0.  0.  1. -2.  1.]
#  [ 0.  0. -1.  4. -5.  2.]]
```

### Stencils

You can also choose the grid points of a stencil yourself. The usual stencil of the
two-dimensional Laplacian uses the four nearest neighbors; this one uses the diagonal neighbors
instead:

<img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/laplace2d-x.png" width="300" alt="An x-shaped stencil">

```python
from findiff import Stencil

offsets = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
stencil = Stencil(offsets, partials={(2, 0): 1, (0, 2): 1}, spacings=(1, 1))
stencil.values
# {(0, 0): -2.0, (1, 1): 0.5, (-1, -1): 0.5, (1, -1): 0.5, (-1, 1): 0.5}
```

### Symbolic Schemes

Finite difference schemes as SymPy expressions, for deriving your own iteration schemes:

```python
import sympy
from findiff import SymbolicDiff, SymbolicMesh

mesh = SymbolicMesh("x, y")
u = mesh.create_symbol("u")
m, n = sympy.symbols("m, n")
d2_dx2, d2_dy2 = [SymbolicDiff(mesh, axis=k, degree=2) for k in range(2)]

d2_dx2(u, at=(m, n), offsets=(-1, 0, 1)) + d2_dy2(u, at=(m, n), offsets=(-1, 0, 1))
# (u[m, n + 1] + u[m, n - 1] - 2*u[m, n])/\Delta y**2 + (u[m + 1, n] + u[m - 1, n] - 2*u[m, n])/\Delta x**2
```

## Compact Finite Differences

Compact (implicit) schemes also couple the derivative values at neighboring points. That gives
spectral-like resolution from small stencils at the cost of a banded linear system:

```python
x = np.linspace(0, 2 * np.pi, 50, endpoint=False)
dx = x[1] - x[0]

d_dx = Diff(0, dx, compact=3, acc=6, periodic=True)  # Lele's tridiagonal scheme
abs(d_dx(np.sin(x)) - np.cos(x)).max()               # 1.9e-09
```

They work on non-periodic, non-uniform and staggered grids, too. See the
[guide on compact finite differences](https://maroba.github.io/findiff/guides/compact-fd.html).

## GPU / JAX / CuPy

Operators accept JAX and CuPy arrays directly and return arrays of the same kind. Install
[JAX](https://docs.jax.dev/en/latest/installation.html) or
[CuPy](https://docs.cupy.dev/en/stable/install.html) separately; *findiff* detects them.

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

x = jnp.linspace(0, 2 * jnp.pi, 1000)
d_dx = jax.jit(Diff(0, x[1] - x[0]))  # the first call compiles, later calls are fast
df_dx = d_dx(jnp.sin(x))              # a JAX array
```

This applies to `operator(array)`. Matrix representations and the PDE solvers use NumPy and
SciPy. See the [guide on GPU backends](https://maroba.github.io/findiff/guides/gpu-backends.html).

## Differential Equations

Because every operator has a matrix representation, *findiff* can also solve linear differential
equations. Here is a plate with a given temperature on two edges and no heat flux across the
other two, that is `∂²u/∂x² + ∂²u/∂y² = 0` with

* `u = 300` at `y = 0` and `u = 300 - 200y` at `x = 1` (Dirichlet conditions)
* `∂u/∂x = 0` at `x = 0` and `∂u/∂y = 0` at `y = 1` (Neumann conditions)

```python
from findiff import PDE, BoundaryConditions

x = y = np.linspace(0, 1, 100)
h = x[1] - x[0]
X, Y = np.meshgrid(x, y, indexing="ij")

bc = BoundaryConditions(X.shape)
bc[0, :] = Diff(0, h), 0      # Neumann
bc[-1, :] = 300 - 200 * Y     # Dirichlet
bc[:, 0] = 300                # Dirichlet
bc[1:-1, -1] = Diff(1, h), 0  # Neumann

pde = PDE(Laplacian(h=[h, h]), np.zeros_like(X), bc)
u = pde.solve()
```

<p align="center">
<img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/heat.png" width="420" alt="Temperature of the plate"/>
</p>

Eigenvalue problems and time-dependent problems such as heat, wave and Schrödinger equations work
along the same lines; see the guides on
[boundary value and eigenvalue problems](https://maroba.github.io/findiff/guides/solving-pdes.html)
and on [time-dependent problems](https://maroba.github.io/findiff/guides/time-dependent-pdes.html).
The [gallery](https://maroba.github.io/findiff/gallery.html) has complete programs for the modes
of a drum, the energy levels of a double well, quantum tunneling and this wave behind a double
slit:

<p align="center">
  <a href="https://maroba.github.io/findiff/gallery.html">
    <img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/gallery/double_slit.gif" width="360" alt="A wave passes a double slit and interferes with itself">
  </a>
</p>

## Citing

You have used *findiff* in a publication? Here is how you can cite it:

> M. Baer. *findiff* software package. URL: https://github.com/maroba/findiff. 2018

```
@misc{findiff,
  title = {{findiff} Software Package},
  author = {M. Baer},
  url = {https://github.com/maroba/findiff},
  key = {findiff},
  note = {\url{https://github.com/maroba/findiff}},
  year = {2018}
}
```

Please also state the version you used (`findiff.__version__`). *Cite this repository* in the
sidebar of the GitHub page gives the citation of the current release.

## Contributing

Bug reports, questions and pull requests are welcome; see
[CONTRIBUTING.md](https://github.com/maroba/findiff/blob/master/CONTRIBUTING.md). To work on
the code:

```
git clone https://github.com/maroba/findiff.git
cd findiff
pip install -e .
pip install pytest
pytest
```
