# <img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/findiff_logo.png" width="100px"> findiff

[![PyPI version](https://img.shields.io/pypi/v/findiff.svg)](https://pypi.org/project/findiff/)
[![Python versions](https://img.shields.io/pypi/pyversions/findiff.svg)](https://pypi.org/project/findiff/)
[![build](https://github.com/maroba/findiff/actions/workflows/check.yml/badge.svg)](https://github.com/maroba/findiff/actions/workflows/check.yml)
[![Coverage](https://img.shields.io/codecov/c/github/maroba/findiff/master.svg)](https://codecov.io/gh/maroba/findiff)
[![Doc Status](https://github.com/maroba/findiff/actions/workflows/docs.yml/badge.svg)](https://maroba.github.io/findiff/)
[![PyPI downloads](https://img.shields.io/pypi/dm/findiff.svg)](https://pypi.org/project/findiff/)
[![Downloads](https://static.pepy.tech/personalized-badge/findiff?period=total&units=international_system&left_color=black&right_color=blue&left_text=Downloads)](https://pepy.tech/project/findiff)

**Finite differences for NumPy arrays: derivatives of any order and accuracy in any number of
dimensions, and a solver for partial differential equations built on them.**

<p align="center">
  <a href="https://maroba.github.io/findiff/gallery.html">
    <img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/source/images/double_slit.gif" width="520" alt="A wave passes a double slit and interferes with itself">
  </a>
</p>
<p align="center">
  <em>The wave equation at a double slit, solved with findiff. The code is
  <a href="#time-dependent-problems">below</a>.</em>
</p>

## Quick Start

```
pip install --upgrade findiff
```

```python
import numpy as np
from findiff import Diff

x = np.linspace(0, 10, 100)
dx = x[1] - x[0]
f = np.sin(x)

d_dx = Diff(0, dx)                # first derivative along axis 0
d2_dx2 = Diff(0, dx, acc=6) ** 2  # second derivative, sixth order accurate

df_dx = d_dx(f)
d2f_dx2 = d2_dx2(f)
```

Operators are objects that you combine the way you write the math. This is
`2x ∂³/∂x²∂z + 3 sin(y) z² ∂³/∂x∂y²` on a three-dimensional grid:

```python
x = y = z = np.linspace(0, 1, 40)
dx = dy = dz = x[1] - x[0]
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
f = np.sin(X) * np.cos(Y) * Z**2

L = (
    2 * X * Diff(0, dx) ** 2 * Diff(2, dz)
    + 3 * np.sin(Y) * Z**2 * Diff(0, dx) * Diff(1, dy) ** 2
)
result = L(f, acc=4)
```

## Features

* **Derivatives** of any order along any axis of an array with any number of dimensions, with
  any even accuracy order, also at the boundary of the grid
* **Grids**: uniform, non-uniform and periodic
* **Operators**: arbitrary linear combinations of derivatives with constant or variable
  coefficients; gradient, divergence, curl and Laplacian
* **Partial differential equations**: boundary value problems with Dirichlet, Neumann and Robin
  conditions, eigenvalue problems, and time-dependent problems (heat, wave and Schrödinger
  equations) with explicit and implicit time stepping
* **Compact finite differences** with spectral-like resolution
* **Building blocks**: sparse matrix representations, raw finite difference coefficients,
  custom stencils and symbolic schemes
* **GPU**: operators accept JAX and CuPy arrays and work with `jax.jit`
* Fully vectorized and typed; depends on NumPy, SciPy and SymPy only

Is *findiff* the right tool for your problem?
[When to use findiff](https://maroba.github.io/findiff/comparison.html) compares it with
`numpy.gradient`, automatic differentiation and other PDE packages.

## Documentation

The documentation is at **https://maroba.github.io/findiff/**:

* [Getting started](https://maroba.github.io/findiff/getting-started/index.html)
* [Gallery](https://maroba.github.io/findiff/gallery.html) of animated examples
* [Guides](https://maroba.github.io/findiff/guides/index.html) for every feature and a
  [cookbook](https://maroba.github.io/findiff/guides/cookbook.html) of complete programs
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

## Partial Differential Equations

### Boundary Value Problems

A plate with a given temperature profile on two edges and no heat flux across the other two,
that is `∂²u/∂x² + ∂²u/∂y² = 0` with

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
<img src="https://raw.githubusercontent.com/maroba/findiff/master/docs/assets/heat.png" alt="Temperature of the plate"/>
</p>

### Eigenvalue Problems

The energy levels of the quantum harmonic oscillator, `-½ ψ'' + ½ x² ψ = E ψ`:

```python
from findiff import Identity

x = np.linspace(-8, 8, 300)
dx = x[1] - x[0]

H = -0.5 * Diff(0, dx) ** 2 + 0.5 * x**2 * Identity()

bc = BoundaryConditions(x.shape)
bc.set_boundary(0)

energies, states = H.eigsh(x.shape, k=4, which="SM", bc=bc)
# energies: 0.5, 1.5, 2.5, 3.5 up to the discretization error
```

### Time-Dependent Problems

The animation at the top of this page is the wave equation `∂²u/∂t² = ∂²u/∂x² + ∂²u/∂y²` in a
basin. The wall on the left oscillates at two slits and is fixed everywhere else:

```python
from findiff import TimeDependentPDE

x = np.linspace(0, 3, 241)
y = np.linspace(-2, 2, 321)
h = x[1] - x[0]

slits = np.abs(np.abs(y) - 0.3) < 0.04
omega = 2 * np.pi / 0.2  # wavelength 0.2, wave speed 1

bc = BoundaryConditions((len(x), len(y)))
bc.set_boundary(0)
bc[0, slits] = lambda t: np.sin(omega * t)

at_rest = np.zeros((len(x), len(y)))
t = np.linspace(0, 3, 601)
pde = TimeDependentPDE(Laplacian(h=[h, h]), at_rest, bc, t, v0=at_rest)
solution = pde.solve(method="verlet", store_every=20)  # solution.u[k] is a snapshot
```

Besides `"verlet"` for wave equations there are `"forward-euler"`, `"rk4"`, `"backward-euler"`
and `"crank-nicolson"` for equations of first order in time, with time-dependent boundary values
and source terms. The [gallery](https://maroba.github.io/findiff/gallery.html) has the complete
programs for this animation and for a quantum wave packet tunneling through a barrier.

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

They work on non-periodic and non-uniform grids, too. See the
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
