===========================
When to Use findiff
===========================

*findiff* does one thing: finite differences on rectangular grids. It
differentiates data that is given on such a grid, and it solves linear
partial differential equations there. This page says where that is the right
tool and where another one serves you better.


What Is Your Starting Point?
============================

You have ...

- **values on a grid** (measurements, simulation output) and want derivatives
  of any order and accuracy: *findiff*
- **values on a grid** and want a quick first derivative: ``numpy.gradient``,
  or *findiff* for more accuracy
- **a Python function** that can be evaluated anywhere:
  ``scipy.differentiate``, *numdifftools*, or automatic differentiation
  (*JAX*, *PyTorch*)
- **a formula**: *SymPy*
- **a linear PDE on a rectangular domain**: *findiff*
- **a nonlinear or coupled PDE system** that evolves in time on a regular
  grid: *py-pde*
- **a PDE on a complicated geometry**: a finite element package such as
  *FEniCSx* or *scikit-fem*
- **a wave propagation problem at production scale**: *Devito*


Derivatives of Data on a Grid
=============================

``numpy.gradient`` computes first derivatives with second order accuracy.
For anything beyond that, *findiff* has what it lacks: higher derivatives,
mixed partial derivatives, any even accuracy order, compact schemes, periodic
grids, and the same accuracy order at the boundary as in the interior.

A second derivative shows the difference. With ``numpy.gradient`` you apply
the first derivative twice, which widens the stencil and costs accuracy,
most of all at the boundary:

.. code:: python

    import numpy as np
    from findiff import Diff

    x = np.linspace(0, 2 * np.pi, 50)
    dx = x[1] - x[0]
    f = np.sin(x)
    exact = -np.sin(x)

    twice = np.gradient(np.gradient(f, dx, edge_order=2), dx, edge_order=2)
    print(abs(twice - exact).max())                              # 9.6e-02

    print(abs((Diff(0, dx) ** 2)(f) - exact).max())              # 2.1e-03
    print(abs((Diff(0, dx, acc=6) ** 2)(f) - exact).max())       # 1.7e-06

For a first derivative with the default accuracy both give the same result,
provided that ``numpy.gradient`` is called with ``edge_order=2``; if that is
all you need, ``numpy.gradient`` is enough. The gallery example
:doc:`gallery/convergence` compares the two on a series of grids.


Derivatives of Functions and Formulas
=====================================

*findiff* needs the values on a grid that you provide. If you have a
function that can be evaluated at any point, tools that choose their own
evaluation points are a better fit:

- ``scipy.differentiate`` and *numdifftools* differentiate a callable
  numerically and control the step size themselves.
- Automatic differentiation (*JAX*, *PyTorch*) gives derivatives of code
  that are exact up to round-off, without any step size.
- *SymPy* differentiates formulas symbolically.

The two worlds meet in two places. :func:`~findiff.coefs.coefficients` and
:class:`findiff.SymbolicDiff` give you finite difference formulas, e.g. for
your own solver or for a derivation on paper. And *findiff* operators accept
*JAX* arrays and can be compiled with ``jax.jit``
(see :doc:`guides/gpu-backends`).


Partial Differential Equations
==============================

*findiff* is a good choice when

- the domain is a rectangle or box (in any number of dimensions), with a
  uniform or non-uniform grid along each axis,
- the equation is linear, with constant or variable coefficients,
- you want to write the equation down as it stands on paper, with
  Dirichlet, Neumann or Robin boundary conditions, and get a solution
  without setting up a mesh, a weak form or a compiler.

That covers boundary value problems, eigenvalue problems and time-dependent
problems such as diffusion, waves or the Schrödinger equation; see the
:doc:`gallery`.

It is not the right tool when

- **the geometry is complicated.** Curved boundaries or holes can only be
  approximated by grid points (as the slits in the :doc:`gallery`). Finite
  element packages such as *FEniCSx* or *scikit-fem* work on unstructured
  meshes that follow the geometry.
- **the equation is nonlinear or a system of coupled equations.** *findiff*
  solves for one unknown field with a linear operator. A nonlinear problem
  needs an iteration around it that you write yourself. *py-pde* evolves
  nonlinear and coupled equations out of the box.
- **the solution has shocks.** Conservation laws with discontinuous
  solutions need upwind or flux-limited schemes; look at finite volume
  codes such as *FiPy*.
- **the problem is very large.** *findiff* runs on one machine and solves
  with sparse direct or iterative solvers from SciPy. *Devito* generates
  optimized, parallel stencil code for large wave propagation problems.
- **you need adaptive time stepping.** The time steppers of *findiff* use
  the time points you give them.

For the last point there is a way out that often helps: every operator has a
matrix representation, ``operator.matrix(shape)``, a SciPy sparse matrix.
You can hand it to any solver that works with matrices, for example to
``scipy.integrate.solve_ivp`` for adaptive time stepping or to an eigenvalue
solver of your choice (see :doc:`guides/matrix-representation`).
