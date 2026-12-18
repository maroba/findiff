===========================
When to Use findiff
===========================

*findiff* does one thing: finite differences on rectangular grids. It
differentiates data that is given on such a grid, and it solves partial
differential equations there, linear and nonlinear. This page says where that is the right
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
- **a PDE for one field on a rectangular domain**, linear or nonlinear:
  *findiff*
- **a coupled PDE system** that evolves in time on a regular grid: *py-pde*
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

Most of *findiff* works on values on a grid that you provide. For a
function that can be evaluated at any point, :func:`findiff.derivative` and
its relatives :func:`~findiff.functions.gradient`,
:func:`~findiff.functions.jacobian` and :func:`~findiff.functions.hessian`
choose the step themselves, estimate the error, and offer Ridders'
extrapolation and the complex step (see
:doc:`guides/derivatives-of-functions`). They are meant for the occasional
derivative of a black-box function, such as a check of an analytic
derivative or a Hessian at an optimum. Other tools cover more of this
ground:

- ``scipy.differentiate`` and *numdifftools* differentiate a callable
  numerically as well, with more options for the steps and the
  extrapolation.
- Automatic differentiation (*JAX*, *PyTorch*) gives derivatives of code
  that are exact up to round-off, without any step size, and is the better
  choice when the code can be traced and many derivatives are needed.
- *SymPy* differentiates formulas symbolically.

Grids and formulas also meet in two other places.
:func:`~findiff.coefs.coefficients` and :class:`findiff.SymbolicDiff` give
you finite difference formulas, e.g. for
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

- **the geometry is complicated.** Curved boundaries can be embedded in a
  rectangular grid with the Shortley-Weller scheme
  (:doc:`guides/embedded-boundaries`), and mildly curved domains mapped to
  rectangles (:doc:`guides/curvilinear-grids`), but complex shapes are
  better served by finite element packages such as *FEniCSx* or
  *scikit-fem*, which work on unstructured meshes that follow the geometry.
- **the problem is a system of coupled equations.** *findiff* solves for
  one unknown field. Nonlinear equations are fine
  (:doc:`guides/nonlinear-problems`), but coupled ones such as
  reaction-diffusion systems need an iteration around *findiff* that you
  write yourself. *py-pde* evolves coupled equations out of the box.
- **the solution has shocks in a system of conservation laws.** For a
  single conservation law, *findiff* has upwind, TVD, ENO and WENO schemes
  (:doc:`guides/upwind-and-weno`). Systems such as the Euler equations of
  gas dynamics need Riemann solvers; look at finite volume codes such as
  *Clawpack*.
- **the problem is very large.** *findiff* runs on one machine and solves
  with sparse direct or iterative solvers from SciPy. *Devito* generates
  optimized, parallel stencil code for large wave propagation problems.

Every operator also has a matrix representation, ``operator.matrix(shape)``,
a SciPy sparse matrix. You can hand it to any solver that works with
matrices, for example to an eigenvalue solver of your choice (see
:doc:`guides/matrix-representation`).
