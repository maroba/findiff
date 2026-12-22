==================
Nonlinear Problems
==================

``PDE`` and the implicit methods of ``TimeDependentPDE`` solve linear
problems: the operator is a matrix. Many equations are nonlinear, such as
:math:`u'' + e^u = 0` or reaction-diffusion equations with a term
:math:`u(1 - u)`. *findiff* solves them with Newton's method, which turns a
nonlinear problem into a sequence of linear ones.

.. code:: python

    import numpy as np
    from findiff import (
        BoundaryConditions, Diff, Identity, Laplacian, NonlinearPDE, TimeDependentPDE
    )

Boundary Value Problems
-----------------------

``NonlinearPDE(lhs, rhs, bcs)`` stands for the equation ``lhs(u) = rhs``
with boundary conditions, like ``PDE``. The left hand side is a function of
the solution array, built from findiff operators. For the Bratu problem
:math:`u'' + e^u = 0` with :math:`u(0) = u(1) = 0`:

.. code:: python

    x = np.linspace(0, 1, 101)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0

    pde = NonlinearPDE(lambda u: d2(u) + np.exp(u), 0, bc)
    u = pde.solve(np.zeros_like(x))  # the initial guess
    print(u.max())  # 0.1405

Boundary conditions work as for ``PDE``: Dirichlet values, Neumann and
Robin conditions given as ``(operator, value)`` replace the equations at the
boundary points.

``solve`` needs an initial guess. A nonlinear problem can have several
solutions, and Newton's method finds the one the initial guess is close to.
The Bratu problem has a second, much larger solution:

.. code:: python

    u_upper = pde.solve(14 * x * (1 - x))
    print(u_upper.max())  # 4.09

After ``solve``, ``pde.residual_norms`` holds the norm of the residual
``lhs(u) - rhs`` for each iterate, so you can see how Newton's method
converged:

.. code:: python

    print(len(pde.residual_norms))  # 7: the initial guess and six steps

The Jacobian
------------

Each Newton step solves a linear system with the *Jacobian* of the operator,
its derivative with respect to the values at the grid points. There are
three ways to get it.

**As a findiff operator.** Pass a function of ``u`` that returns the
Jacobian as an operator. The derivative of :math:`u'' + e^u` is
:math:`v \mapsto v'' + e^u v`, the operator ``d2 + np.exp(u) * Identity()``:

.. code:: python

    pde = NonlinearPDE(
        lambda u: d2(u) + np.exp(u),
        0,
        bc,
        jacobian=lambda u: d2 + np.exp(u) * Identity(),
    )
    u = pde.solve(np.zeros_like(x))

The function can also return a sparse matrix or an array. This is the
fastest and most accurate way.

**By finite differences with a sparsity pattern.** Without ``jacobian``,
*findiff* approximates the Jacobian by finite differences of ``lhs``. If it
knows which entries can be nonzero, it perturbs many unknowns at once, all
that do not share an equation, and needs only a few evaluations of
``lhs``, whatever the size of the grid: ten in the example below. Pass the pattern
as an operator with the same stencils, usually the linear part of the
equation. The diagonal always counts as part of the pattern, so terms without
derivatives, like ``u**2`` or ``np.exp(u)``, need no entry of their own, also
where the stencils have none there, as for a centered first derivative:

.. code:: python

    n = 50
    xy = np.linspace(0, 1, n)
    h = xy[1] - xy[0]
    laplace = Laplacian(h=[h, h])
    bc2 = BoundaryConditions((n, n))
    bc2[0, :], bc2[-1, :], bc2[:, 0], bc2[:, -1] = 0, 0, 0, 0

    pde = NonlinearPDE(lambda u: laplace(u) + 5 * np.exp(u), 0, bc2, sparsity=laplace)
    u = pde.solve(np.zeros((n, n)))
    print(u.max())  # 0.556

**Automatically.** Without ``jacobian`` and ``sparsity``, *findiff* finds
the pattern itself, by perturbing each unknown once at the first Newton
step, which is fine for up to some ten thousand unknowns. For larger
problems, pass a pattern or the Jacobian.

A fixed operator or matrix as ``jacobian`` is used in every step. That is
the *chord method*: it converges more slowly than Newton's method, but each
step can reuse the same matrix.

Convergence and Failure
-----------------------

Newton's method converges fast near a solution, but not from everywhere.
*findiff* damps steps that would increase the residual, which helps from
far initial guesses. ``solve`` stops when a step is smaller than ``tol``
(default :math:`10^{-10}`, relative to the largest value of the solution),
and raises a ``RuntimeError`` after ``maxiter`` steps (default 50) without
convergence. That happens when the problem has no solution, as the Bratu
problem for :math:`\lambda > 3.51`, or when the initial guess is too far
off. Remedies are a better initial guess, for example the solution of a
nearby problem (*continuation*: increase a parameter step by step and start
each solve from the last solution), or a smaller problem first. Near a
turning point, where two solutions meet, the Jacobian is nearly singular
and *findiff* warns.

The linear systems are solved with the solvers of ``PDE.solve``: the
default sparse LU factorization, or an iterative solver with options such
as ``solver="gmres", preconditioner="ilu"``.

Time-Dependent Problems
-----------------------

``TimeDependentPDE`` takes a nonlinear operator as a function of ``u``, or
of ``u`` and the time ``t``. The explicit methods only evaluate it. The
implicit methods ``backward-euler`` and ``crank-nicolson`` solve a
nonlinear system in each time step with Newton's method, starting from the
solution of the last step. ``jacobian`` and ``sparsity`` work as for
``NonlinearPDE``. For the Fisher-KPP equation :math:`u_t = u_{xx} + u(1 -
u)`:

.. code:: python

    x = np.linspace(0, 60, 301)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 1, 0
    t = np.linspace(0, 10, 101)

    pde = TimeDependentPDE(
        lambda u: d2(u) + u * (1 - u),
        np.where(x < 5, 1.0, 0.0),
        bc,
        t,
        jacobian=lambda u: d2 + (1 - 2 * u) * Identity(),
    )
    u = pde.solve(method="crank-nicolson")

An operator that depends on the time, ``lambda u, t: ...``, is called with
the time of each stage. Newton's method stops in each step when its step is
smaller than ``newton_tol`` (an argument of ``solve``, default
:math:`10^{-10}`) and gives up after ``newton_maxiter`` steps (default 20)
with an error that names the time step; a smaller time step helps then. For
problems of second order in time, nonlinear operators work with the
explicit methods ``verlet`` and ``rk4``.

The gallery examples :doc:`../gallery/bratu` and :doc:`../gallery/fisher_kpp`
show both kinds of problems, and :doc:`../theory/nonlinear-problems`
explains Newton's method and the Jacobians.
