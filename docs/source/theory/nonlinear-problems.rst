==================
Nonlinear Problems
==================

A linear differential equation becomes a linear system (see
:doc:`boundary-value-problems`). A nonlinear one becomes a nonlinear
system of equations, one for each grid point. This page explains how
*findiff* solves such systems with Newton's method, where the Jacobian
comes from, and how the same method makes implicit time steps possible for
nonlinear equations. The :doc:`guide <../guides/nonlinear-problems>` shows
how to use it.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, Identity, NonlinearPDE

The Discrete System
-------------------

For the equation :math:`L(u) = f`, with a nonlinear operator such as
:math:`L(u) = u'' + e^u`, finite differences give the residual

.. math::

    F(\mathbf{u}) = L_h(\mathbf{u}) - \mathbf{f},

a vector with one entry for each grid point; :math:`L_h` replaces the
derivatives by finite differences and evaluates the other terms point by
point. As for linear problems, the entries of the boundary points are
replaced by the boundary conditions, for example :math:`u_0 - g`. The
solution is a zero of :math:`F`.

Newton's Method
---------------

Close to a vector :math:`\mathbf{u}_k`, the residual is approximately
linear,

.. math::

    F(\mathbf{u}_k + \boldsymbol{\delta}) \approx F(\mathbf{u}_k)
    + J(\mathbf{u}_k)\,\boldsymbol{\delta},

with the *Jacobian* :math:`J`, the matrix of the derivatives
:math:`\partial F_i / \partial u_j`. Newton's method sets the linear
approximation to zero: each step solves the linear system

.. math::

    J(\mathbf{u}_k)\,\boldsymbol{\delta}_k = -F(\mathbf{u}_k), \qquad
    \mathbf{u}_{k+1} = \mathbf{u}_k + \boldsymbol{\delta}_k.

If :math:`J` is invertible at the solution :math:`\mathbf{u}^*` and
:math:`\mathbf{u}_0` is close enough to it, the error falls
*quadratically*: :math:`\|\mathbf{u}_{k+1} - \mathbf{u}^*\| \le C
\|\mathbf{u}_k - \mathbf{u}^*\|^2`, so the number of correct digits about
doubles in each step (Kelley 2003). For the Bratu problem:

.. code:: python

    x = np.linspace(0, 1, 101)
    d2 = Diff(0, x[1] - x[0]) ** 2
    bc = BoundaryConditions(x.shape)
    bc[0], bc[-1] = 0, 0
    pde = NonlinearPDE(lambda u: d2(u) + np.exp(u), 0, bc,
                       jacobian=lambda u: d2 + np.exp(u) * Identity())
    pde.solve(np.zeros_like(x))
    print(pde.residual_norms)
    # 9.9,  6.4e-02,  3.7e-06,  1.3e-12,  1.1e-12

The residual cannot fall below the rounding errors of the matrix of
:math:`u''`, which has entries of size :math:`1/h^2`. *findiff* stops when
a step is smaller than ``tol`` times the size of the solution, so the last
step only confirms that the method has converged.

Far from a solution, a full Newton step can overshoot. *findiff* then
halves the step until the residual decreases enough, :math:`\|F(\mathbf{u}_k
+ \lambda\boldsymbol{\delta}_k)\| \le (1 - 10^{-4}\lambda)\,\|F(\mathbf{u}_k)\|`
(a backtracking line search). This widens the region of initial guesses
from which the method converges, but it cannot find a solution that does
not exist, and it does not choose between several solutions: which one
Newton's method finds depends on the initial guess.

The Jacobian
------------

The Jacobian of a discretized operator has the sparsity of its stencils:
the equation at a grid point depends only on the values in its stencil.
For an operator :math:`L(u) = D u + g(u)` with a linear part :math:`D`
and a term :math:`g` that acts point by point, it is

.. math::

    J(\mathbf{u}) = D + \operatorname{diag}(g'(\mathbf{u})),

in *findiff* the operator ``D + g_prime(u) * Identity()``. A term with a
derivative of a nonlinear function needs the product rule: the Jacobian of
:math:`(k(u)\,u')'` applied to :math:`v` is :math:`(k(u)\,v' +
k'(u)\,u'\,v)'`.

Without a Jacobian, *findiff* approximates the columns by differences,

.. math::

    J \mathbf{e}_j \approx \frac{F(\mathbf{u} + \varepsilon_j \mathbf{e}_j)
    - F(\mathbf{u})}{\varepsilon_j}, \qquad
    \varepsilon_j = \sqrt{\epsilon_{\text{mach}}}\,\max(1, |u_j|),

which balances the error of the difference, of order :math:`\varepsilon`,
against the rounding error, of order :math:`\epsilon_{\text{mach}} /
\varepsilon`: the Jacobian has about eight correct digits, enough for
Newton's method to converge almost as fast as with the exact one. One
column per evaluation of :math:`F` would cost as many evaluations as there
are grid points. Curtis, Powell and Reid (1974) observed that columns that
have no nonzero entry in a common row can be found with one evaluation:
perturb all of them at once, and each row of the difference belongs to
exactly one of them. *findiff* groups the columns by a greedy coloring of
the graph that connects columns with a common row. For stencils, the
number of groups depends on the size of the stencils, not of the grid:
about ten for the five-point Laplacian with one-sided boundary stencils.
The pattern of nonzero entries comes from an operator with the same
stencils (``sparsity=``, to which the diagonal is added for terms like
:math:`g`), or from perturbing each unknown once, at a point
slightly shifted from the initial guess so that no entry vanishes by
accident.

A Jacobian that is fixed for all steps gives the *chord method*. It
converges only linearly, but it can reuse a factorization of the matrix.

Several Solutions and Turning Points
------------------------------------

Nonlinear problems can have several solutions or none. The Bratu problem
:math:`u'' + \lambda e^u = 0`, :math:`u(0) = u(1) = 0`, has two solutions
for :math:`\lambda < \lambda^* = 3.5138` and none above (see
:doc:`../gallery/bratu`). At :math:`\lambda^*` the two solutions meet in a
*turning point*, and the Jacobian there is singular. Near it, Newton's
method converges slowly, and *findiff* warns that the Jacobian is nearly
singular. To follow a family of solutions, solve for a sequence of
parameters and start each solve from the last solution (*natural
continuation*); to pass around a turning point, more elaborate methods
(pseudo-arclength continuation) treat the parameter as an unknown too.

Implicit Time Steps
-------------------

An implicit method for :math:`u_t = L(u, t)` needs the solution at the new
time in the operator. The theta method (see :doc:`time-dependent`) gives
in each step the nonlinear system

.. math::

    G(\mathbf{w}) = \mathbf{w} - \theta\,\Delta t\, L_h(\mathbf{w}, t_{n+1})
    - \mathbf{u}_n - (1 - \theta)\,\Delta t\, L_h(\mathbf{u}_n, t_n) = 0,

backward Euler with :math:`\theta = 1` and Crank-Nicolson with
:math:`\theta = 1/2`, and the new solution :math:`\mathbf{u}_{n+1}` is its
zero. Its Jacobian is :math:`I - \theta\,\Delta t\, J_L(\mathbf{w})`.
Newton's method starts from the last solution :math:`\mathbf{u}_n`, which
differs from the new one by :math:`O(\Delta t)`. Small time steps thus need
few Newton steps; large ones need more, and for very large ones Newton's
method can fail, which a smaller time step cures. The stability of the
implicit methods is not limited by the stiff diffusion term, which is why
they are used for nonlinear diffusion and reaction-diffusion problems
(see :doc:`../gallery/fisher_kpp`).
