======================================
Boundary Value and Eigenvalue Problems
======================================

*findiff* solves linear differential equations :math:`L\,u = f` with
Dirichlet, Neumann or Robin boundary conditions, in any number of dimensions.
The operator :math:`L` is any *findiff* operator, the right-hand side
:math:`f` an array on the grid. ``PDE`` turns both into a sparse linear system
and solves it. Eigenvalue problems :math:`L\,u = \lambda\,u` work with the same
boundary conditions. For problems that evolve in time, see
:doc:`time-dependent-pdes`.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, Identity, Laplacian, PDE


A First Example
---------------

Solve :math:`u''(x) = \sin(x)` on :math:`[0, \pi]` with :math:`u(0) = 0` and
:math:`u(\pi) = 0`:

.. code:: python

    x = np.linspace(0, np.pi, 100)
    dx = x[1] - x[0]

    L = Diff(0, dx) ** 2    # the differential operator
    f = np.sin(x)           # the right-hand side

    bc = BoundaryConditions(x.shape)
    bc[0] = 0               # u(0) = 0
    bc[-1] = 0              # u(pi) = 0

    u = PDE(L, f, bc).solve()

    np.abs(u + np.sin(x)).max()     # 8.4e-05, the exact solution is -sin(x)

The same in two dimensions, the Laplace equation :math:`\nabla^2 u = 0` on a
square with :math:`u = x + y` on the boundary:

.. code:: python

    x = y = np.linspace(0, 1, 50)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(X + Y)  # values on all four edges

    u = PDE(Laplacian(h=[dx, dy]), np.zeros_like(X), bc).solve()

Set the accuracy order in the operator, e.g. ``Laplacian(h=[dx, dy], acc=4)``.
The :doc:`gallery <../gallery>` has complete examples with exact solutions,
among them the :doc:`Laplace and Poisson equations
<../gallery/laplace_poisson>` and a :doc:`driven oscillator
<../gallery/oscillator>`.


Boundary Conditions
-------------------

A ``BoundaryConditions`` object for the shape of the grid collects the
conditions. Select grid points with NumPy indexing and assign the condition:

.. code:: python

    bc = BoundaryConditions(X.shape)
    bc[0, :] = 0            # the edge x = 0
    bc[:, -1] = 1           # the edge y = 1

The condition at a grid point replaces the differential equation at that
point. Conditions assigned later replace earlier ones where they overlap.
``print(bc)`` shows how many grid points have a condition:

.. code:: text

    BoundaryConditions(shape=(50, 50)): conditions on 99 of 2500 grid points

Dirichlet Conditions
^^^^^^^^^^^^^^^^^^^^

Dirichlet conditions fix the value of the solution. Assign the value:

.. code:: python

    bc = BoundaryConditions(X.shape)
    bc[0, :] = 0            # u = 0 at x = 0
    bc[-1, :] = Y[-1, :]    # u = y at x = 1
    bc[:, 0] = np.sin(x)    # u = sin(x) at y = 0
    bc[:, -1] = X           # u = x at y = 1

The value can be

- a **scalar**, for every selected point,
- an **array with the shape of the selected points**, e.g. a 1D array for an
  edge of a 2D grid or a 2D array for a face of a 3D grid,
- an **array with the shape of the whole grid**, from which the values at the
  selected points are taken (``bc[:, -1] = X`` above).

Values may be complex; the solution is complex then.

``set_boundary`` sets Dirichlet conditions on the whole boundary of the grid in
one step, with a scalar or an array on the whole grid. Since later conditions
replace earlier ones, it is a convenient start for problems with a few other
edges:

.. code:: python

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)                  # u = 0 on all four edges ...
    bc[-1, :] = Diff(0, dx), 0          # ... except a Neumann edge at x = 1

Neumann Conditions
^^^^^^^^^^^^^^^^^^

Neumann conditions fix a derivative, usually the normal derivative at the
boundary. Assign the pair of the derivative and its value:

.. code:: python

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]

    bc = BoundaryConditions(x.shape)
    bc[0] = 0                       # u(0) = 0
    bc[-1] = Diff(0, dx), 1         # u'(1) = 1

In two dimensions, each edge gets the derivative across it:

.. code:: python

    x = y = np.linspace(0, 1, 50)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc[0, :] = Diff(0, dx), 0       # du/dx = 0 at x = 0
    bc[-1, :] = 300 - 200 * Y       # Dirichlet at x = 1
    bc[:, 0] = 300                  # Dirichlet at y = 0
    bc[1:-1, -1] = Diff(1, dy), 0   # du/dy = 0 at y = 1, without the corners

    u = PDE(Laplacian(h=[dx, dy]), np.zeros_like(X), bc).solve()

The last line leaves out the two corners of the top edge: the corner at
:math:`x = 1` keeps its Dirichlet value, and the one at :math:`x = 0` its
Neumann condition. :doc:`Heat flow in a plate <../gallery/heat_plate>` in the
gallery is this example with a picture.

Robin Conditions
^^^^^^^^^^^^^^^^

Robin conditions combine value and derivative:

.. math::

   \alpha\,u + \beta\,\frac{\partial u}{\partial n} = g

Assign the tuple ``(alpha, derivative, beta, g)``:

.. code:: python

    x = np.linspace(0, 1, 100)
    dx = x[1] - x[0]

    bc = BoundaryConditions(x.shape)
    bc[0] = 1                           # u(0) = 1
    bc[-1] = 1, Diff(0, dx), 0.5, 3     # u + 0.5 u' = 3 at x = 1

The coefficients and ``g`` can be arrays, as for Dirichlet conditions. A Robin
condition is also a Neumann condition with an operator that is not a pure
derivative, and any operator works there:

.. code:: python

    bc[-1] = Identity() + 0.5 * Diff(0, dx), 3     # the same condition

:doc:`Advection and diffusion <../gallery/advection_diffusion>` in the gallery
uses a Robin condition at an outlet.

Conditions Inside the Grid
^^^^^^^^^^^^^^^^^^^^^^^^^^

A boolean mask selects any set of grid points, not only edges. This puts
obstacles into the domain, or cuts a domain of another shape out of the
rectangular grid. Here the solution is zero outside of a circle:

.. code:: python

    x = y = np.linspace(-1, 1, 81)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc[X**2 + Y**2 >= 1] = 0

    u = PDE(Laplacian(h=[h, h]), -np.ones_like(X), bc).solve()

The rim follows the grid in steps, so the accuracy is of first order in the
grid spacing near the rim. :doc:`The modes of a drum <../gallery/drum>` in the
gallery are computed this way.

Periodic Axes and Time-Dependent Values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An axis with a periodic operator, ``Diff(0, dx, periodic=True)``, has no
boundary and needs no conditions; see :doc:`grids`.

For :class:`~findiff.TimeDependentPDE`, the value ``g`` of any condition may
be a function of time, e.g. ``bc[0] = lambda t: np.sin(t)``; see
:doc:`time-dependent-pdes`. ``PDE`` does not accept such values.

Summary
^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Condition
     - Syntax
     - Example
   * - Dirichlet
     - ``bc[points] = value``
     - ``bc[0] = 0``
   * - Dirichlet on the whole boundary
     - ``bc.set_boundary(value)``
     - ``bc.set_boundary(0)``
   * - Neumann
     - ``bc[points] = derivative, value``
     - ``bc[-1] = Diff(0, dx), 0``
   * - Robin
     - ``bc[points] = alpha, derivative, beta, g``
     - ``bc[-1] = 1, Diff(0, dx), 1, 3``
   * - Any set of points
     - ``bc[mask] = ...``
     - ``bc[X**2 + Y**2 >= 1] = 0``


Problems Without a Unique Solution
----------------------------------

A boundary value problem needs enough boundary conditions. If conditions are
missing, the problem has no unique solution, and whatever a solver returns
for it is meaningless. Where this makes the linear system singular or nearly
so, ``PDE.solve`` with the direct solver notices it and issues a
``RuntimeWarning`` that names the probable cause:

.. code:: python

    x = np.linspace(0, np.pi, 100)
    dx = x[1] - x[0]

    bc = BoundaryConditions(x.shape)
    bc[0] = 0                       # nothing at the other end
    PDE(Diff(0, dx)**2, np.sin(x), bc).solve()

.. code:: text

    RuntimeWarning: The linear system of this PDE is nearly singular
    (estimated condition number 3e+18), so its solution is not unique and
    the result is not reliable. 1 of the 2 grid points on the boundary has
    no boundary condition.

The warning comes from the matrix, not from a count of the conditions, and it
does not catch every missing condition. A boundary point without a condition
keeps its equation, with one-sided stencils, and these can make the matrix
regular although the problem is not well-posed. The Poisson equation on a
square with conditions on one edge, or on two edges that meet in a corner,
gives the warning. With conditions on two opposite edges only, or on three of
the four edges, it is solved without a warning, and the result is not the
solution of the intended problem and does not get better on finer grids. So
check that every face has its conditions; ``bc.set_boundary(value)`` sets
Dirichlet values on all of them at once.

A common case is a problem with Neumann conditions on the whole boundary (or
a periodic problem) whose operator only contains derivatives: the solution is
only determined up to a constant then. Fix the value at one grid point to
select one of the solutions:

.. code:: python

    bc = BoundaryConditions(x.shape)
    bc[0] = Diff(0, dx), 0
    bc[-1] = Diff(0, dx), 0
    u = PDE(Diff(0, dx)**2, np.cos(x), bc).solve(pin=(50, 0.0))  # u[50] = 0

``pin=(index, value)`` replaces the equation at that point by the condition
(a Dirichlet condition there, ``bc[50] = 0``, does the same). For systems
of equations, ``pin=(field, index, value)`` fixes, for example, the
pressure of incompressible flow, see :doc:`systems-of-pdes`.

The check applies to the direct solver, which is the default. To turn the
warning into an error, use the ``warnings`` module of the standard library:

.. code:: python

    import warnings
    warnings.simplefilter("error", RuntimeWarning)


Waves in Open Space: Perfectly Matched Layers
---------------------------------------------

The Helmholtz equation :math:`\nabla^2 u + k^2 u = f` describes waves of one
frequency. In open space, waves leave the region of interest for good; on a
finite grid, a condition like :math:`u = 0` at the edges reflects them, and
the solution becomes a standing wave pattern that has little to do with the
open problem. A **perfectly matched layer** (PML) around the grid absorbs
outgoing waves instead. :class:`~findiff.PML` takes the coordinates of the
grid and the width of the layer, and ``pml.laplacian(k)`` returns the
Laplacian with the coordinates in the layer stretched into the complex plane:

.. code:: python

    import numpy as np
    from findiff import PDE, PML, BoundaryConditions

    x = np.linspace(-4, 4, 161)
    h = x[1] - x[0]
    k = 6.0

    pml = PML([x, x], width=1.0)         # layers of width 1 on all sides
    bc = BoundaryConditions((161, 161))
    bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0

    f = np.zeros((161, 161), dtype=complex)
    f[80, 80] = 1 / h**2                 # a point source

    u = PDE(pml.laplacian(k) + k**2, f, bc).solve()
    u_inside = u[pml.interior]           # the points outside the layer

Outgoing means :math:`e^{ikr}`, for the time dependence
:math:`e^{-i\omega t}`. The layer has the nominal reflection
``reflection=1e-6`` by default; on the grid, the discretization adds
reflections that fall with :math:`h^2`. ``width`` can be given per axis and
per side, for example ``width=[(0, 1), 0]`` for a single layer at the right
end of the first axis. The solution in the layer itself has no physical
meaning. See the gallery example :doc:`../gallery/absorbing_layers`.

.. versionadded:: 0.17.0


Eigenvalue Problems
-------------------

Operators solve eigenvalue problems :math:`L\,u = \lambda\,u` with the method
``eigsh`` for symmetric operators or ``eigs`` for general ones. These are thin
wrappers around ``scipy.sparse.linalg.eigsh`` and ``eigs``.

The vibration modes of a string, :math:`u'' = \lambda\,u` on
:math:`[0, \pi]` with :math:`u(0) = u(\pi) = 0`, have the eigenvalues
:math:`\lambda_n = -n^2`:

.. code:: python

    x = np.linspace(0, np.pi, 200)
    dx = x[1] - x[0]
    L = Diff(0, dx) ** 2

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    eigenvalues, eigenvectors = L.eigsh(x.shape, k=5, which="SM", bc=bc)
    # eigenvalues ≈ [-1, -4, -9, -16, -25]

``bc`` takes homogeneous Dirichlet conditions; the grid points with a condition
are removed from the problem. The eigenvectors have the shape
``(*grid_shape, k)``: the *i*-th mode is ``eigenvectors[..., i]``.

``eigsh`` needs a symmetric matrix. The one-sided stencils at the boundary are
not symmetric for ``acc`` above 2, and ``eigsh`` raises a ``ValueError`` then;
use the default ``acc=2`` or ``eigs``.

For generalized eigenvalue problems :math:`L\,u = \lambda\,M\,u`, pass the
second operator as ``M``:

.. code:: python

    M = Identity() + 0.1 * x**2 * Identity()
    eigenvalues, eigenvectors = L.eigsh(x.shape, k=5, which="SM", bc=bc, M=M)

The gallery has :doc:`the modes of a drum <../gallery/drum>` and
:doc:`the energy levels in a double well <../gallery/double_well>`;
:doc:`matrix-representation` has another example with the Schrödinger equation.


Iterative Solvers
-----------------

By default, ``PDE.solve()`` uses the direct solver
``scipy.sparse.linalg.spsolve``. For large problems, especially in three
dimensions, iterative solvers need less memory. Pass the ``solver`` keyword to
select one:

.. code:: python

    x = y = np.linspace(0, 1, 50)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    pde = PDE(Laplacian(h=[dx, dy]), np.ones_like(X), bc)

    u = pde.solve(solver="gmres", preconditioner="ilu")

Without a preconditioner, iterative solvers converge slowly or not at all on
all but very small grids. On two-dimensional grids of moderate size, the direct
solver is usually faster.

The following solvers are available:

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Name
     - Method
     - When to use
   * - ``'direct'``
     - ``scipy.sparse.linalg.spsolve``
     - Default. Reliable for small to medium problems.
   * - ``'cg'``
     - Conjugate Gradient
     - Symmetric positive definite systems only. The rows of the boundary
       conditions usually make the system non-symmetric; a warning is
       issued then.
   * - ``'gmres'``
     - Generalized Minimal Residual
     - General (non-symmetric) systems. Good default iterative choice.
   * - ``'bicgstab'``
     - BiConjugate Gradient Stabilized
     - General non-symmetric systems.
   * - ``'lgmres'``
     - LGMRES
     - Variant of GMRES with improved convergence in some cases.
   * - ``'minres'``
     - Minimal Residual
     - Symmetric indefinite systems (see the remark for ``'cg'``).
   * - ``'multigrid'``
     - Geometric multigrid
     - Large elliptic problems, such as the Poisson equation (see below).
   * - ``'fft'``
     - Fourier and sine transforms
     - Exact and fastest for operators with constant coefficients on
       periodic grids or with Dirichlet conditions (see below).

**Solver options** such as the tolerance, the maximum number of iterations and
an initial guess are passed as keyword arguments:

.. code:: python

    u = pde.solve(solver="gmres", preconditioner="ilu", rtol=1e-10, maxiter=1000)

    # start from a guess close to the expected solution
    u = pde.solve(solver="bicgstab", preconditioner="ilu", x0=u)

**Preconditioners:** ``preconditioner="ilu"`` is an incomplete LU
factorization, ``preconditioner="multigrid"`` one multigrid cycle and
``preconditioner="fft"`` the fast solver for averaged coefficients (see
below). ``'cg'`` and ``'minres'`` need a symmetric preconditioner, which
``"multigrid"`` and ``"fft"`` are for a symmetric matrix and ``"ilu"`` is
not; use ``"ilu"`` with ``'gmres'`` or ``'bicgstab'``. ``'minres'`` takes
these preconditioners for definite matrices of either sign, like that of a
Laplacian, but not for indefinite ones, like that of the Helmholtz equation.
Any ``scipy.sparse.linalg.LinearOperator`` works as well:

.. code:: python

    from scipy.sparse.linalg import LinearOperator

    M = LinearOperator(...)  # your custom preconditioner
    u = pde.solve(solver="gmres", preconditioner=M)

Multigrid
^^^^^^^^^

.. versionadded:: 0.17.0

For elliptic problems such as the Poisson equation, ``solver="multigrid"``
is the fastest choice on large grids: its cost grows only linearly with the
number of grid points, and it needs no more memory than the matrix. In three
dimensions it beats the direct solver already on small grids:

.. code:: python

    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    pde = PDE(Laplacian(h=[h, h, h]), np.ones_like(X), bc)

    u = pde.solve(solver="multigrid", rtol=1e-10)

Each multigrid cycle reduces the residual by a factor of about ten, whatever
the size of the grid. ``rtol`` is the residual at which it stops, relative
to the right-hand side, and ``maxiter`` the largest number of cycles. Other
keywords set up the cycles: ``smoother="gauss-seidel"`` instead of weighted
Jacobi, ``cycle="W"``, the numbers of smoothing sweeps ``presmooth`` and
``postsmooth`` (2 each), and the Jacobi weight ``omega``. For the details,
see :class:`~findiff.Multigrid` and :doc:`../theory/boundary-value-problems`.

Variable coefficients, first derivatives, non-uniform grids and Dirichlet,
Neumann or Robin conditions all work; with Neumann or Robin conditions on
whole faces, the number of cycles stays the same on finer grids, as with
Dirichlet conditions. Multigrid converges slowly or not at
all where the operator is far from a Laplacian: for strong anisotropy,
strong convection and indefinite problems like the Helmholtz equation, and
also where a Neumann or Robin condition uses a derivative of an accuracy
order above 2, or comes together with conditions at points inside the grid.
One multigrid cycle is still a good preconditioner for GMRES there:

.. code:: python

    k = 15
    pde = PDE(Laplacian(h=[h, h, h]) + k**2 * Identity(), np.ones_like(X), bc)
    u = pde.solve(solver="gmres", preconditioner="multigrid", rtol=1e-10)

Convection and waves that a coarse grid no longer resolves would make the
smoother amplify the error there, so the coarsening stops at the last grid
where it does not, and the system on that grid is solved directly. If even
the given grid does not resolve them, *findiff* raises a ``ValueError``.
Implicit time steps and Newton's method take ``solver="multigrid"`` as well
(:doc:`time-dependent-pdes`, :doc:`nonlinear-problems`).
:doc:`../gallery/multigrid` compares multigrid with the direct solver.

**Higher accuracy orders.** The one-sided stencils of accuracy orders above
2 next to a boundary cannot be smoothed. For such operators, *findiff* builds
the cycles from the same problem with accuracy order 2 and uses them as the
preconditioner of GMRES for the system of the given order. The number of
iterations does not depend on the grid either, about 40 for the Poisson
equation of order 4 with Dirichlet conditions in 2D:

.. code:: python

    x = np.linspace(0, 1, 129)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")

    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)
    pde = PDE(Laplacian(h=[h, h], acc=4), np.sin(np.pi * X) * Y, bc)

    u = pde.solve(solver="multigrid", rtol=1e-10)
    u = pde.solve(solver="gmres", preconditioner="multigrid", rtol=1e-10)

Both calls do the same here; ``maxiter`` then counts GMRES iterations
(300 by default). This works for implicit time steps as well. From
accuracy order 6 on, the one-sided stencils make the system too different
from that of order 2, and GMRES no longer converges in reasonable time.
Operators with ``boundary="centered"``, whose stencils next to a boundary
are centered ones of lower order (see :doc:`grids`), can be smoothed
at any accuracy order and need no detour. Neither can Newton's method,
whose Jacobian has no operator to lower the order of: there, use operators
of order 2 or with centered boundaries.

Fast Solvers with the FFT
^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: 0.17.0

On an equidistant grid, the matrix of an operator with constant
coefficients is diagonalized by the discrete Fourier transform along
periodic axes and by the discrete sine transform along axes with Dirichlet
conditions. Its system is then solved with two transforms, in
:math:`O(N \log N)` operations. :class:`~findiff.FastPoisson` does this for
the Poisson equation :math:`\nabla^2 u = f`, without building a matrix:

.. code:: python

    from findiff import FastPoisson

    x = np.linspace(0, 1, 257)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)

    solver = FastPoisson(X.shape, h)  # Dirichlet conditions on all faces
    u = solver.solve(np.zeros_like(X), boundary=exact)
    np.abs(u - exact).max()  # 4.4e-06, the error of the discretization

It takes 0.03 seconds on this grid, where the sparse direct solver takes
0.6. ``bc`` gives the kind of each axis, ``"dirichlet"`` or ``"periodic"``,
and ``acc`` the accuracy order, which may be higher than 2 on periodic axes:

.. code:: python

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = np.exp(np.sin(X)) * np.cos(Y)
    u = FastPoisson(X.shape, x[1] - x[0], bc="periodic", acc=6).solve(f)

On a periodic grid, the solution is determined up to a constant; the one of
mean zero is returned (and :math:`f` must have mean zero, or a warning says
that there is no solution).

**Any operator with constant coefficients.** ``PDE.solve(solver="fft")``
finds out from the matrix whether the transforms apply: Helmholtz terms,
first and mixed derivatives on periodic axes, any accuracy order there, and
on axes with Dirichlet conditions symmetric stencils of width 3. The result
agrees with that of the direct solver up to rounding errors:

.. code:: python

    bc = BoundaryConditions(X.shape)  # periodic: no conditions
    L = (Laplacian(h=[x[1] - x[0]] * 2, periodic=True, acc=4)
         - 4 * Identity())
    u = PDE(L, f, bc).solve(solver="fft")

``pin=(index, value)`` fixes the constant of a periodic problem that is
determined up to one. For other operators, a ``ValueError`` explains what
does not fit: variable coefficients, non-uniform grids, Neumann or Robin
conditions, boundary conditions on parts of a face, wider stencils next to
Dirichlet conditions. Implicit time steps take ``solver="fft"`` as well,
for example for diffusion on a periodic grid (:doc:`time-dependent-pdes`).

**As a preconditioner.** For those operators, ``preconditioner="fft"``
solves with the stencil averaged over the grid (stencils wider than 3 next
to Dirichlet conditions are narrowed to width 3). For variable coefficients
this works well as long as they vary moderately; the number of GMRES
iterations then does not grow with the grid:

.. code:: python

    x = np.linspace(0, 1, 129)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)

    L = Diff(0, h) ** 2 + (1 + X) * Diff(1, h) ** 2
    pde = PDE(L, np.exp(X) * np.cos(3 * Y), bc)
    u = pde.solve(solver="gmres", preconditioner="fft", rtol=1e-10)

.. list-table:: GMRES iterations to a relative residual of :math:`10^{-11}`
   :header-rows: 1

   * - grid
     - ``"fft"``
     - ``"ilu"``
     - ``"multigrid"``
   * - :math:`65^2`
     - 16
     - 98
     - 11
   * - :math:`129^2`
     - 17
     - 446
     - 12
   * - :math:`257^2`
     - 18
     - 843
     - 13

The same Laplacian of order 4 with Dirichlet conditions needs 21
iterations. See :doc:`../theory/boundary-value-problems` for the
theory.

Matrix-Free Solves
^^^^^^^^^^^^^^^^^^

.. versionadded:: 0.17.0

With ``matrix_free=True``, the iterative solvers apply the operator to
vectors instead of multiplying with its matrix, which is never assembled
(see :doc:`matrix-representation` for ``adjoint`` and
``aslinearoperator``). The rows of the boundary conditions are still kept
as a small sparse matrix. The result is the same as with the matrix, up to
the tolerance of the solver:

.. code:: python

    from findiff import FastPoisson

    x = np.linspace(0, 1, 129)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(0)

    a = 1 + 0.5 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    pde = PDE(a * (Diff(0, h) ** 2 + Diff(1, h) ** 2), np.exp(X) * np.cos(3 * Y), bc)

    preconditioner = FastPoisson(X.shape, h).aslinearoperator()
    u = pde.solve(solver="gmres", matrix_free=True,
                  preconditioner=preconditioner, rtol=1e-10)

``solver`` must be an iterative one (``"gmres"``, ``"bicgstab"``, ``"cg"``,
``"lgmres"``, ...) or a function, and a preconditioner must be a
``LinearOperator``: ``"ilu"``, ``"multigrid"`` and ``"fft"`` are built
from the matrix. The operator only enters through products, and Krylov
solvers need a good preconditioner for elliptic problems: without one, GMRES
needs 186 iterations on :math:`33^2` points and 498 on :math:`65^2`, and the
numbers grow with the grid. ``FastPoisson(...).aslinearoperator()``, the
inverse of the Laplacian with Dirichlet conditions, keeps them at 11 on
:math:`65^2`, :math:`129^2` and :math:`257^2` points. It is a good
preconditioner where the operator is close to a multiple of a Laplacian and
the conditions are of Dirichlet type; for other conditions or strong
convection, the number of iterations grows. Systems of PDEs have no
matrix-free solve.

Defect Correction
^^^^^^^^^^^^^^^^^

.. versionadded:: 0.17.0

``correct=q`` solves the system with the operator as given, of accuracy order
:math:`p`, and corrects the solution once with the residual of the operator
whose derivatives have the order :math:`q`:

.. math::

    u_1 = u_0 + A_p^{-1}\,(f - A_q u_0), \qquad A_p u_0 = f.

The solution then has the order :math:`\min(q, p + 2)`: 4 for an operator of
order 2 and 6 for one of order 4, so ``correct=p + 2`` is the choice, and a
higher ``correct`` gains no more. The limit comes from the one-sided stencils
next to a boundary. Their error is of the same order as that of the inner
stencils, but larger, so the error of the first solution is not smooth there,
and the correction removes only its smooth part. On a grid that is periodic
along all axes, the order is :math:`\min(q, 2p)`: ``acc=4`` with
``correct=8`` gives order 8 there and about 6 on a grid with boundaries. Only
the matrix of order :math:`p` is solved, which is sparser and easier: the
direct solver factorizes it once and uses the factorization twice, and the
FFT solver, which takes only stencils of width 3 next to Dirichlet
conditions, reaches order 4 this way:

.. code:: python

    x = np.linspace(0, 1, 65)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.exp(X) * np.sin(2 * Y) + X**5
    bc = BoundaryConditions(X.shape)
    bc.set_boundary(exact)
    pde = PDE(Laplacian(h=[h, h]), -3 * np.exp(X) * np.sin(2 * Y) + 20 * X**3, bc)

    np.abs(pde.solve() - exact).max()                        # 1.3e-04
    np.abs(pde.solve(correct=4) - exact).max()               # 3.2e-08
    np.abs(pde.solve(solver="fft", correct=4) - exact).max() # 3.2e-08

The error falls with :math:`h^4` under refinement. Boundary conditions keep
their own order: a Neumann condition needs a derivative of order :math:`q`
(``Diff(0, h, acc=4)``) for the corrected solution to have that order.
Compact schemes, whose order is set by the scheme, and systems of PDEs take
no correction. :func:`~findiff.richardson` does the same with two grids
instead of two orders (see :doc:`error-estimation`).

**Custom solvers:** any function with the signature ``f(A, b, **kw) -> x`` or
``f(A, b, **kw) -> (x, info)`` can be used:

.. code:: python

    from scipy.sparse.linalg import spsolve

    u = pde.solve(solver=lambda A, b: spsolve(A, b))

If an iterative solver does not converge, a ``RuntimeError`` is raised.

Nonlinear Equations
-------------------

``PDE`` solves linear equations. For nonlinear ones, such as
:math:`u'' + e^u = 0`, use ``NonlinearPDE``, which takes the same boundary
conditions and solves the equation with Newton's method; see
:doc:`nonlinear-problems`.
