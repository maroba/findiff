======================================
Boundary Value and Eigenvalue Problems
======================================

A linear differential equation :math:`L u = f` with boundary conditions
becomes a sparse linear system when :math:`L` is replaced by its matrix. This
page explains how *findiff* sets up the system, how it solves it, and how it
handles eigenvalue problems. For the practical side, see
:doc:`../guides/solving-pdes`.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Diff, PDE


From Equation to Linear System
------------------------------

On a grid with :math:`N` points, the operator :math:`L` is an
:math:`N \times N` matrix :math:`A` (:doc:`operators`), and the equation
:math:`L u = f` at all grid points is the linear system :math:`A u = f`. On
its own, this system is singular or meaningless: the stencils at the boundary
only approximate the equation there, while the solution is fixed by the
boundary conditions, not by the equation.

*findiff* therefore **replaces the rows** of the boundary points. For every
grid point with a condition, the row of :math:`A` and the entry of :math:`f`
are overwritten:

- a **Dirichlet** condition :math:`u = g` becomes the row of the identity,
  with :math:`g` on the right-hand side;
- a **Neumann** condition :math:`\partial_n u = g` becomes the row of the
  matrix of the derivative, one-sided at the boundary;
- a **Robin** condition :math:`\alpha u + \beta \partial_n u = g` becomes the
  row of :math:`\alpha I + \beta D`.

Any operator can stand in a condition, and any set of grid points can carry
conditions, also inside the domain. Where conditions overlap, the last one
assigned wins. The result is a square system with one equation per grid
point: the differential equation at the interior points and the conditions at
the others.

**Accuracy.** If the discrete operator and the conditions have the accuracy
order :math:`p`, and the discrete problem is stable, the solution has the
same order. For :math:`u'' = -\sin x` on :math:`[0, 2]` with
:math:`u(0) = 0` and the Neumann condition :math:`u'(2) = \cos 2`:

.. code:: python

    def solve(n, acc):
        x = np.linspace(0, 2, n)
        h = x[1] - x[0]
        bc = BoundaryConditions(x.shape)
        bc[0] = 0
        bc[-1] = Diff(0, h, acc=acc), np.cos(2)
        u = PDE(Diff(0, h, acc=acc) ** 2, -np.sin(x), bc).solve()
        return np.abs(u - np.sin(x)).max()

    solve(41, acc=2), solve(81, acc=2)     # 1.0e-03, 2.6e-04: order 2
    solve(41, acc=4), solve(81, acc=4)     # 3.1e-06, 6.7e-08: order 4 or better


Systems of Equations
--------------------

Several fields :math:`u_1, \ldots, u_m` that are coupled by linear
equations, :math:`\sum_j L_{ij} u_j = f_i`, give a block matrix

.. math::

    \begin{pmatrix} A_{11} & \cdots & A_{1m} \\ \vdots & & \vdots \\
    A_{m1} & \cdots & A_{mm} \end{pmatrix}
    \begin{pmatrix} u_1 \\ \vdots \\ u_m \end{pmatrix} =
    \begin{pmatrix} f_1 \\ \vdots \\ f_m \end{pmatrix},

where :math:`A_{ij}` is the matrix of :math:`L_{ij}`: a differential operator,
a multiple of the identity, or zero. The unknowns are the fields one after
the other, so field :math:`j` takes the indices from :math:`o_j` to
:math:`o_{j+1} - 1`, with :math:`o_{j+1} = o_j + N_j` for its :math:`N_j`
points. Boundary conditions replace rows as before: a condition of field
:math:`i` at its point :math:`k` replaces row :math:`o_i + k`, the equation
:math:`i` at that point, by the condition, which acts on field :math:`i`
only. This needs equation :math:`i` to live on the points of field
:math:`i`.

Each field needs the conditions that its highest derivatives require. A
field that appears without derivatives, as :math:`v` in :math:`u'' - v = f`,
:math:`v - u = 0`, needs none, and one that appears only with derivatives
in all equations is fixed only up to a constant. The accuracy is that of the
blocks, as for a single equation: the system

.. math::

    u'' - v = f, \qquad v'' + u = g

converges with order 2 for ``acc=2`` and order 4 for ``acc=4``. A higher
derivative can also be written as a system of lower ones: the biharmonic
equation :math:`\nabla^4 u = f` with :math:`u = 0` and :math:`\nabla^2 u = 0`
on the boundary is :math:`\nabla^2 u - v = 0`, :math:`\nabla^2 v = f`, two
Laplacians that need only one boundary condition each.
:doc:`../gallery/timoshenko_beam` solves a system of two equations for a
thick beam.

**Fields on different grids.** The fields need not share their points. On a
staggered grid, block :math:`A_{ij}` maps the :math:`N_j` points of field
:math:`j` to the :math:`M_i` points of equation :math:`i`, and is a
rectangular :math:`M_i \times N_j` matrix; all blocks of a row must give the
same points. A derivative to the midpoints gives one value fewer than it
receives, one to the nodes one value more. The incompressible Stokes
equations on the marker-and-cell grid of Harlow and Welch (1965) are the
standard example:

.. math::

    \begin{pmatrix} -\nu \Delta_h & 0 & G_x \\ 0 & -\nu \Delta_h & G_y \\
    D_x & D_y & 0 \end{pmatrix}
    \begin{pmatrix} u \\ v \\ p \end{pmatrix} =
    \begin{pmatrix} f_x \\ f_y \\ 0 \end{pmatrix},

where the gradient :math:`G` maps the cell centers of :math:`p` to the faces
of :math:`u` and :math:`v`, and the divergence :math:`D` maps them back. With
the differences of order 2, :math:`G_x = -D_x^T` up to the boundary rows: the
system is a saddle-point problem, and the pressure is the Lagrange
multiplier of the constraint :math:`D_x u + D_y v = 0`. Unlike on a grid
where all fields share their points, :math:`D G` is the compact five-point
Laplacian of the pressure, so a pressure that alternates from cell to cell
is not invisible to the velocity, and the scheme is free of checkerboard
modes. One layer of ghost points around the domain lets every block map
between grids of matching shapes; the equations of the ghost points are
replaced by boundary conditions.

**Fixing a constant.** If only derivatives of a field appear, as for the
pressure, or for :math:`u` in :math:`\nabla^2 u = f` with Neumann conditions
on the whole boundary, the constant functions of that field form the null
space of the matrix, and the system is singular. A solution exists only if
:math:`f` is orthogonal to the null space of the transpose: for the Stokes
equations, if the flow through the boundary is zero; then the equations are
linearly dependent, and one of them follows from the others. Replacing such
an equation by the condition :math:`u_k = c` at one point :math:`k`
(``PDE.solve(pin=...)``) removes the dependent row and fixes the constant,
without changing the solution otherwise. With differences of order 2, the
divergences of all cells add up to the flow through the walls, so the
divergence of the pinned cell vanishes as well. :doc:`../gallery/stokes`
solves the lid-driven cavity this way.

Solving the System
------------------

**Row scaling.** The rows of the differential operator scale like
:math:`h^{-n}`, while the rows of Dirichlet conditions have entries of order
one. On fine grids the difference is many orders of magnitude, which disturbs
pivoting and every estimate of the condition. *findiff* first scales every
row to a largest entry of one. This does not change the solution,
:math:`(DA)^{-1} D f = A^{-1} f` for a diagonal :math:`D`, but it makes the
system independent of the grid spacing in this respect.

**Direct solver.** By default, the scaled system is solved with a sparse LU
decomposition (SuperLU via SciPy). The cost is moderate in one and two
dimensions, but grows quickly in three, because the factors fill in: they have
many more nonzero entries than the matrix. :doc:`../gallery/fill_in` shows
this.

**Missing conditions.** If a condition is missing, the system has no unique
solution. *findiff* notices this from small pivots of the LU decomposition,
estimates the condition number of the scaled matrix, and warns if the system
is singular to working precision, naming the probable cause, e.g. grid points
on the boundary without a condition. A typical case is a problem with
Neumann conditions only, whose solution is fixed only up to a constant.

**Iterative solvers** (GMRES, BiCGSTAB, and others from SciPy) need only
matrix-vector products, so their memory stays proportional to the number of
grid points. They converge well only with a preconditioner. *findiff*'s
``preconditioner="ilu"`` is an incomplete LU decomposition of the
row-scaled matrix: without the scaling it is useless on medium-sized grids
and breaks down on finer ones. The iteration starts from the preconditioned
right-hand side rather than from zero, which avoids a breakdown of BiCGSTAB
for right-hand sides that vanish except in the boundary rows.


Multigrid
---------

.. versionadded:: 0.17.0

**Why simple iterations stall.** Weighted Jacobi updates every unknown from
its residual, :math:`u \leftarrow u + \omega D^{-1}(f - A u)`, with the
diagonal :math:`D` of :math:`A`. For the second derivative on :math:`n`
points, the error component :math:`\sin(m \pi x)` is multiplied in each
sweep by

.. math::

    g(m) = 1 - 2\omega \sin^2\!\left(\frac{m \pi h}{2}\right).

With :math:`\omega = 2/3`, all components in the upper half of the spectrum,
:math:`m > n/2`, shrink by at least a factor of three per sweep, but the
smooth ones barely change: :math:`g(1) \approx 1 - \omega \pi^2 h^2 / 2`.
The number of sweeps grows like :math:`1/h^2`. Jacobi is therefore a poor
solver, but a good **smoother**: after a few sweeps, the error is smooth.

**Coarse grid correction.** A smooth error can be represented on a grid with
half the points. The error :math:`e = u^* - u` solves the residual equation
:math:`A e = r` with :math:`r = f - A u`. On the coarse grid, the restricted
residual :math:`R r` gives the correction :math:`e_c = A_c^{-1} R r`, which is
interpolated back, :math:`u \leftarrow u + P e_c`. *findiff* takes linear
interpolation for :math:`P`, its transpose for :math:`R`, and the
**Galerkin operator** :math:`A_c = R A P` on the coarse grid. This needs no
knowledge of the operator beyond its matrix, so it works for variable
coefficients, first derivatives and non-uniform grids alike.

**Cycles.** The coarse equation is solved the same way, with a coarser grid
again, down to a grid of a few points, where it is solved directly. One
pass down and up is a **V-cycle**; a **W-cycle** visits each coarse grid
twice. As each grid has about :math:`2^{-d}` times the points of the finer
one in :math:`d` dimensions, the coarse grids add at most a third to the
work on the finest one in two or more dimensions, and a cycle costs
:math:`O(N)` operations. For the
Poisson equation in 2D, a V-cycle with two Jacobi sweeps before and after
the correction reduces the residual by a factor of 0.11, with symmetric
Gauss-Seidel by 0.045, on grids from :math:`33^2` to :math:`257^2` points
alike. About ten cycles reach a relative residual of :math:`10^{-10}`, at a cost
that grows linearly with the number of grid points, where a sparse LU
decomposition grows much faster in three dimensions (see
:doc:`the gallery <../gallery/multigrid>`). The Jacobi weights are the best ones for the
Laplacian, :math:`2/3`, :math:`4/5` and :math:`6/7` in one, two and three
dimensions.

**Boundary conditions.** The rows of boundary conditions differ from the
others in size and structure, which disturbs smoothing and the coarse grid
operators. *findiff* eliminates them when the other points form a box: the
conditions :math:`B_{bb} u_b + B_{bi} u_i = g` express the boundary values by
the inner ones, and multigrid works on the Schur complement

.. math::

    S = A_{ii} - A_{ib} B_{bb}^{-1} B_{bi},

the operator on the inner points with the conditions built into the
stencils next to the boundary. A Neumann condition, for instance, turns the
row next to the boundary into :math:`(-\tfrac{2}{3} u_1 + \tfrac{2}{3}
u_2)/h^2`. That is :math:`\tfrac23` of the row :math:`(-u_1 + u_2)/h^2` of a
symmetric matrix, while the next row, :math:`(u_1 - 2 u_2 + u_3)/h^2`, has
its full size. The restriction :math:`R = P^T` adds up the residuals of
neighboring rows, which only gives good coarse grid operators if these rows
belong to one symmetric matrix. With the factor :math:`\tfrac23` in some of
them, the coarse grids correct less and less as the grid gets finer: the
cycles slow down and diverge in the end, with Neumann conditions on three
faces in 2D from about :math:`513^2` points. So the rows that the
elimination changed are multiplied by factors
:math:`d_i` that restore the ratio of the couplings between neighbors that
the operator had before, :math:`d_i S_{ij} / (d_j S_{ji}) = A_{ij} / A_{ji}`,
which makes :math:`S` symmetric for a symmetric operator: :math:`\tfrac32`
next to a Neumann condition, :math:`\tfrac94` where two such faces meet,
and less for Robin conditions. Where the rows that changed couple to each
other, the factors are fitted by least squares in :math:`\log d_i`, a small
system on these rows only. The solution stays the same, and the convergence
factor with Neumann and Robin conditions is that of Dirichlet conditions on
all grids; without the elimination it is 0.7. Conditions at points inside
the domain are kept as rows instead,
scaled to the size and sign of the others. Conditions on derivatives that
are kept as rows as well then, or whose stencils have an accuracy order
above 2, slow the cycles down; one cycle is still a good preconditioner
there.

**Limits.** Point smoothers only work for operators that are close to a
Laplacian:

- With **anisotropic coefficients**, such as :math:`100 u_{xx} + u_{yy}`,
  Jacobi smooths the error only along the strong direction; multigrid then
  needs line smoothers or coarsening in one direction, which *findiff* does
  not have.
- **Convection** :math:`c u_x` is resolved by central differences without
  oscillations only for mesh Péclet numbers :math:`|c| h < 2` (for unit
  diffusion), and each coarser grid doubles :math:`h`. **Waves** :math:`\Delta u + k^2 u` need
  several points per wavelength. On grids where this fails, Jacobi amplifies
  the error. *findiff* estimates the growth per sweep on each new grid by a
  few sweeps on a random vector, and stops the coarsening at the last grid
  where it stays below 1.1.
- **Indefinite problems**, such as the Helmholtz equation with :math:`k^2`
  above the smallest eigenvalue of :math:`-\Delta`, defeat the coarse grid
  correction for the modes near the eigenvalues.
- The **one-sided stencils** of accuracy orders above 2 next to a boundary
  have a diagonal entry of the wrong sign, which no point smoother handles
  (see below).

In the first three cases, a single cycle is still a useful preconditioner
for a Krylov method (``preconditioner="multigrid"``): GMRES needs ten to
fifteen iterations for moderate convection or for the Helmholtz equation
with twenty points per wavelength. Multigrid also solves the linear systems
of implicit time steps, :math:`(I - \theta \Delta t L) u = b`, which are
easier than the Poisson equation, since the identity adds to the diagonal.
**Higher accuracy orders.** For the second derivative of order 4, the
row of the first inner point is the one-sided stencil

.. math::

    \frac{1}{h^2}\left(\tfrac{15}{4} u_1 - \tfrac{77}{6} u_2
    + \tfrac{107}{6} u_3 - 13 u_4 + \tfrac{61}{12} u_5
    - \tfrac{5}{6} u_6\right),

with a positive diagonal entry, where the inner rows have :math:`-\tfrac52`
on it, and the rows of order 6 and 8 have even larger entries of the wrong
sign. Jacobi divides the residual of such a row by its diagonal entry, so it
pushes the error the wrong way, and Gauss-Seidel does no better. But the
operator of order 2 is a good approximation of that of order 4, which can
be seen from their symbols: for the wave :math:`e^{i\theta j}`, the inner
stencils multiply by :math:`-4 s/h^2` and :math:`-(4 s + \tfrac43 s^2)/h^2`,
with :math:`s = \sin^2(\theta/2)`, whose ratio :math:`1 + s/3` lies between
1 and 4/3 for all waves. So the preconditioned matrix
:math:`M_2^{-1} A_4`, with a cycle :math:`M_2^{-1}` of the problem of order
2, has its eigenvalues near this interval, apart from a few that belong to
the rows next to the boundary. GMRES handles such a spectrum in a number of
iterations that does not depend on the grid. This is the
**defect correction** idea of using a simple discretization to solve a more
accurate one. For orders 6 and above, the boundary rows of the two
operators differ too much. The centered boundary stencils of
``boundary="centered"`` have the sign of the inner ones on the diagonal, so
multigrid works on them directly, at any order.

*A Multigrid Tutorial* by Briggs, Henson and McCormick is a gentle
introduction to all of this; the other books in :doc:`references` go
further.

Fast Solvers with the FFT
-------------------------

.. versionadded:: 0.17.0

**Diagonalization.** On a periodic grid of :math:`n` points, an operator
with constant coefficients acts on each grid function by the same stencil
:math:`(c_d)` at every point: its matrix is *circulant*. The Fourier modes
:math:`e^{2\pi i m j / n}` are its eigenvectors, with the eigenvalues

.. math::

    \lambda_m = \sum_d c_d\, e^{i d \theta_m}, \qquad
    \theta_m = \frac{2 \pi m}{n},

the symbol of the stencil (:doc:`../guides/analysis`). With Dirichlet
conditions, the boundary values are known and the :math:`n` inner points
remain. For a symmetric stencil of width 3, :math:`c_{-1} = c_1`, the modes
:math:`\sin(\pi m j / (n+1))`, :math:`m = 1, \ldots, n`, vanish at the
boundary points :math:`j = 0` and :math:`j = n + 1`, and the stencil maps them
to multiples of themselves:

.. math::

    \lambda_m = c_0 + 2 c_1 \cos\theta_m, \qquad \theta_m = \frac{\pi m}{n+1}.

For the second derivative, :math:`\lambda_m = -\frac{4}{h^2}\sin^2(\theta_m /
2)`. In several dimensions, the modes are products of those along the axes,
and the eigenvalues are the symbol at the product of the angles. The system
:math:`A u = f` is then solved by transforming :math:`f` to the modes (the
fast Fourier transform, and the discrete sine transform of type I),
dividing by the eigenvalues and transforming back, with :math:`O(N \log N)`
operations (Hockney, 1965; Buzbee, Golub and Nielson, 1970). The known
boundary values enter the right-hand side of the inner points next to the
boundary.

Wider stencils, such as the second derivative of order 4, need values beyond
the boundary point; *findiff* uses one-sided stencils there, which break the
structure. On periodic axes, any stencil works, including first derivatives
and mixed ones, which give complex eigenvalues. A mode of eigenvalue 0,
such as the constant for the periodic Laplacian, makes the system singular:
it has a solution only if the right-hand side has no part in that mode
(mean zero), and the solution is determined up to the mode.

**Checking the structure.** ``PDE.solve(solver="fft")`` reads the stencil
from one row of the matrix in the middle of the grid, computes the
eigenvalues, and verifies that the transforms reproduce the matrix for two
random vectors. Variable coefficients and non-uniform grids, whose rows
differ, are found this way.

**Preconditioning.** For an operator :math:`A` with variable coefficients,
the operator :math:`B` with the coefficients averaged over the grid is solved
just as fast, and :math:`B^{-1}` is a preconditioner for :math:`A` (Concus
and Golub, 1973). If the coefficient varies between :math:`a_{\min}` and
:math:`a_{\max}`, the eigenvalues of :math:`B^{-1} A` lie in an interval
that depends on :math:`a_{\max} / a_{\min}` but not on the grid, so that the
number of Krylov iterations does not grow as the grid is refined. Stencils
wider than 3 next to Dirichlet conditions are narrowed for :math:`B` to width
3 with the weights of quadratic interpolation, which keep the sum and the
first two moments of the stencil, so that :math:`B` approximates the same
derivative.

Krylov Methods Without Matrices
-------------------------------

.. versionadded:: 0.17.0

**Products instead of matrices.** Krylov methods such as GMRES, BiCGSTAB
and CG build the solution from the vectors :math:`f, A f, A^2 f, \ldots`;
they need the products :math:`A v`, and LSQR and BiCG also
:math:`A^H v`, but never the entries of :math:`A` (Saad, 2003). A
difference operator computes :math:`A v` from the grid values directly, with
its stencils, so the matrix need not be stored: for an operator with
several derivatives and variable coefficients in three dimensions, that
saves tens of numbers per grid point. The price is that the stencils are
applied anew in every product, and that preconditioners which are computed
from the entries, like incomplete LU or algebraic multigrid, are not
available. ``PDE.solve(matrix_free=True)`` keeps the rows of the boundary
conditions, which concern only the boundary points, as a sparse matrix
:math:`B` and applies

.. math::

    A v = (I - P)\, L v + B v,

where :math:`P` selects the points with a condition. Without a
preconditioner, the rows of :math:`B` are scaled to the size of the
diagonal of :math:`L`, as for the direct solver.

**The adjoint.** For the Euclidean inner product of the grid values,
:math:`\langle u, v \rangle = \sum_j \overline{u_j} v_j`, the adjoint
:math:`L^*` with :math:`\langle L u, v \rangle = \langle u, L^* v \rangle`
has the conjugate transpose of the matrix of :math:`L`. It follows the
rules of the transpose,

.. math::

    (L_1 + L_2)^* = L_1^* + L_2^*, \qquad (L_1 L_2)^* = L_2^* L_1^*,
    \qquad (a\, L)^* = L^*\, \overline{a},

where :math:`a` is the multiplication by a coefficient at each point, a
diagonal matrix. A derivative along one axis of a grid of shape
:math:`(n_1, \ldots, n_d)` is :math:`I \otimes \cdots \otimes D \otimes
\cdots \otimes I` with the :math:`n_k \times n_k` matrix :math:`D` of the
derivative along that axis; its adjoint applies :math:`D^H` along the axis.
So ``L.adjoint()`` takes the expression apart and needs only matrices of the
size of one axis, with the one-sided stencils at the boundary in their
transposed place. Operators that are no sum or product of these parts, like
compact schemes, fall back to the transpose of their own matrix.

This is the adjoint of the *discrete* operator. The adjoint of the
differential operator, which one gets by integration by parts, is a
different thing: the transpose of the centered first derivative is its
negative in the interior, as for :math:`\partial_x^* = -\partial_x`, but not
in the rows next to the boundary, and the discrete adjoint of a consistent
scheme need not be consistent itself (Giles and Pierce, 2000).
Summation-by-parts operators (:doc:`summation-by-parts`) are built so that
both agree in a suitable inner product.

**The dot-product test.** An implementation of :math:`A^H` is checked with
random vectors :math:`u` and :math:`v`: :math:`\langle A u, v \rangle` and
:math:`\langle u, A^H v \rangle` must agree to rounding errors, relative to
:math:`\|A u\|\,\|v\|` (Claerbout, 1992). Errors in the boundary rows or in
the conjugation show up as differences of order one. *findiff*'s tests run
it for sums, products, variable and complex coefficients, staggered and
compact operators and all boundary closures.

**Preconditioning.** The number of Krylov iterations for an elliptic
problem grows with its condition number, :math:`O(h^{-2})` for the
Laplacian, unless a preconditioner :math:`M \approx A^{-1}` removes it.
Without the matrix, :math:`M` must be a solver that does not need its
entries either; the fast Poisson solver of the previous section, the exact
inverse of the Laplacian with Dirichlet conditions, is one. For
:math:`a(x)\nabla^2` with :math:`a` between :math:`a_{\min}` and
:math:`a_{\max}`, the eigenvalues of :math:`M A` lie in
:math:`[a_{\min}, a_{\max}]`, together with 1 for the boundary points,
independent of the grid. Matrix-free Newton
methods for nonlinear problems use the same products, with directional
derivatives in place of :math:`A v` (Knoll and Keyes, 2004).

Eigenvalue Problems
-------------------

For :math:`L u = \lambda u` with homogeneous Dirichlet conditions, the values
at the boundary points are zero and not unknowns. *findiff* removes their
rows and columns from the matrix and computes eigenvalues of the matrix of the
interior points with ARPACK (``scipy.sparse.linalg.eigs`` or ``eigsh``). The
eigenvectors are filled up with zeros at the boundary.

The discrete eigenvalues approximate the exact ones best for the smooth,
low modes. For the vibrating string, :math:`u'' = \lambda u` on
:math:`[0, \pi]`, the discrete eigenvalues with ``acc=2`` are known in closed
form (see :doc:`boundaries`),

.. math::

    \lambda_m = -\frac{4}{h^2}\sin^2\!\left(\frac{m h}{2}\right)
    = -m^2 \left(1 - \frac{m^2 h^2}{12} + \ldots\right),

so the relative error grows with the square of the mode number:

.. code:: python

    x = np.linspace(0, np.pi, 200)
    h = x[1] - x[0]
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    eigenvalues, _ = (Diff(0, h) ** 2).eigsh(x.shape, k=5, which="SM", bc=bc)
    np.sort(eigenvalues)[::-1]
    # -0.99998, -3.9997, -8.9983, -15.995, -24.987

**Symmetry.** ``eigsh`` uses the Lanczos method, which needs a symmetric
matrix and returns real eigenvalues. The second derivative with ``acc=2`` is
symmetric after the boundary points are removed, but one-sided stencils of
higher order and non-uniform grids make the matrix non-symmetric. *findiff*
checks this and raises a ``ValueError``; ``eigs`` handles general matrices.
For the symmetric case, the order can be raised by a generalized problem
:math:`L u = \lambda M u`, which both methods accept.

The gallery has eigenvalue problems for a :doc:`drum <../gallery/drum>`, a
:doc:`double well <../gallery/double_well>` and the
:doc:`hydrogen atom <../gallery/hydrogen>`.

Nonlinear equations become nonlinear systems; :doc:`nonlinear-problems`
explains how Newton's method solves them with a sequence of the linear
systems described here.
