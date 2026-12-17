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
