=======================
Matrix Representation
=======================

``Diff`` objects can be converted to sparse matrix representations.
This is useful for eigenvalue problems or when you need to solve
linear systems involving differential operators.


Basic usage
-----------

.. code:: python

    import numpy as np
    from findiff import Diff

    x = np.linspace(0, 6, 7)
    d2_dx2 = Diff(0, x[1] - x[0]) ** 2

    mat = d2_dx2.matrix(x.shape)
    print(mat.toarray())

Output:

.. code:: python

    [[ 2. -5.  4. -1.  0.  0.  0.]
     [ 1. -2.  1.  0.  0.  0.  0.]
     [ 0.  1. -2.  1.  0.  0.  0.]
     [ 0.  0.  1. -2.  1.  0.  0.]
     [ 0.  0.  0.  1. -2.  1.  0.]
     [ 0.  0.  0.  0.  1. -2.  1.]
     [ 0.  0.  0. -1.  4. -5.  2.]]

The returned matrix is a ``scipy.sparse`` matrix.


Eigenvalue Problems
--------------------

Differential operators have built-in ``eigs`` and ``eigsh`` methods for
solving eigenvalue problems directly.

**Example: 1D quantum harmonic oscillator**

.. math::

    -\frac{1}{2}\frac{d^2\psi}{dx^2} + \frac{1}{2}x^2\psi = E\,\psi

The exact eigenvalues are :math:`E_n = n + \tfrac{1}{2}`.

.. code:: python

    from findiff import Diff, Identity, BoundaryConditions

    n = 300
    x = np.linspace(-8, 8, n)
    dx = x[1] - x[0]

    H = -0.5 * Diff(0, dx)**2 + 0.5 * x**2 * Identity()

    bc = BoundaryConditions((n,))
    bc[0] = 0
    bc[-1] = 0

    eigenvalues, eigenvectors = H.eigsh((n,), k=6, which='SM', bc=bc)
    # eigenvalues ≈ [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]

The ``eigsh`` method is for symmetric operators (Laplacian, Hamiltonian).
Use ``eigs`` for general (non-symmetric) operators.

.. note::

   What counts is the symmetry of the *matrix*, after the boundary points
   have been eliminated. A symmetric operator has a symmetric matrix on
   periodic grids, and on equidistant grids with Dirichlet conditions for
   ``acc=2``. For higher accuracy orders the one-sided stencils near a
   non-periodic boundary make the matrix non-symmetric, and so do
   non-uniform grids. ``eigsh`` raises a ``ValueError`` in these cases
   instead of returning wrong eigenvalues; use ``eigs`` then.

**Key parameters:**

- ``k``: number of eigenvalues to compute
- ``which``: which eigenvalues — ``'SM'`` (smallest magnitude),
  ``'SA'`` (smallest algebraic), ``'LM'`` (largest magnitude)
- ``bc``: a ``BoundaryConditions`` object; boundary DOFs are eliminated
  (homogeneous Dirichlet)
- ``sigma``: shift for shift-invert mode (finds eigenvalues near ``sigma``)
- ``M``: another operator for generalized problems :math:`L\psi = \lambda M\psi`

Eigenvectors are returned with shape ``(*grid_shape, k)``, so
``eigenvectors[..., i]`` is the *i*-th eigenvector on the grid.

**Example: 3D Schrodinger equation**

.. math::

    -\frac{1}{2}\nabla^2 \psi + V\,\psi = E\,\psi

.. code:: python

    laplace = Diff(0, dx)**2 + Diff(1, dy)**2 + Diff(2, dz)**2
    H = -0.5 * laplace + V * Identity()

    bc = BoundaryConditions(shape)
    bc[0, :, :] = 0
    bc[-1, :, :] = 0
    bc[:, 0, :] = 0
    bc[:, -1, :] = 0
    bc[:, :, 0] = 0
    bc[:, :, -1] = 0

    eigenvalues, eigenvectors = H.eigsh(shape, k=6, which='SM', bc=bc)

Adjoint Operators and Linear Operators
--------------------------------------

.. versionadded:: 0.17.0

``L.adjoint()`` returns the adjoint :math:`L^*` of a linear operator with
respect to the Euclidean inner product of the grid values,

.. math::

    \langle L u, v \rangle = \langle u, L^* v \rangle,
    \qquad \langle u, v \rangle = \sum_j \overline{u_j}\, v_j .

Its matrix is the conjugate transpose of the matrix of ``L``, with the
one-sided stencils at the boundary, but it is applied like ``L`` itself,
without that matrix: sums and products are taken apart, coefficients are
conjugated, and each derivative applies the transpose of its matrix along
its axis, a matrix of the size of one axis only. The dot-product test checks
this to rounding errors:

.. code:: python

    import numpy as np
    from findiff import Diff

    x = np.linspace(0, 1, 101)
    y = np.linspace(0, 2, 81)
    X, Y = np.meshgrid(x, y, indexing="ij")
    dx, dy = x[1] - x[0], y[1] - y[0]

    L = (1 + X * Y) * Diff(0, dx) ** 2 + Diff(1, dy, acc=4) * Diff(0, dx) + 2j * Diff(1, dy)
    L_adjoint = L.adjoint()

    rng = np.random.default_rng(0)
    u = rng.standard_normal(X.shape)
    v = rng.standard_normal(X.shape)
    left = np.vdot(L(u), v)
    right = np.vdot(u, L_adjoint(v))
    abs(left - right) / abs(left)  # about 1e-16

The adjoint of the adjoint is the operator again, and adjoints are
expressions like others: they can be added, multiplied and applied to
arrays, but they have no matrix-free inverse, and nonlinear operators such
as TVD, ENO or WENO schemes have no adjoint (``ValueError``). Staggered
operators map between grids of different shapes; their adjoint maps back.

``L.aslinearoperator(shape)`` wraps the operator for SciPy: a
``scipy.sparse.linalg.LinearOperator`` whose ``matvec`` applies ``L`` to the
flattened grid values and ``rmatvec`` its adjoint. SciPy's Krylov solvers,
``eigs``, ``svds``, ``lsqr`` and ``lsmr`` then work without the matrix:

.. code:: python

    from scipy.sparse.linalg import eigs, svds

    A = L.aslinearoperator(X.shape)
    A.shape  # (8181, 8181)
    largest = svds(A, k=1, return_singular_vectors=False)

The matrix of an operator with a few derivatives on a large 3D grid needs
some ten numbers per grid point; the matrix-free operator needs none, at
the cost of recomputing the stencils in every product. To solve boundary
value problems this way, see the section on matrix-free solves in
:doc:`solving-pdes`, and for the theory
:doc:`../theory/boundary-value-problems`.
