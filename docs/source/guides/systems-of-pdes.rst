=================
Systems of PDEs
=================

Many problems have several unknown fields that are coupled: the deflection
and the rotation of a beam, the concentrations of reacting species, the
velocity and the pressure of a fluid. ``BlockOperator`` writes the linear
equations of such a system as a matrix of operators, and ``PDE`` solves them
with boundary conditions for each field.

.. code:: python

    import numpy as np
    from findiff import BlockOperator, BoundaryConditions, Diff, Laplacian, PDE

.. versionadded:: 0.17.0


Block Operators
---------------

The system

.. math::

    u'' - v = f, \qquad v'' + u = g

for the fields :math:`u` and :math:`v` has one row per equation and one
column per field:

.. code:: python

    x = np.linspace(0, 1, 81)
    h = x[1] - x[0]
    d2 = Diff(0, h, acc=4) ** 2

    system = BlockOperator([[d2, -1], [1, d2]])

Each block is an operator, a number, which multiplies its field, or
``None`` for a block of zeros. The fields are given by their position, as a
tuple of arrays; applying the block operator gives one array per equation:

.. code:: python

    u, v = np.sin(2 * x), np.exp(x)
    lhs_u, lhs_v = system((u, v))  # u'' - v and v'' + u

``system.matrix([x.shape, x.shape])`` is the sparse matrix of the whole
system, here 162 by 162, for the fields flattened and concatenated in their
order. Block operators of the same layout can be added and subtracted, and
multiplied by numbers.


Solving a System
----------------

``PDE`` takes a block operator, one right-hand side per equation and one
``BoundaryConditions`` per field, and returns one array per field:

.. code:: python

    f = -4 * np.sin(2 * x) - v
    g = v + u

    bc_u = BoundaryConditions(x.shape)
    bc_u[0] = 0
    bc_u[-1] = np.sin(2)
    bc_v = BoundaryConditions(x.shape)
    bc_v[0] = 1
    bc_v[-1] = np.e

    su, sv = PDE(system, (f, g), (bc_u, bc_v)).solve()
    np.abs(su - u).max(), np.abs(sv - v).max()  # 2.2e-09, 1.4e-10

The boundary conditions of a field replace the rows of its equation at
their points, as for a single equation (see :doc:`solving-pdes`), so
equation *i* must live on the points of field *i*. The conditions can be
Dirichlet, Neumann or Robin conditions, but each acts on its own field; a
condition that couples two fields is not possible. A right-hand side can be a
number instead of an array.

A field that appears without derivatives needs no boundary conditions: give
``None`` instead. In :math:`u'' = f`, :math:`v - u = 0`, the field :math:`v`
follows from :math:`u`:

.. code:: python

    algebraic = BlockOperator([[d2, None], [-1, 1]])
    su, sv = PDE(algebraic, (2, np.zeros_like(x)), (bc_u, None)).solve()

The shape of a field without boundary conditions is taken from its
right-hand side, which must be an array then.

The solvers of ``PDE.solve`` work for systems, too: the direct solver
(default), the iterative ones with ``preconditioner="ilu"``, and your own
function. An initial guess ``x0`` is a tuple with one array per field.
Multigrid is not available for systems.


Higher Derivatives as Systems
-----------------------------

An equation with high derivatives can be written as a system of equations
with lower ones. The biharmonic equation :math:`\nabla^4 u = f` with
:math:`u = 0` and :math:`\nabla^2 u = 0` on the boundary, which describes a
simply supported plate, is

.. math::

    \nabla^2 u - v = 0, \qquad \nabla^2 v = f,

where each Laplacian needs one boundary condition:

.. code:: python

    n = 33
    x = y = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y)

    laplace = Laplacian(h=[h, h])
    plate = BlockOperator([[laplace, -1], [None, laplace]])

    bc = BoundaryConditions(X.shape)
    bc[0, :] = bc[-1, :] = bc[:, 0] = bc[:, -1] = 0

    w, m = PDE(plate, (0, 4 * np.pi**4 * exact), (bc, bc)).solve()
    np.abs(w - exact).max()  # 1.6e-03


Eigenvalues
-----------

``eigs`` and ``eigsh`` of a block operator work like those of a single
operator (see :doc:`solving-pdes`). They take one shape per field and,
optionally, one ``BoundaryConditions`` (or ``None``) per field, whose
boundary points are removed, and return the eigenvalues and one array of
eigenvectors per field:

.. code:: python

    x = np.linspace(0, np.pi, 101)
    d2 = Diff(0, x[1] - x[0]) ** 2
    coupled = BlockOperator([[d2, 1], [1, d2]])

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    values, (u, v) = coupled.eigsh([x.shape, x.shape], k=4, which="SM", bcs=[bc, bc])
    values  # -5.0, -3.0, -2.0, 0.0: those of u'' = lambda u, shifted by -1 and +1

``u[:, k]`` and ``v[:, k]`` are the two fields of the *k*-th eigenvector. A
generalized problem takes a block operator ``M`` of the same layout.

The theory is on the page :doc:`../theory/boundary-value-problems`, and the
gallery example :doc:`../gallery/timoshenko_beam` solves a system of two
equations for a thick beam.
