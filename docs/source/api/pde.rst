==============================
Partial Differential Equations
==============================

.. automodule:: findiff.pde
    :members:


Cell-Centered Grids
-------------------

.. autoclass:: findiff.CellBoundaryConditions
    :members: dirichlet, neumann, apply, matrix


Systems of Equations
--------------------

.. autoclass:: findiff.BlockOperator
    :members: shape, matrix, eigs, eigsh


Nonlinear Problems
------------------

.. autoclass:: findiff.NonlinearPDE
    :members: solve


Perfectly Matched Layers
------------------------

.. autoclass:: findiff.PML
    :members: laplacian, diff, damping, stretch, sigma, interior


Multigrid
---------

.. autoclass:: findiff.Multigrid
    :members: solve, cycle, aslinearoperator, grids


Fast Poisson Solver
-------------------

.. autoclass:: findiff.FastPoisson
    :members: solve, eigenvalues, aslinearoperator
