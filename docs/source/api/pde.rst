==============================
Partial Differential Equations
==============================

.. automodule:: findiff.pde
    :members:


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
