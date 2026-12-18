===============
Vector Calculus
===============

.. autoclass:: findiff.Gradient
    :members:
    :undoc-members:
    :inherited-members:

.. autoclass:: findiff.Divergence
    :members:
    :undoc-members:
    :inherited-members:

.. autoclass:: findiff.Curl
    :members:
    :undoc-members:
    :inherited-members:

.. autoclass:: findiff.Laplacian
    :members:
    :undoc-members:
    :inherited-members:

.. autoclass:: findiff.MehrstellenLaplacian
    :members: rhs, matrix



Conservative Form
-----------------

.. autoclass:: findiff.DivGrad
    :members: matrix

.. autoclass:: findiff.Convection
    :members: matrix


Curvilinear Grids
-----------------

.. autoclass:: findiff.CurvilinearGrid
    :members: diff, gradient, divergence, laplacian


Embedded Boundaries
-------------------

.. autoclass:: findiff.EmbeddedDomain
    :members: inside, diff, laplacian, solve, boundary_terms, boundary_conditions, boundary_points
