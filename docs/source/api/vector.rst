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

.. autoclass:: findiff.Hessian
    :members: __call__

.. autoclass:: findiff.Jacobian
    :members: __call__

.. autoclass:: findiff.VectorLaplacian
    :members: __call__, matrix

.. autoclass:: findiff.DirectionalDerivative
    :members: matrix

.. autoclass:: findiff.Biharmonic
    :members: matrix



Conservative Form
-----------------

.. autoclass:: findiff.DivGrad
    :members: matrix

.. autoclass:: findiff.Convection
    :members: matrix


Curvilinear Grids
-----------------

.. autoclass:: findiff.CurvilinearGrid
    :members: diff, gradient, divergence, curl, laplacian


Polar, Cylindrical and Spherical Coordinates
--------------------------------------------

.. autoclass:: findiff.PolarGrid
    :members: disk, diff, gradient, divergence, curl, laplacian

.. autoclass:: findiff.CylindricalGrid
    :members: cylinder, diff, gradient, divergence, curl, laplacian

.. autoclass:: findiff.SphericalGrid
    :members: ball, diff, gradient, divergence, curl, laplacian

.. autoclass:: findiff.GridOperator


Grid Generation
---------------

.. autofunction:: findiff.grids.tanh_stretched

.. autofunction:: findiff.grids.geometric

.. autofunction:: findiff.grids.chebyshev_nodes

.. autofunction:: findiff.grids.transfinite


Embedded Boundaries
-------------------

.. autoclass:: findiff.EmbeddedDomain
    :members: inside, diff, laplacian, solve, boundary_terms, boundary_conditions, boundary_points
