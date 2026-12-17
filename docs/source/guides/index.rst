==========
User Guide
==========

One page per topic. Each page explains a feature with short code examples; for complete
programs with pictures, see the :doc:`gallery <../gallery>`. If you are new to *findiff*, start
with :doc:`../getting-started/index`.


Derivatives
-----------

Differentiate arrays: on uniform, non-uniform and periodic grids, in curvilinear coordinates,
with compact schemes and on the GPU.

.. toctree::
    :maxdepth: 1

    basic-derivatives
    non-uniform-grids
    periodic-bc
    vector-calculus
    polar-coordinates
    compact-fd
    error-estimation
    gpu-backends


Building Blocks
---------------

What is behind an operator: the finite difference coefficients, the stencils, the sparse
matrix and symbolic expressions of the schemes.

.. toctree::
    :maxdepth: 1

    coefficients-and-stencils
    matrix-representation
    symbolic-schemes


Differential Equations
----------------------

Solve linear boundary value, eigenvalue and time-dependent problems.

.. toctree::
    :maxdepth: 1

    solving-pdes
    boundary-conditions
    time-dependent-pdes
