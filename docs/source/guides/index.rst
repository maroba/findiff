==========
User Guide
==========

One page per topic. Each page explains a feature with short code examples; for complete
programs with pictures, see the :doc:`gallery <../gallery>`. If you are new to *findiff*, start
with :doc:`../getting-started/index`.


Derivatives
-----------

Differentiate arrays: on uniform, non-uniform, periodic, staggered, cell-centered and curvilinear grids, in
conservative form, in polar, cylindrical and spherical coordinates, with upwind, TVD, ENO, WENO and compact schemes, with filters, of noisy data, of fractional
order, of Python functions, of xarray and dask arrays and on the GPU.

.. toctree::
    :maxdepth: 1

    basic-derivatives
    grids
    staggered-grids
    cell-centered-grids
    upwind-and-weno
    vector-calculus
    conservative-form
    polar-coordinates
    curvilinear-grids
    compact-fd
    filters
    noisy-data
    fractional-derivatives
    error-estimation
    derivatives-of-functions
    xarray-and-dask
    gpu-backends


Building Blocks
---------------

What is behind an operator: the finite difference coefficients, the stencils, the sparse
matrix and symbolic expressions of the schemes, the classical calculus of finite
differences, and the analysis of schemes (symbol, modified wavenumber, stable time steps,
truncation error, modified equation).

.. toctree::
    :maxdepth: 1

    coefficients-and-stencils
    matrix-representation
    symbolic-schemes
    difference-calculus
    analysis


Differential Equations
----------------------

Solve linear and nonlinear boundary value, eigenvalue and time-dependent problems, also in
domains with curved boundaries.

.. toctree::
    :maxdepth: 1

    solving-pdes
    systems-of-pdes
    nonlinear-problems
    mehrstellen
    embedded-boundaries
    time-dependent-pdes
    summation-by-parts
