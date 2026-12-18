======
Theory
======

This part explains the mathematics behind *findiff*: how the finite
difference formulas are derived, how accurate and how stable they are, and
how differential equations become linear systems. Each page also says how
*findiff* implements the method, so that you know what happens when you call
it. The pages build on each other, but each can be read on its own.

The claims on these pages come with small computations you can run, and many
have a picture in the :doc:`gallery <../gallery>`, under *Under the Hood*.
For the practical use of each feature, see the :doc:`user guide
<../guides/index>`.

:doc:`finite-differences`
    Finite difference formulas for any derivative and any set of grid points,
    their accuracy order and their error.

:doc:`operators`
    Partial and mixed derivatives, linear combinations, variable coefficients,
    the sparse matrices of operators, and derivatives of arrays in chunks.

:doc:`boundaries`
    One-sided stencils at the boundary of a grid, their accuracy and their
    stability, and periodic grids.

:doc:`non-uniform-grids`
    Formulas for grids with varying spacing, also periodic ones, and why they
    need more points.

:doc:`curvilinear-grids`
    Grids that follow curved boundaries: metric terms, the conservation form
    of the operators, and free-stream preservation.

:doc:`coordinate-systems`
    Polar, cylindrical and spherical coordinates through the origin and the
    poles, and why the order survives there; stretched grids and transfinite
    interpolation.

:doc:`embedded-boundaries`
    Domains with curved boundaries on rectangular grids: the method of
    Shortley and Weller, and why it is of second order.

:doc:`staggered-grids`
    Derivatives halfway between grid points: their accuracy, odd-even
    decoupling, and the identities of vector calculus they keep.

:doc:`cell-centered-grids`
    Values in cells and conditions on their faces: ghost cells, why the
    solution is more accurate than the truncation error at the boundary, and
    the exact conservation of finite volumes.

:doc:`upwind-schemes`
    Upwind stencils for advection, their damping and stable time steps,
    and the nonlinear TVD, ENO and WENO schemes for jumps and shocks.

:doc:`fourier-analysis`
    How well schemes resolve short waves, numerical dispersion, and compact
    schemes.

:doc:`filters-and-mehrstellen`
    Compact low-pass filters that remove the waves central schemes do not
    damp, and the Mehrstellen Laplacian of fourth order with a compact
    stencil.

:doc:`boundary-value-problems`
    How a differential equation with boundary conditions becomes a linear
    system, systems of equations for several fields, also on staggered
    grids, fields fixed only up to a constant, how they are solved, and
    eigenvalue problems.

:doc:`nonlinear-problems`
    Newton's method for nonlinear equations, Jacobians from stencils and
    from finite differences, and nonlinear implicit time steps.

:doc:`time-dependent`
    The method of lines, stability of time steps, multistep methods,
    systems with algebraic equations, and the checks *findiff* makes before
    it integrates.

:doc:`summation-by-parts`
    Summation-by-parts operators and penalty terms for the boundary
    conditions: time-dependent problems that are stable for any order.

:doc:`error-estimation`
    How *findiff* estimates the error of a derivative without knowing the
    exact result.

:doc:`derivatives-of-functions`
    Derivatives of functions that can be evaluated anywhere: the step that
    balances truncation and round-off, error estimates, Ridders'
    extrapolation and the complex step.

:doc:`noisy-data`
    How differentiation amplifies noise, least squares polynomials
    (Savitzky-Golay), and derivatives regularized by Tikhonov's penalty or
    the total variation.

:doc:`difference-calculus`
    The classical calculus of finite differences: operators as power series,
    interpolation, Gregory's formula, Euler-Maclaurin and difference
    equations.

:doc:`fractional-derivatives`
    Derivatives of non-integer order: the Grünwald-Letnikov formula, Lubich's
    formulas of higher order with starting weights, and shifted formulas that
    keep fractional diffusion stable.

:doc:`references`
    Books and articles for further reading.

.. toctree::
    :hidden:

    finite-differences
    operators
    boundaries
    non-uniform-grids
    curvilinear-grids
    coordinate-systems
    embedded-boundaries
    staggered-grids
    cell-centered-grids
    upwind-schemes
    fourier-analysis
    filters-and-mehrstellen
    boundary-value-problems
    nonlinear-problems
    time-dependent
    summation-by-parts
    error-estimation
    derivatives-of-functions
    noisy-data
    difference-calculus
    fractional-derivatives
    references
