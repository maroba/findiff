# Change Log

## Version 0.17.1

- `derivative(f, x, richardson=True)` and `gradient`, `jacobian` and `hessian` with
  `richardson=True` returned wrong values with small error estimates for functions that vary
  on a scale far below `max(|x|, 1)`, for example `sin` at `x = 250` (error 0.26, estimate
  0.02), a narrow peak far from the origin or a kink next to the point: the first steps of
  Ridders' method, `0.1 * max(|x|, 1)`, were larger than the scale of the function (#174). The
  result is now checked against a plain difference of order 2 with its small step, which costs
  2 stencils. Where the two contradict each other, plain differences with smaller steps find
  the scale of the function, down to `1e-9 * max(|x|, 1)`, and the extrapolation starts again
  from steps that fit it; `sin` at 250 now has the error 2e-15. Where no start agrees with the
  plain difference, the error estimate is at least the distance between the two. A given
  `step` is taken as it is and not checked. The theory page "Derivatives of Functions" has a
  new section on the check and its limits.
- The steps of `derivative`, `gradient`, `jacobian` and `hessian` are rounded so that the
  points of the stencil are floating point numbers, and the error estimates count the
  round-off of the argument, `eps * |x| * |f'(x)|`, which dominates far from the origin for
  functions like `cos(3 * x)`. Results change in the last digits, and the error estimates are
  larger, by a factor of about 2 near the origin and by more far from it. Ridders' method no
  longer evaluates its first stencil twice.
- Non-uniform grids with integer coordinates, such as `Diff(0, np.arange(40) * 1000, acc=6)`,
  gave less accurate or wrong derivatives without a warning: the powers of the coordinate
  differences in the equations for the weights overflowed 64 bit integers (second derivative
  with `acc=6` on this grid: error 1e-3 instead of 5e-8). Integer coordinates are now converted
  to floating point numbers, also in `findiff.coefs.coefficients_non_uni`.
- `Stencil` raises a `ValueError` if its points cannot represent the derivative, instead of
  returning an empty stencil or the stencil of another derivative: `Stencil([-1, 0, 1],
  {(3,): 1})` and the mixed derivative `{(1, 1): 1}` on the five points of a cross gave `{}`,
  and `{(0, 2): 1}` on the four diagonal neighbors gave the Laplacian. It also raises for
  offsets that are not integers, which were truncated, and for derivatives with another number
  of orders than axes. `Stencil.accuracy` no longer depends on the spacing; it was `None` for
  spacings above about 1400. A stencil with offsets whose powers exceed 64 bit integers (25
  points along an axis) no longer fails with a casting error.
- An operator with a number to the right of a derivative, like `(Diff(0, h) * 2)(f)` or
  `(Diff(0, h) + 2)(f)`, repeated `f` if it was a list or a tuple and returned an array of
  twice the length, or failed. Lists and tuples are converted to arrays first.
- `Diff(axis, h, optimized=n)` on a grid with fewer than `n - 1` points raises a
  `GridSizeError` instead of a `ValueError` about shapes that cannot be broadcast.
- `eigs`, `eigsh` and `stencil` accept the shape of a 1D grid as a number, as `matrix` does.
  The matrix of a complex multiple of the identity (`ScalarOperator(2j)`) is complex instead
  of failing.
- `SymbolicDiff` on a mesh that is not equidistant returned wrong formulas for all stencils
  but those with the offsets 0 and 1: the distances between the points were multiplied by the
  offsets again.
- Upwind derivatives, derivatives on staggered grids and `Interpolation` gave wrong values
  without a warning on coordinates that decrease, such as a latitude from north to south: the
  points of the stencils were searched as if the coordinates increased. "Upstream" refers to
  the coordinate, as before, not to the index.
- dask arrays: a last chunk smaller than the stencil, as in 101 points in chunks of 100,
  failed with an `IndexError`; a complex coefficient applied to a real array lost its
  imaginary part; and even derivatives on non-uniform grids, and all derivatives on periodic
  non-uniform grids, differed from the result for the whole array next to the borders between
  chunks.
- `Diff("x", periodic=True) * Diff("x")` and other products of derivatives along a named
  dimension with different settings were merged into one derivative with the settings of the
  left factor. They are now applied one after the other, as for axes given by their index.
- `tv_derivative` of constant data failed with a `LinAlgError` or ran through all its
  iterations; it returns zeros.
- `estimate_error` of operators without a derivative whose accuracy order can be raised
  (`FractionalDiff`, `SmoothDiff`) reported an error of exactly zero; it raises a
  `ValueError`.
- `TimeDependentPDE.solve` with the SciPy integrators (`"RK45"`, `"DOP853"`, `"BDF"`, ...)
  dropped the imaginary part of the time derivative for an operator with complex coefficients
  and real initial values, and returned a real, wrong solution.
- `WENO` returned NaN for an array of zeros, for example for a wave that enters an empty
  domain, and for data so small or large that their squares underflow or overflow. The
  smoothness of the data is now measured relative to the size of their variation.
- A callback of `TimeDependentPDE.solve` that returns a NumPy `False`, as a comparison of
  NumPy numbers does, stops the integration, like the Python `False`.
- `MehrstellenLaplacian.set_accuracy` replaced the second differences inside the scheme by
  wider ones and reduced it to second order without a warning; it raises a
  `NotImplementedError`, as `set_grid` does.
- `DivGrad` dropped the imaginary part of a coefficient given at the midpoints.
- `indefinite_sum` and `euler_maclaurin` with the summand given as a string treated it as a
  constant if the summation variable was a symbol with assumptions, such as
  `symbols("k", positive=True)`.
- `Diff(axis, h, scheme=scheme)` with a compact scheme defined for another derivative than the
  one taken, on a uniform grid, used the left-hand side of the scheme as it was, with a larger
  error than on the same grid given by its coordinates and than `symbol` reports. It now uses
  the scheme of the same family for the derivative taken, as on non-uniform grids.
- Robin conditions with coefficient arrays that have the shape of the selected points, as in
  `bc[:, 0] = alpha_x, Diff(1, hy), 1.0, g`, took the coefficients along the wrong axis on
  square grids, without a warning, and were rejected on other grids. A tuple of four boundary
  values was read as a Robin condition; it raises a `ValueError`, like tuples of other
  lengths.
- Time-dependent boundary values given as arrays along edges that share a corner, as in
  `bc[0, :] = lambda t: g(t)[0, :]` followed by `bc[:, 0] = ...`, failed with a `ValueError`
  about the shape of the values.
- `PDE.solve` kept the matrix of its first call: after `set_accuracy` or `set_grid` on the
  operator, or after assigning another operator to `pde.lhs`, it solved the old problem. The
  adjoint and the `rmatvec` of `aslinearoperator` kept their matrices in the same way. Both
  now follow the operator.
- `pin` together with `solver="multigrid"` or `preconditioner="multigrid"` did not converge,
  with a message about accuracy orders: the pinned point is now treated like a point with a
  Dirichlet condition.
- `solver="bicgstab"` reported a breakdown for right-hand sides of small norm (about 1e-12
  and below), which made `NonlinearPDE.solve(solver="bicgstab")` fail in the last Newton
  step. The system is solved for the right-hand side scaled to norm 1.
- `solver="fft"` rejected grids with 4 points along an axis with Dirichlet conditions.
  `preconditioner="fft"` rejected Neumann and Robin conditions, with a message that
  recommended `preconditioner="fft"`; it now takes them, and names other preconditioners
  where it cannot be used.
- `EmbeddedDomain.solve` dropped the imaginary part of a complex right-hand side and of
  complex boundary values.
- Cell-centered grids: operators with `acc` of 4 and above and a coefficient array inside a
  derivative, such as `DivGrad` with a coefficient that is not linear, were only of order 2
  to 3, because the coefficient was extended into the ghost cells by straight lines. On
  uniform grids it is now extended with the accuracy order of the operator. Upwind
  derivatives with a velocity array failed with `CellBoundaryConditions`.
- Crank-Nicolson and the other implicit one-step methods were only of first order in time
  with Neumann or Robin conditions if the initial values did not fulfil the discrete
  conditions (a rod of uniform temperature that starts to cool at its end). The values at the
  boundary points are now taken from the conditions at the start, as for Dirichlet conditions
  and as the SciPy integrators do.
- `verlet` with a `filter` that changes the solution in place reused the acceleration of the
  values before the filter.
- `PDE.solve(correct=4)` with `DivGrad` or `Convection` in the operator gained no order,
  without a warning: the derivatives inside got the higher order, the coefficient between
  them did not. It raises a `ValueError` now; create these operators with the higher `acc`.
- `DivGrad` with `acc` of 4 and above gave negative coefficients at the midpoints next to a
  jump of a positive coefficient, and a matrix with positive eigenvalues: the interpolation of
  order `acc` overshoots there, between the values 1, 1, 1, 100 to -5.2 (largest eigenvalue
  1.1e+04 for a jump from 1 to 100 on 40 periodic points, where `u_t = L u` blows up). Where
  the interpolated value is not between half the smaller and twice the larger of its two
  neighbors, the interpolation of order 2 now takes its place, also with `average="harmonic"`
  (for `1/a`), for the real and the imaginary part of complex coefficients and on non-uniform
  and periodic grids. A positive coefficient is positive at the midpoints for every `acc`, and
  the matrix on a periodic uniform grid has no positive eigenvalue. Coefficients that the grid
  resolves are interpolated as before and keep the order `acc`.
- `DivGrad(..., location="cells")` extrapolated the coefficient to the faces at the boundary
  without a bound, for every `acc`: next to the cells 1, 100 the face got -48.5 with `acc=2`,
  and with `acc=4` and `average="harmonic"` next to the cells 1, 1, 100, 100 the value 100.
  The value at a boundary face is now kept between half and twice the value of its cell, or
  between zero and twice of it where the coefficient falls towards the boundary, as the
  radius does on an axis; otherwise the value of the cell is used.
- `CellBoundaryConditions` continued coefficient arrays into the ghost cells with a
  polynomial of the degree `acc - 1` also through a jump, which left the range of the values
  by a multiple of the jump (for a jump from 1 to 100 behind the fifth cell, the face
  coefficients of `DivGrad` with `acc=6` were continued down to -25089, and still down to
  -6236 with the bounded coefficients). Where the values next to the boundary are not
  resolved (their differences of the order `acc - 1` are larger than half their largest
  first difference), the array is now continued with its value at the boundary. Together
  with the two changes above, the matrix for a coefficient that jumps from 1 to 100 one to
  five cells from the boundary has no eigenvalue with a positive real part for `acc` 2, 4
  and 6 (before: for 30 of 48 combinations of the place of the jump, `acc`, `average` and the
  kind of boundary condition). With `acc` of 4 and above, other jumps within a few cells of
  the boundary can still give such eigenvalues (for a jump from 100 to 1 behind the first
  cell, for example); the guide on the conservative form recommends `acc=2` for coefficients
  that jump.
- `Laplacian` differentiated along fewer axes than the array has, without a warning:
  `Laplacian(h=0.1)(f)` and `Laplacian()(f)` for an array `f` with two axes returned only the
  second derivative along the first axis. Applying a `Laplacian`, a `Biharmonic` or a
  `DirectionalDerivative` to an array, or asking for its matrix for a shape, with another
  number of axes than `h` or `coords` has entries raises a `ValueError`. `Laplacian(h=[dx,
  dy])` and the forms for one axis, `Laplacian(h=dx)` and `Laplacian(h=[dx])`, work as before.
- `SphericalGrid.ball`: the Laplacian, the divergence and the curl had errors that did not
  fall with the step next to the origin and the axis for `acc=2` (order `acc - 2`; the
  Laplacian of `x * exp(z)` was wrong by 1.1 to 1.2 on every grid, the divergence of a field
  that does not vanish at the origin by 3.0), where the documentation promised one order less
  than `acc`. The derivatives with respect to the angle of the functions `cos(phi)` and
  `sin(phi)`, which smooth fields follow next to the origin and the axis, had a relative error
  of the order `step**acc`, divided there by `r * sin(theta)` of the order `step**2`. The
  stencils of the angular derivatives of `PolarGrid`, `CylindricalGrid` and `SphericalGrid`
  are now scaled so that they are exact for `cos(phi)` and `sin(phi)`, which changes them by
  the order of their error (for `acc=2` the first derivative is divided by `2 * sin(step)`
  instead of `2 * step`). The gradient, the divergence and the curl have the order `acc` at
  all grid points of disks, cylinders, balls and shells (divergence and curl were one order
  less accurate next to the origin of a disk), and the Laplacian is one order less accurate
  in the rings next to the origin and the poles, as documented. Results on these grids change
  by the order of their error.
- `CurvilinearGrid.laplacian()` was one order less accurate than `acc` on the grid lines next
  to a boundary that is not periodic (for `acc=2` of first order at best on the first two
  lines): the error of the metric terms inside the outer derivative changes where the
  one-sided stencils take over. The coefficients inside the outer derivative
  are now computed with differences of the order `acc + 2`, on grids with enough points for
  them, and the Laplacian with `acc=2` is of second order at all grid points. From `acc=4`
  on, it remains one order less accurate on the `acc - 1` lines next to such a boundary, like
  `DivGrad`, because the stencils at the first midpoints are one-sided; the documentation says
  so now, also for `DivGrad`. Solutions of boundary value problems had and have the order
  `acc`.
- The documentation said that `DivGrad(..., location="cells")` with `CellBoundaryConditions`
  balances the sum of the divergence over the cells with the flux through the boundary up to
  rounding. This holds for `acc=2`. For higher orders the fluxes through the inner faces
  cancel as well, but the sum differs from the flux through the boundary by the order `h**2`
  (5.6e-04 for `a = 1 + x**2`, `u = sin(2 * x)` on 20 cells), like the midpoint rule for the
  integral of the exact divergence; the docstrings, the guide and the theory page on
  cell-centered grids say so now. The exact solution for a coefficient that jumps at a
  midpoint with `average="harmonic"` is likewise a property of `acc=2`.
- `CompactScheme.get_accuracy` reported an accuracy order for coefficients given to the
  constructor that do not fit the left-hand side, for example 2 for `CompactScheme(1, {-1:
  0.25, 0: 1, 1: 0.25}, [-1, 0, 1], coefficients=[-0.5, 0, 0.5])`, whose error is 0.33 for
  `sin` on every grid. It returns 0 for such a scheme, and a negative number if the error
  grows on finer grids. The scheme itself is used as before.
- `FractionalDiff` with a high `acc` lost its accuracy on grids of more than a few hundred
  points and returned values without a correct digit on larger ones, without a warning: the
  starting weights are small differences of numbers that grow like a power of the number of
  points, and nothing was left of them in floating point numbers. The Caputo derivative of
  order 1.5 of `exp(x)` with `acc=6` had the relative error 5e-4 on 1601 points and 15 on 6401
  points; the errors are now 2e-8 and 3e-7, the round-off of the sum. The weights are computed
  with integers of as many bits as the number of points needs, so the accuracy order holds on
  grids of any size, up to the round-off of the sum itself, about `1e-16 / h**alpha` times the
  size of the data and more for a high `acc`. The weights also change on small grids: for
  `alpha = 2.5`, `acc=6` and 60 points, they were off by up to 5e-5 of the largest one and are
  now off by 2e-11. This did not show for smooth functions, but for other data: for noise on
  401 points, `alpha = 1.5` and `acc=6`, the result was off by more than its size.
  `exponents` that are not integers take longer on large grids: 3 seconds for three of them
  on 10000 points.
- `findiff.fractional.fractional_weights` lost up to 7 digits: for `alpha = 2.5` and `acc=6`,
  the weights had relative errors of 1e-10 from the 100th one on and of up to 1e-9, and the
  sum of 30000 weights, 2.8e-12, came out as 2.3e-12. The weights are now rounded correctly.
  For orders that are non-negative integers, the weights beyond the last one of the difference
  formula are exactly zero; `fractional_weights(2, 8, acc=3)[7]` was 7e-17.
- `FractionalDiff` and `SmoothDiff` return single precision for single precision data, as
  `Diff` does; they returned double precision. With dask arrays, all operators return the
  precision that they return for NumPy arrays; `float32` came back as `float64` and
  `complex64` as `complex128`.
- `Diff("lon", period=360)` applied to a DataArray whose coordinate is uniform raised a
  `ValueError` ("`period` is only needed for ... a non-uniform grid"), while it worked for a
  coordinate that is not uniform. A period of the number of points times the spacing now gives
  the periodic uniform grid, with the result of `periodic=True`. With another period, the step
  across the end of the period differs from the others, and the grid is treated as the
  non-uniform periodic grid that it is, as with `Diff(axis, coordinates, period=...)`.
- `SmoothDiff(..., degree=0, deriv=0)`, the moving average, was refused although the degree
  only has to be at least `deriv`. The window has at least 3 points.
- `SmoothDiff.set_grid` had no effect: `(SmoothDiff(0, 0.01) + Diff(0)).set_grid({0: 0.5})`
  left the spacing 0.01 in the first operator. It now takes the spacing or the coordinates of
  its axis from the grid, and keeps its own if the grid does not have this axis.
- `tv_derivative` returned its last iterate without a word when `iterations` did not suffice
  for the tolerance; with `iterations=3` the example of its docstring is off by 0.9, and the
  default of 10000 iterations does not always suffice for 400 points. It now gives a
  `RuntimeWarning` that says by how much the tolerances are missed.
- `SymbolicDiff` raises a `ValueError` that names the problem, instead of a bare `IndexError`,
  if there are not more offsets than the degree of the derivative or if offsets repeat, and
  for a degree that is not a non-negative integer; a negative degree gave the formula of
  another derivative.
- `findiff.grids.geometric`, `tanh_stretched` and `chebyshev_nodes` returned NaN (with
  overflow warnings) or coordinates that repeat when the smallest spacing is below the
  resolution of floating point numbers, as in `geometric(0, 1, 2000, ratio=1.5)` or
  `tanh_stretched(0, 1, 100, strength=50)`. They raise a `ValueError`.
- A `Diff` on a non-uniform grid kept a reference to the coordinate array it was given. If
  the array was changed in place afterwards, the operator used the old coordinates where it
  had already computed its weights and the new ones elsewhere, for example for another
  accuracy order. The grid axis now keeps a copy of the coordinates (8 bytes per point).
- Guides: the numbers printed in the guide on noisy data come out when its examples are run
  from top to bottom, also if some are left out; the guide on fractional derivatives named
  the result of `acc=1` (1e75) for an unstable computation with `acc=2` (1e46); the guide on
  basic derivatives showed the result of `coefficients` in an old form. The guide on xarray
  says what a DataArray to the left of an operator does: xarray evaluates `c * Diff("x")` and
  raises a `ValueError`; write `c * Diff("x")(u)` or `c.values * Diff("x")`.
- `stable_time_step` failed with "The eigenvalues of the operator could not be estimated" on
  grids with more than 400 points for upwind differences and for advection with diffusion, and
  `TimeDependentPDE.solve` then skipped its warning about an unstable explicit time step:
  forward Euler with first order upwind differences at the Courant number 3 warned on 400
  points and not on 401. On such grids the values of the symbol of the operator now take the
  place of the eigenvalues; on periodic grids they are the eigenvalues, and the results agree
  with those from all eigenvalues to about 0.1 % on 800 and 1500 points. For operators with
  coefficient arrays, the symbol with frozen coefficients is used where the eigenvalues cannot
  be estimated (a velocity field `1 + 0.5 * sin(2 * pi * x)` with first order upwind
  differences on 1000 points: `h / max(a)`).
- `stable_time_step` and the time step check of `solve` took the eigenvalues alone also for
  operators whose matrix is not normal, such as upwind differences with an inflow boundary.
  For first order upwind differences all eigenvalues are `-a / h`, so that forward Euler was
  called stable up to the Courant number 2, while a pulse advected at 1.5 left values of 1e9
  on 100 points and 1e55 on 300 points behind without a warning; with `acc=2` and `rk4` at
  1.5 (limit of the eigenvalues: 1.86) it was 1e201. For such operators the symbol at all
  wavenumbers counts as well (the von Neumann condition): the limits are the Courant numbers
  1 for forward Euler and 1.39 for `rk4` with `acc=1`, and 0.70 for `rk4` with `acc=2`.
  `solve` now also warns for runs on such grids in which the growth stays small, with Courant
  numbers between this limit and the one of the eigenvalues (third order upwind differences
  with `rk4` at 1.8, where the limit is 1.75).
- `stable_time_step` returned small numbers that only reflected the tolerance of its search
  where no time step is stable: for centered differences of the advection equation on 30
  points 5.6e-05 with `ssprk2` and 4.7e-05 with `ab2` and `bdf3`. It returns 0 there, as it
  did for forward Euler. For an operator with a growing mode, like `u_t = u_xx + 5 u`, the
  implicit methods gave 0 (`backward-euler`), 4.6e-05 (`crank-nicolson`) and 2.9e-05 (`bdf2`)
  with warnings about a division by zero; modes that grow in the exact solution may now grow
  up to twice as fast, which gives 0.159, 0.383 and 0.275. A second derivative with `acc=6`
  and without boundary conditions has such modes; `rk4` gave 0.0025 `h**2` on up to 400 points
  and 0.46 `h**2` on more, and gives 0.46 `h**2` now. The eigenvalue zero of a second
  derivative without boundary conditions is computed as a cluster of small numbers in all
  directions of the complex plane, which made the result 0 for forward Euler with `acc=4` and,
  depending on the number of points, with `acc=2`; such eigenvalues are recognized by their
  eigenvectors and no longer count. With forward Euler, limits below about `1e-5 / |eigenvalue|`
  cannot be told from 0 and are returned as 0. The docstring states what is returned.
- `WENO` oscillated at jumps of data with a large mean: `eps` was relative to the square of the
  largest absolute value of the data, so that a constant added to the data changed the
  weights. A square wave of height 1 advected with `ssprk3` had over- and undershoots of 3e-4
  without an offset, 0.03 with the offset 100 and 0.08 with 1e4. `eps` is now relative to the
  square of the variation of the data, its largest minus its smallest value, and the result
  does not depend on a constant added to the data (3e-4 for all offsets). Results for data
  of both signs change a little, since the variation of a sine is twice its largest value.
- For problems of second order in time, `MOLSolution.v` at Dirichlet points was not the time
  derivative of the boundary values with the methods `verlet`, `rk4` and `crank-nicolson`,
  but the integral of the operator applied to the solution there: for the wave equation with
  `u(0, t) = sin(5 t)` on 101 points -4.2069 at `t = 2` instead of -4.1954, and values up to
  0.09 at a fixed end. It is now the time derivative of the boundary values, as with the
  integrators of SciPy. The values at the other points are the same as before.
- Documentation: upwind stencils of even accuracy order take two points more from upstream
  than from downstream, not one (`acc=4` uses the points `i - 3` to `i + 1`), and only the
  one for `acc=2` ends at the point itself. `ENO(..., order=2)` is of first order at smooth
  extrema and of second order elsewhere and in the mean; the docstring said it was of second
  order wherever the function is smooth.
- `solver="multigrid"` and `Multigrid` needed more and more cycles on finer grids when a face
  had a Neumann or Robin condition, and diverged in the end: with Neumann conditions on three
  faces of a square 11, 21 and 64 cycles on 65^2, 129^2 and 257^2 points and no convergence on
  513^2, and in 1D 10 and 52 cycles on 513 and 2049 points and none on 8193. Eliminating such a
  condition leaves the rows next to it multiplied by a factor (2/3 for the one-sided stencil of
  order 2), which the coarse grid operators with the restriction `R = P^T` do not tolerate.
  These rows are now multiplied by factors that restore the symmetry of the couplings between
  neighbors (3/2 next to a Neumann face, 9/4 where two meet); the solution is the same, and
  the cycles are those of Dirichlet conditions, 8 to 11 on all these grids. Problems with
  Dirichlet conditions only are solved as before. The documentation names the cases that are
  still slow: conditions on derivatives of accuracy orders above 2, or together with
  conditions at points inside the grid; multigrid as a preconditioner works there.
- `NonlinearPDE` with `sparsity=` set to an operator without entries on the diagonal, such as
  the centered first derivative for `u' + u**2 = 0`, built a Jacobian without the derivative
  of the nonlinear term, and Newton's method did not converge in 50 steps. The diagonal now
  always belongs to the pattern.
- `BoundaryConditions` took boundary values and Robin coefficients from any array with as many
  entries as the grid, for example the transposed array on a grid of shape (5, 7), and read
  them in the wrong order. An array on the whole grid must have the shape of the grid or be
  flat; other shapes raise a `ValueError`.
- `solver="minres"` with `preconditioner="multigrid"` or `"fft"` raised SciPy's `ValueError:
  indefinite preconditioner` for negative definite matrices like that of a Laplacian; such
  systems are now solved with the opposite signs. For an indefinite matrix, the error says
  what MINRES needs. `"cg"` and `"minres"` with a preconditioner that is not symmetric, such
  as `"ilu"`, name that as the cause when they do not converge, and raise a `RuntimeError`
  where SciPy reports convergence far from the solution: `minres` with `ilu` returned a
  result with a residual 49 times the right-hand side for a Helmholtz equation.
- `EmbeddedDomain.boundary_terms` and `EmbeddedDomain.solve` with an operator of another
  domain used zeros for the boundary terms, without a warning; they raise a `ValueError`.
- The adjoint of an operator and the `rmatvec` of `aslinearoperator` could apply the matrix of
  an earlier grid after `set_grid` had been called twice: the matrices were looked up by the
  id of the grid, which a later grid can get. For derivatives with a velocity array
  (`upwind=`) they did not follow `set_accuracy` and `set_grid` at all. `PDE.solve` kept its
  matrix when a coefficient array of the operator, as in `Coef(a) * d2`, had changed in place.
  All of them follow the operator now.
- Documentation: `PDE.solve(correct=q)` reaches the order `min(q, p + 2)` on grids with
  boundaries, for example 6 from order 4 with `correct=8`, not `min(q, 2p)` as the docstring
  and the guide said; that holds on periodic grids only. The guide also said that `PDE.solve`
  detects missing boundary conditions. It warns where they make the matrix singular; the
  Poisson equation on a square with conditions on two opposite edges or on three edges is
  solved without a warning, which the guide now says.

## Version 0.17.0

The largest release so far. It adds staggered, cell-centered, periodic non-uniform,
curvilinear and polar, cylindrical and spherical grids, upwind, TVD, ENO and WENO schemes for
advection, filters and summation-by-parts operators, systems of equations, nonlinear problems,
multigrid and fast Poisson solvers, many new time integrators, derivatives of functions and of
noisy data, and support for xarray and dask. The documentation is new: a user guide, a theory
section and a gallery of examples. Existing programs keep working; one default changed, that of
`eigs` and `eigsh` with a shift `sigma` (see "Fixes and behavior changes").

### Derivatives and stencils

- Staggered grids: `Diff(..., to="midpoints")` takes values on the grid points and
  returns the derivative at the midpoints between them, `to="nodes"` the other way around, on
  uniform, non-uniform and periodic grids and with any accuracy order. The new `Interpolation`
  moves values between the two sets of points. Operators on staggered grids change the shape of
  arrays; the new method `output_shape` tells the shape of the result, and their matrices are
  rectangular. A new guide, a theory page and two gallery examples (a projection on a MAC grid
  and Maxwell's equations on a Yee grid) explain them.
- Compact schemes on staggered grids: `Diff(..., compact=3, to="midpoints")` (or
  `to="nodes"`) uses the staggered compact schemes of Lele, e.g. alpha = 9/62 for the
  tridiagonal first derivative of order 6, and `**0` the compact interpolation (alpha = 3/10),
  also on non-uniform and periodic axes. `CompactScheme.from_accuracy(..., staggered=True)` and
  `CompactScheme.staggered()` give the schemes. Compact schemes also work on periodic
  non-uniform grids (`period=`). With a gallery example.
- Upwind and WENO schemes for advection: `Diff(..., upwind=velocity)` uses stencils that
  take one point more from upstream, of any (also odd) accuracy order, chosen point by point for a
  velocity array. The velocity is a number, a NumPy scalar or an array; velocities that are not
  finite or not real numbers raise an error, instead of silently taking the downwind stencils
  where the velocity is NaN, and the matrices accept an integer shape for 1D grids (#139). The
  new `WENO` operator is the fifth order WENO scheme of Jiang and Shu, which does not oscillate
  at jumps; with a flux and its derivative it differentiates the flux of a
  conservation law with Lax-Friedrichs splitting. WENO operators are nonlinear and work with the
  explicit methods of `TimeDependentPDE`, which also accept other nonlinear functions now. With a
  guide, a theory page and two gallery examples (advection schemes compared, and a shock wave of
  the Burgers equation).
- TVD and ENO schemes: the new `TVD` operator reconstructs linearly from the upwind side
  with a flux limiter (`"minmod"`, `"van Leer"`, `"MC"`, `"superbee"` or a function `phi(r)`),
  so that the total variation of the solution does not grow; it is of second order where the
  solution is smooth and monotone. The new `ENO` operator chooses the smoothest of the candidate
  stencils point by point and is of order 2 or 3 (with order 3 also at extrema). Both take the
  same arguments as `WENO`, including a flux for conservation laws. The new method `ssprk3` of
  `TimeDependentPDE` is the strong-stability-preserving Runge-Kutta method of third order of
  Shu and Osher, which keeps the total variation bounded wherever forward Euler does. With
  new sections in the guide and the theory page on upwind schemes and a gallery example (flux
  limiters compared on a square wave and a smooth wave).
- `Diff(..., boundary="centered")` works on non-uniform grids, with the widest stencil that has
  as many points on either side next to the boundary. The second derivative then has real,
  negative eigenvalues for any accuracy order (with Dirichlet conditions).
- `coefficients(0, offsets=[...])` gives interpolation weights, e.g. -1/16, 9/16, 9/16, -1/16 for
  the midpoint of four points, with the accuracy order, also with `symbolic=True`. Symbolic
  coefficients of half-integer or other float offsets are now exact fractions, and the offsets
  may be a NumPy array.
- Dispersion-optimized stencils of Tam and Webb: `findiff.coefs.optimized_coefficients(deriv,
  offsets, acc, max_wavenumber=pi/2)` and `Diff(..., optimized=7, acc=4)`, which resolves waves
  down to 4.1 points per wavelength (1 % error) instead of 5.7 with the standard seven-point
  stencil. `findiff.analysis.resolving_efficiency` measures this for any derivative.
- `estimate_error` works for compact schemes, comparing with the compact scheme of the next
  higher order and the same LHS width, and `stencil()` for operators on staggered grids, with
  half-integer offsets from the point of the result. For compact schemes, `stencil()` now raises
  an error that points to `matrix()`, as the guide said; it used to return the dense rows of the
  matrix.
- New module `findiff.analysis` for the analysis of schemes: `symbol` and `modified_wavenumber`
  of any linear operator with constant coefficients (explicit, compact, upwind, staggered;
  the imaginary part gives the dissipation), `stability_function`, `stable_time_step` and
  `courant_number` for the methods of `TimeDependentPDE`, `leading_error_term` (e.g.
  h^2/6 f''' for the centered first derivative) and `modified_equation` (Warming and Hyett),
  with a guide.
- The classical calculus of finite differences, in the new module `findiff.calculus`:
  `operator_series` expresses any of the operators D, E, Delta, Nabla, delta and mu by a power
  series in another one (e.g. hD = ln(1 + Delta)), and `stencil` turns the result into the
  weights of a finite difference formula. `DifferenceInterpolation` interpolates tables with the
  formulas of Newton (forward and backward), Stirling and Bessel, `gregory` integrates them with
  Gregory's formula, and `indefinite_sum`, `euler_maclaurin` and `solve_recurrence` do the
  calculus of sums and linear difference equations with SymPy. With a guide, a theory page and
  a gallery example.
- Fractional derivatives: the new operator `FractionalDiff(axis, alpha, h)` is the
  Grünwald-Letnikov derivative of any real order (negative orders are Riemann-Liouville
  integrals), of accuracy order 1 to 6 with Lubich's formulas and starting weights that keep the
  order up to the terminal, also for powers such as the square root (`exponents`). It is
  left-sided, right-sided or the Riesz derivative (the fractional Laplacian), of
  Riemann-Liouville or Caputo kind, and with `shifted=True` it uses the shifted formulas of
  Meerschaert and Tadjeran and of Tian, Zhou and Deng, which keep space-fractional diffusion
  stable. Like any operator, it has a matrix and works in `PDE` and `TimeDependentPDE`.
  `findiff.fractional.fractional_weights` gives the weights. With a guide, a theory page and a
  gallery example.
- Derivatives of functions: `derivative(f, x, n=1, acc=2)` differentiates a Python function at
  a point or at many points at once, with a step that balances truncation and round-off, and
  returns the value, an error estimate and the step. `method="forward"` and `"backward"` use
  one-sided stencils, `method="complex"` the complex step (exact to round-off), and
  `richardson=True` Ridders' extrapolation to the step zero. `findiff.functions.gradient`,
  `jacobian` and `hessian` do the same for functions of several variables. Gallery example
  "The step size of a finite difference".
- Derivatives of noisy data: `SmoothDiff(axis, grid, window=11, degree=3, deriv=1)` takes the
  derivative of the least squares polynomial over a window of points (Savitzky and Golay), an
  operator with a matrix like `Diff`, also on non-uniform grids and for periodic data; on
  uniform grids it equals `scipy.signal.savgol_filter(..., mode="interp")`, and `noise_gain`
  tells by how much it amplifies noise. `findiff.coefs.least_squares_coefficients(deriv,
  offsets, degree)` gives its weights for any offsets. `tikhonov_derivative(f, h, alpha)` and
  `tv_derivative(f, h, alpha)` find the derivative whose integral fits the data, with a penalty
  on its slope or on its total variation (Chartrand); the latter keeps jumps of the derivative
  sharp. The gallery example "Noisy data" shows all of them.

### Operators

- Operators in conservative form: `DivGrad(a, h=...)` is the diffusion operator
  div(a grad u) with a variable coefficient on a staggered grid, with the coefficient carried
  to the midpoints by an arithmetic or a harmonic mean (`average="harmonic"`, for jumping
  coefficients) or given there. `Convection(v, h=..., form=...)` is the convection by a given
  velocity in advective, conservative or skew-symmetric form; the skew-symmetric form keeps the
  discrete energy on periodic grids. New guide "Conservative Form", gallery example "Heat flow
  through a layered wall".
- More vector calculus: `Hessian`, `Jacobian` (vector fields with any number of components),
  `VectorLaplacian` (with a block diagonal matrix), `DirectionalDerivative(direction, h=...)`
  (constant or field direction) and `Biharmonic(h=...)`, the last two operators with matrices
  that can be used in a `PDE`. `Divergence` also takes tensor fields of shape (M, N, ...) and
  returns sum_j d_j T_ij.
- The new `MehrstellenLaplacian` is the Mehrstellen scheme of Collatz (Numerov's method
  in 1D): a Laplacian of fourth order with the 9-point stencil in 2D (19 points in 3D), for the
  Poisson and Helmholtz equations and eigenvalue problems, with the weighted right-hand side
  `rhs(f)`. Both come with a guide, a section of a new theory page and a gallery example.
- Compact filters: the new `Filter` is the low-pass filter of Lele and of Gaitonde and
  Visbal, of any even order and with the parameter `alpha`, which removes the short waves that
  central and compact schemes do not damp. `TimeDependentPDE.solve(..., filter=...)` applies a
  filter (or any function) after each time step and restores Dirichlet values afterwards.
- Explicit filters: `Filter(axis, acc, kind="shapiro")` (Shapiro, transfer function
  1 - sin^acc(omega/2)) and `Filter(axis, kind="bogey-bailly")` (the optimized 11-point
  selective filter of Bogey and Bailly), both with a `strength`. Explicit filters have banded
  matrices and need no linear system.
- Artificial dissipation `Dissipation(axis, h, order=4, strength=0.1)` of Kreiss and Oliger,
  built as a symmetric negative semidefinite operator also at non-periodic boundaries; its
  symbol is -strength sin^order(theta/2) / h. It is an operator, so it can be added to the
  right-hand side of a `TimeDependentPDE`.
- Summation-by-parts operators: the new `SBP` gives first and second derivatives of
  order 2, 4 and 6 along an axis whose boundary stencils mimic integration by parts, and the
  boundary conditions as penalty terms (SAT): `inflow` for advection, `dirichlet` and `neumann`
  for diffusion and waves. With them, time-dependent problems are stable for any order, also
  where one-sided stencils with boundary values set at the boundary points make the solution
  explode, for example advection with an inflow boundary from order 4 on. `TimeDependentPDE`
  accepts `bcs=None` for problems without boundary conditions of the usual kind. With a guide, a
  theory page and a gallery example (advection with an inflow boundary).
- Matrix-free operators: `L.adjoint()` applies the adjoint (conjugate transpose) of any linear
  operator without its matrix, term by term and with the transposed stencils at the boundary,
  and `L.aslinearoperator(shape)` wraps an operator for SciPy's Krylov, eigenvalue and
  least-squares solvers. `PDE.solve(..., matrix_free=True)` solves with iterative solvers
  without assembling the matrix; `FastPoisson(...).aslinearoperator()` is a preconditioner for
  it. Gallery example "Matrix-free solvers".

### Grids and geometry

- Periodic non-uniform grids: `Diff(0, x, period=L)` differentiates on a periodic axis
  with arbitrary coordinates `x` (increasing, without the end point of the period), with any
  accuracy order; also for upwind stencils, staggered grids, `Interpolation`, the vector
  operators and in `set_grid` (`{0: {"coords": x, "period": L}}`). Before, periodic non-uniform
  axes raised `NotImplementedError`; compact schemes still do not support them.
- Curvilinear grids: the new `CurvilinearGrid` takes the physical coordinates of a grid
  that is the image of a uniform grid (polar grids, grids that fit curved boundaries) and gives
  the derivatives `diff(i)`, the Laplacian `laplacian()` in conservation form, and `gradient`
  and `divergence`. The metric terms are computed from the coordinates with the same accuracy
  order. With a guide, a theory page and two gallery examples (a periodic peak on a clustered
  grid, the flow around a cylinder).
- Cell-centered grids: `Diff(..., location="cells")` and `DivGrad(..., location="cells")` take
  the faces of the cells as coordinates and work on the values in the cells, the finite volume
  method. `CellBoundaryConditions(shape)` imposes values (`dirichlet`) and normal derivatives
  (`neumann`) on the faces of the boundary cells through ghost cells, keeping the accuracy
  order, for `PDE`, `eigs` and `eigsh`; `apply` and `matrix` give the operator with the
  conditions. The heat balance holds to rounding errors. Gallery example "Finite volumes on a
  plate".
- Polar, cylindrical and spherical coordinates: `PolarGrid`, `CylindricalGrid` and
  `SphericalGrid` with `gradient`, `divergence`, `curl`, `laplacian` and `diff`, also on grids
  through the origin and the poles (`PolarGrid.disk`, `CylindricalGrid.cylinder`,
  `SphericalGrid.ball`), whose stencils run through these points to the opposite side; the
  solutions keep the accuracy order there. `CurvilinearGrid.curl`. Grid generation in
  `findiff.grids`: `tanh_stretched`, `geometric`, `chebyshev_nodes` and `transfinite`
  (transfinite interpolation from four boundary curves). Gallery example "Vibrations of a
  ball".
- Embedded boundaries: the new `EmbeddedDomain` cuts a domain with a curved boundary,
  given by a level set function, out of a rectangular grid. Its `laplacian()` and `diff(axis,
  order)` use the points where the grid lines cross the boundary (the method of Shortley and
  Weller) and are of second order up to the boundary; `solve` solves boundary value problems with
  Dirichlet values on the boundary, and `boundary_conditions()` and `boundary_terms()` connect it
  to eigenvalue and time-dependent problems. With a guide, a theory page and a gallery example (a
  curved boundary: steps against Shortley-Weller). The gallery example of the vibrating drum uses
  it now: its lowest frequency is off by 0.007 % instead of 0.6 %.

### Boundary value problems and solvers

- Systems of linear equations for several fields: `BlockOperator([[A, B], [C, D]])` with
  blocks that are operators, numbers or `None`. It applies to a tuple of fields, has the sparse
  matrix of the whole system, and can be added, subtracted and multiplied by numbers.
  `PDE(block_operator, (f, g), (bc_u, bc_v)).solve()` returns one array per field (a field
  without derivatives takes `None` as its boundary conditions), with the direct or the
  iterative solvers; `eigs` and `eigsh` work for block operators. New guide "Systems of PDEs",
  gallery example "A thick beam" (Timoshenko).
- Systems on staggered grids: the blocks of a `BlockOperator` may map between grids of different
  shapes, such as the derivatives with `to="midpoints"` and `to="nodes"`, so that the Stokes
  equations can be solved on the marker-and-cell grid. `PDE.solve(pin=(field, index, value))`
  (or `pin=(index, value)` for a single equation) fixes a field that is only determined up to a
  constant, such as the pressure or the solution of a pure Neumann problem. Gallery example
  "Slow viscous flow" (lid-driven cavity).
- Nonlinear problems: the new `NonlinearPDE(lhs, rhs, bcs)` solves boundary value
  problems with a nonlinear operator, a function of the solution such as
  `lambda u: d2(u) + np.exp(u)`, with Newton's method and the boundary conditions of `PDE`.
  The Jacobian is a findiff operator returned by `jacobian=` (e.g.
  `d2 + np.exp(u) * Identity()`), or it is approximated by finite differences with the columns
  grouped by a sparsity pattern, which is given as an operator (`sparsity=`) or found
  automatically. Steps are damped by a line search. The implicit methods of `TimeDependentPDE`
  (`backward-euler`, `crank-nicolson`) now accept nonlinear operators and solve each step with
  Newton's method; operators may depend on the time, `L(u, t)`, with all methods. `PDE.solve`
  explains that nonlinear operators need `NonlinearPDE`. With a guide, a theory page and two
  gallery examples (the two solutions of the Bratu problem, a travelling front of the
  Fisher-KPP equation).
- Multigrid: `PDE.solve(solver="multigrid")` solves elliptic problems such as the
  Poisson equation with geometric multigrid cycles (Galerkin coarse grid operators, weighted
  Jacobi or Gauss-Seidel smoothing, V- or W-cycles), at a cost that grows linearly with the
  number of grid points. `preconditioner="multigrid"` uses one cycle as a preconditioner of
  GMRES and the other Krylov solvers, which also works for convection and the Helmholtz
  equation. Implicit time steps and Newton's method take both. Boundary conditions are
  eliminated from the system when the other points form a box; the coarsening stops on grids
  that no longer resolve convection or waves. For operators of accuracy order 4, whose
  one-sided boundary stencils cannot be smoothed, the cycles are built from the problem of
  order 2 and precondition GMRES, with a number of iterations that does not depend on the grid
  (also for implicit time steps); operators with `boundary="centered"` work at any order. The
  new class `Multigrid` gives access to the cycles for any matrix of a grid
  (`approximation=` for a matrix of order 2). With guide and theory sections and a gallery
  example.
- Fast solvers with the FFT: `FastPoisson(shape, h, bc=("dirichlet", "periodic"), acc=2)` solves
  the Poisson equation with the discrete Fourier and sine transforms in O(N log N);
  `PDE.solve(solver="fft")` does the same for any operator with constant coefficients on a
  periodic grid or with Dirichlet conditions (also for implicit time steps), and explains with a
  `ValueError` why other operators are not suited. `preconditioner="fft"` preconditions iterative
  solvers with the operator of averaged coefficients, so that the number of iterations does not
  grow with the grid for variable coefficients.
- Richardson extrapolation and defect correction: `richardson(coarse, fine, order, ratio=2)`
  combines results on two grids to one of higher order (order p + 2 for centered differences,
  also for scalars and for solutions of boundary value problems). `PDE.solve(..., correct=q)`
  corrects the solution of the operator of order p once with the residual of order q, which
  raises its order to min(q, 2p); this also lifts the FFT solver to order 4 on Dirichlet
  problems.

### Time-dependent problems

- More time integrators for `TimeDependentPDE`: the integrators of
  `scipy.integrate.solve_ivp` (`RK45`, `RK23`, `DOP853`, `Radau`, `BDF`, `LSODA`) with adaptive
  time steps, for which the boundary conditions of all kinds are eliminated and the implicit
  ones get the sparse Jacobian; the implicit-explicit Runge-Kutta methods `imex-euler`,
  `imex-rk2` and `imex-rk3` (Ascher, Ruuth and Spiteri) for a stiff linear operator and a
  nonstiff term given as `explicit=`; and the ADI method of Douglas (`adi`) for diffusion in
  two and three dimensions, whose cost grows linearly with the number of grid points. With
  guide and theory sections and three gallery examples (phase separation, slow fronts, ADI).
  The page "When to Use findiff" no longer lists nonlinear problems, shocks of single
  conservation laws and adaptive time steps as limitations.
- Multistep methods for `TimeDependentPDE.solve`: Adams-Bashforth `"ab2"`, `"ab3"`, `"ab4"`,
  the backward differentiation formulas `"bdf2"` to `"bdf6"` for stiff problems (also with
  algebraic equations and nonlinear operators) and `"leapfrog"` with the Robert-Asselin filter
  (`asselin=`). They start with RK4 or extrapolated backward Euler and keep their order; the
  check of the time step and `findiff.analysis` know their stability regions (root condition).
- More explicit Runge-Kutta methods for `TimeDependentPDE.solve`: the strong stability
  preserving methods `"ssprk2"`, `"ssprk43"` (order 3, SSP coefficient 2) and `"ssprk104"`
  (order 4, SSP coefficient 6, low storage), the low-storage method `"lsrk45"` of Carpenter and
  Kennedy, and any explicit method given by a `ButcherTableau(A, b, c)`, which checks its order
  conditions. The check of the time step and `findiff.analysis` (stability function, stable time
  step, modified equation) take tableaux as well.
- Time-dependent systems: `TimeDependentPDE(block_operator, (u0, v0), (bc_u, bc_v), t)`, or
  with a function `L(fields)` / `L(fields, t)` that returns one array per equation, works with
  all methods but ADI, returns one array per field (or a `MOLSolution` whose `u` is a tuple), and
  takes sources, initial velocities and damping per field. `mass=(1, 0)` marks algebraic
  equations, which `backward-euler` solves. A `BlockOperator` now also applies to fields of
  different shapes. Gallery example "Patterns from chemistry" (Gray-Scott, animated).
- Absorbing boundaries for waves: the new `PML(coords, width, reflection=1e-6)` gives
  perfectly matched layers by complex coordinate stretching. `pml.laplacian(k)` is the stretched
  Laplacian for the Helmholtz equation (with a compact stencil and the exact derivative of the
  stretching), `pml.diff(axis, k)` a stretched first derivative, and `pml.damping(speed)` the
  damping of an absorbing layer for the wave equation in time. `TimeDependentPDE` takes
  `damping=` for problems of second order in time, `u_tt = L(u) - damping * u_t + s(t)`, with
  all methods (`verlet` integrates it exactly). With guide and theory sections and a gallery
  example.
- The check of explicit time steps also looks at the eigenvalue with the largest
  imaginary part, and at all eigenvalues on small grids. Before, it missed that forward Euler is
  unstable for upwind stencils of third order. On large grids the eigenvalue estimate gives up
  sooner if it does not converge, instead of taking up to half a minute.

### Working with other packages

- xarray and dask: operators accept `xarray.DataArray`s and return DataArrays with the same
  dimensions and coordinates. `Diff("x")` refers to the dimension `"x"` by name and takes its
  grid from the coordinate (the spacing if it is uniform, else the coordinates), unless a grid
  is given. Dask arrays, also inside DataArrays, are differentiated chunk by chunk with
  `dask.array.map_overlap`: each chunk is extended by the reach of the stencils, so the result
  equals the one for the whole array, also at the borders between chunks, and nothing is
  computed before `.compute()`. Neither package is a dependency; `pip install
  findiff[xarray,dask]` installs both. Gallery example "Fronts in the ocean".
- `PDE`, `TimeDependentPDE` and `MOLSolution` are generic in their results for type checkers:
  `np.ndarray` for an operator, a tuple of arrays for a block operator. A wrong call is now reported as `call-overload`.

### Fixes and behavior changes

- **Behavior change:** `eigs` and `eigsh` with a shift `sigma` (shift-invert mode) find the
  eigenvalues closest to `sigma` by default. Before, the default `which` ("SR" or "SM") referred
  to the transformed problem: `eigs` returned the eigenvalues below `sigma` instead of the
  closest ones, and `eigsh` did not converge. Without `sigma`, nothing changes.
- `coefficients(..., symbolic=True)` reports the correct accuracy order for
  one-sided and irregular stencils again. Since version 0.13 it was too low, for example 1 instead
  of 4 for the forward scheme of `coefficients(deriv=2, acc=4, symbolic=True)`. The
  coefficients themselves were correct.
- `PDE.solve` accepts an initial guess `x0` with the shape of the grid, e.g. an earlier
  result of `solve`. Before, only a flattened array worked, and an array of the grid's shape
  raised an obscure error of the solver. An `x0` of the wrong shape raises a clear `ValueError`.
- Iterative solvers: the tolerance keyword `tol` no longer causes a
  `DeprecationWarning` with SciPy 1.12 and 1.13, which accept it next to `rtol`.
- Corrected the docstring examples of `DivGrad`, `Filter`, `richardson` and `CurvilinearGrid`,
  which claimed wrong results; all docstring examples are tested now.

### Documentation

- Documentation: a new theory section with nine pages, from the derivation and the error
  of finite difference formulas over boundaries, non-uniform grids, Fourier analysis and compact
  schemes to boundary value, eigenvalue and time-dependent problems, error estimation and
  references. It also corrects two statements of the old page: Lele's tridiagonal scheme has a
  five-point right-hand side, and the error estimate compares two orders on the same grid, unlike
  Richardson extrapolation.
- Documentation: a gallery of 56 examples with pictures and complete programs, from
  accuracy orders, non-uniform grids and compact schemes over gradient, curl and curvature of
  fields to boundary value, eigenvalue and time-dependent problems compared with their exact
  solutions, and a page "When to Use findiff" that compares *findiff* with `numpy.gradient`,
  automatic differentiation and other PDE packages. The site has a new home page, a Getting
  Started page that is read in ten minutes and a user guide in three parts: derivatives,
  building blocks and differential equations. Uniform, non-uniform and periodic grids are
  explained on one page, and so are boundary value problems with all kinds of boundary
  conditions. New guides on coefficients and stencils and on symbolic schemes replace the
  Jupyter notebooks, and the recipes of the cookbook are gallery examples now; the old
  addresses redirect to the new pages. The README is shorter, and its
  examples are complete programs.

### Packaging

- The minimum versions of the dependencies are declared and tested: NumPy 1.19.3,
  SciPy 1.5.4 and SymPy 1.6, the oldest releases for Python 3.9.
- New file `CITATION.cff`, so that GitHub offers "Cite this repository".

## Version 0.16.x

- `TimeDependentPDE`: problems of second order in time such as the wave equation,
  `u_tt = L(u) + s(t)`, by passing the initial velocity `v0`. New explicit method `verlet`
  (Stoermer-Verlet); `rk4`, `crank-nicolson` and `backward-euler` work via the equivalent
  first-order system. `MOLSolution.v` holds the velocities.
- New option `Diff(..., boundary="centered")` for equidistant non-periodic grids: points near the
  boundary use the widest centered stencil that fits instead of one-sided stencils. This keeps
  time-dependent problems stable for any `acc` (the default one-sided stencils make the wave
  equation unstable from `acc=4` and diffusion problems from `acc=6` on).
- `TimeDependentPDE` checks the spectrum of each second derivative and warns
  (`RuntimeWarning`) if the problem would be unstable.
- Fix instability of time-dependent problems on non-uniform grids: since 0.14, points next to
  the boundary used one-sided stencils starting at the point itself, which gave the second
  derivative eigenvalues with positive real part (e.g. on Chebyshev grids even with `acc=2`).
  These points now use the stencil points closest to the boundary, including the boundary point.
  Second derivatives with `acc=2` and `acc=4` are now stable for diffusion and waves on
  non-uniform grids. **Note:** results at these points change (they become more accurate).
- `TimeDependentPDE`: time-dependent boundary values (`bc[0] = lambda t: np.sin(t)`, also for
  Neumann and Robin conditions) and a source term (`source=` array or callable `s(t)`), i.e.
  `u_t = L(u) + s(t)`. Values are evaluated at the times each method requires (including RK4
  stages), so all methods keep their order of accuracy. `PDE.solve()` rejects time-dependent
  boundary conditions with a clear error.
- `TimeDependentPDE`: implicit methods (`backward-euler`, `crank-nicolson`) are much faster
  (~70-180x per step on 50x50 to 100x100 grids). Boundary conditions are injected once with
  sparse masks instead of converting the system matrix to LIL format in every step, the LU
  factorization is reused, and time steps differing only by round-off (e.g. from
  `np.linspace`) no longer trigger a rebuild of the system.
- Documentation: all parameters of `Diff` are now documented in the API reference; guides
  updated for the new features.
- 0.16.1: Fix `Diff.set_accuracy` having no effect on an operator that had already been
  applied (also affected expressions, `matrix()` and operators after `estimate_error`) (#119).
- 0.16.1: Fix wrong sign of `scalar - operator` expressions, e.g. `3 - Diff(0)` (#120).
- 0.16.1: Faster application of derivatives to small NumPy arrays (#117, #118).
- 0.16.2: Fix wrong derivative order of chained products such as `d_dx * d_dx * d_dx` or
  `d_dx**2 * d_dx**2`, and `d_dx * d_dx` keeping the compact scheme of the first derivative
  (#122).
- 0.16.2: Fix `Diff * Diff` along the same axis silently using the settings of the left
  operator for both. Operators that differ in `acc`, `boundary`, grid or compact scheme are
  no longer merged into one higher derivative, but applied one after the other.
- 0.16.2: Products and powers of compact operators no longer depend on the grouping, e.g.
  `d_dx**3 * d_dx` uses the same scheme as `d_dx**4`.
- 0.16.2: Fix inaccurate finite difference coefficients of wide one-sided stencils. The
  equation system for the coefficients is extremely ill-conditioned for such stencils and was
  solved in floating point arithmetic; it is now solved exactly in rational arithmetic. This
  affected the points near non-periodic boundaries of equidistant grids for high accuracy
  orders and higher derivatives, for explicit as well as compact finite differences: e.g. the
  error of `Diff(0, dx, acc=10)**4` applied to `sin(x)` on 41 points drops from 1e-2 to 6e-7,
  that of `Diff(0, dx, compact=5, acc=8)**4` from 3e-2 to 3e-7. **Note:** results near the
  boundary change (they become more accurate).
- 0.16.2: Fix compact schemes for derivatives of order three and higher with a singular or
  indefinite left-hand side, e.g. `Diff(0, dx, compact=3, acc=4, periodic=True)**3` returned
  wrong values on periodic grids with an even number of points. `CompactScheme.from_accuracy`
  (and thus `**` and `*` of compact operators) now skips such schemes and returns the next
  wider one. **Note:** results of the affected derivatives change. A user-defined scheme whose
  left-hand side is singular on a periodic grid now raises a `ValueError`.
- 0.16.2: Fix `Stencil.__call__` with a boolean mask (`on=mask`): the mask was shifted into
  the wrong direction, so every non-symmetric stencil gave wrong results, e.g. a first
  derivative with the opposite sign. Evaluations reaching outside of the grid raise an
  `IndexError`. `Stencil` and `StencilSet` can be imported from `findiff`.
- 0.16.2: Fix `StencilSet.apply` and `apply_all` (returned by `operator.stencil(shape)`), which
  gave wrong values or an `IndexError` at points next to the boundary for `acc >= 4` or
  derivatives of order three and higher.
- 0.16.2: `BoundaryConditions` accepts arrays with the shape of the selected boundary points
  (as used throughout the documentation) in addition to arrays on the whole grid, for
  Dirichlet, Neumann and Robin conditions; previously this failed with an `IndexError`, in 1D
  with a `TypeError`. Assigning to a face of a 3D grid (`bc[0, :, :] = 0`) no longer fails.
  Complex boundary values are supported.
- 0.16.2: `PDE.solve` raises a `ValueError` if the shape of the right hand side differs from
  the grid instead of silently reshaping it, and accepts a scalar right hand side.
- 0.16.2: Coefficients that are NumPy scalars (`np.float64`, `x[1] - x[0]`, 0-d arrays) or
  arrays that broadcast to the grid now work in `matrix()` and therefore in `PDE.solve`,
  implicit time stepping and `eigs`. They failed with "dimension mismatch" before.
- 0.16.2: `eigsh` raises a `ValueError` if the matrix of the operator is not symmetric instead
  of silently returning wrong eigenvalues. This is the case for one-sided boundary stencils
  (`acc > 2`), without boundary conditions on non-periodic grids and on non-uniform grids;
  use `eigs` there.
- 0.16.2: Fix `estimate_error` on sums and products of derivatives: it used accuracy order 2
  regardless of the operator and left all derivatives at order 2 afterwards.
- 0.16.2: Operators support negation (`-d_dx`), division by numbers and arrays (`d_dx / 2`)
  and non-negative integer powers of arbitrary expressions (`(d_dx + d_dy)**2`). Power 0
  gives the identity.
- 0.16.2: `TimeDependentPDE` keeps complex initial conditions, boundary values and source
  terms (e.g. for the Schroedinger equation); the imaginary part was dropped before.
- 0.16.2: `preconditioner='ilu'` no longer fails with "Factor is exactly singular" on grids
  finer than about 60 x 60 points, nor silently yields a useless preconditioner on
  medium-sized grids: the rows of the system are scaled before the incomplete factorization,
  and the solver starts from the preconditioned right hand side. In `TimeDependentPDE` the
  preconditioner is built once per time step size instead of in every step.
- 0.16.2: The tolerance of iterative solvers can be passed as `rtol` or `tol` with any SciPy
  version (SciPy removed `tol`). `cg` and `minres` warn (`RuntimeWarning`) if the system
  matrix is not symmetric, which is usually the case because of the boundary condition rows.
- 0.16.2: Fix derivatives on non-uniform grids silently accepting arrays longer than the
  coordinates (the excess points came out as zeros) and non-monotonic coordinates.
- 0.16.2: Fix the matrix of periodic derivatives on grids smaller than the stencil, where it
  differed from the result of applying the operator.
- 0.16.2: Clear error messages instead of cryptic ones or wrong results for: grids too small
  for the stencils (`GridSizeError`, a `ValueError` and `IndexError`), an axis beyond the
  dimensions of the array, operators without a grid, boolean arrays (now differentiated like
  numbers), invalid accuracy and derivative orders, invalid grid spacings, `store_every=0`,
  and invalid arguments of the legacy `FinDiff`, which also rejected more than three tuples.
- 0.16.2: Fix compact operators staying unusable after a failed call (e.g. with an array
  whose length does not match the coordinates): later calls failed with an `AttributeError`.
- 0.16.2: Vector operators: `Laplacian(h=np.array([...]))` no longer fails; `Divergence`
  rejects fields of the wrong shape (the check was ineffective) and, like `Curl`, accepts a
  list of arrays; keyword arguments such as `periodic=True` are no longer ignored for uniform
  grids; creating an operator without `h` or `coords` raises a `ValueError`.
- 0.16.2: Python 3.9 is the oldest supported version. Installing from source on Python 3.8
  was already impossible, because the build requires `setuptools>=77`.
- 0.16.2: Documentation: fixed examples that did not run (removed `tol` keyword, `cg` on a
  non-symmetric system, an iterative solver example that did not converge). The code examples
  of the documentation are now executed by the test suite.
- 0.16.3: `GridSizeError` can be imported from `findiff`.
- 0.16.3: The images of the README use absolute URLs, so that they are shown on PyPI.
- 0.16.3: Documentation: `Stencil` (docstrings, API reference, applying it with `at` and `on`),
  `ErrorEstimate`, `GridSizeError` and the legacy names in the API reference, operator algebra,
  options of the vector operators (`Curl` also works in 2D), complex-valued problems, values
  accepted by `BoundaryConditions`, release process.
- 0.16.3: `PDE.solve` warns (`RuntimeWarning`) if the linear system is singular or nearly
  singular, i.e. if the problem has no unique solution, and names the probable cause: boundary
  points without a boundary condition, or an equation and boundary conditions that only
  contain derivatives (pure Neumann or periodic problems), which determine the solution only up
  to a constant. Such problems used to return meaningless numbers without notice.
- 0.16.3: `TimeDependentPDE.solve` warns (`RuntimeWarning`) if the time step is too large for
  an explicit method (`forward-euler`, `rk4`, `verlet`) and states the largest stable time
  step, or that no time step is stable (e.g. forward Euler for advection with central
  differences). It also warns if the solution is not finite.
- 0.16.3: `Laplacian` is an operator expression like `Diff`: it can be added to and multiplied
  with other operators and numbers, has `matrix()`, `stencil()`, `eigs()` and `estimate_error()`
  and can be used in `PDE` and `TimeDependentPDE`. It passes further keyword arguments such as
  `periodic=True` on to `Diff`.
- 0.16.3: New `BoundaryConditions.set_boundary(value)` sets Dirichlet conditions on the whole
  boundary of the grid in one step.
- 0.16.3: `PDE.solve` is faster for problems with many boundary points: setting the boundary
  conditions of a 31x31x31 grid takes 0.06 s instead of 2.2 s, the whole solve about half the
  time.
- 0.16.3: **Behavior change:** an accuracy order passed with a call, `d_dx(f, acc=6)`, applies
  to that call only. It used to change the operator permanently, including every expression
  that contained it. Use `set_accuracy` to change an operator.
- 0.16.3: Negative axes count from the last axis like in NumPy, e.g. `Diff(-1, dx)`; they
  raised a `ValueError` before.
- 0.16.3: Operators accept lists and tuples of numbers, as do the coordinates of a non-uniform
  grid. Single precision input (`float32`, `complex64`) gives a single precision result
  instead of double precision.
- 0.16.3: Clear errors for invalid arguments of `Diff`: `scheme` that is not a `CompactScheme`
  (e.g. `scheme="forward"`), an unknown `boundary` (now reported when the operator is created),
  `periodic` that is not a boolean, an invalid `compact` (also `compact=0`) and a grid that is
  neither a number nor an array.
- 0.16.3: Stencils hold plain Python numbers, so they print as `{(-1,): 1.0, (0,): -2.0, ...}`
  instead of `{(np.int64(-1),): np.float64(1.0), ...}`. Readable `repr` for `Gradient`,
  `Divergence`, `Curl`, `Laplacian`, `PDE` and `BoundaryConditions`.
- 0.16.3: Type hints for the public interface; the package is marked as typed (`py.typed`).
- 0.16.3: `import findiff` is about 40 % faster: SymPy is only imported when symbolic features
  are used.
- 0.16.3: Tested on Python 3.9 to 3.15. The deprecation warning of `FinDiff` links to the
  current documentation.

## Version 0.15.x

- Compact schemes with spectral-like resolution (Lele, 1992): `Diff(..., compact=5, acc=4,
  spectral=True)` or `CompactScheme.spectral(deriv, num_left, num_right, acc)`. Only order `acc`
  is imposed; the remaining coefficients minimize the modified wavenumber error. New helpers
  `CompactScheme.modified_wavenumber()` and `resolving_efficiency()`; `CompactScheme` accepts
  explicit RHS `coefficients`.
- Compact schemes on non-uniform grids: `Diff(0, coords, compact=3, acc=6)` (previously
  `NotImplementedError`). LHS alphas of the uniform scheme are kept, RHS coefficients are solved
  per row from the actual spacings; works on arbitrary (also strongly clustered) grids.
- Compact schemes: much faster application (LU factorization is computed once and
  reused) and `matrix()` no longer builds a dense intermediate matrix, which made
  compact schemes unusable in `PDE` / `TimeDependentPDE` on medium-sized 2D grids
- Compact schemes: one-sided boundary stencils on non-periodic grids now reach the
  interior accuracy order (previously one to two orders lower).
  **Note:** results at the boundary points of non-periodic compact schemes change
  (they become more accurate).
- Compact schemes: boundary fallback to explicit differences now only catches
  `LinAlgError` and emits a `RuntimeWarning` instead of silently swallowing all errors
- Compact schemes: clear error message if the grid is too small for the stencil
- Compact schemes: `compact=..., acc=...` now determines the LHS alphas and RHS coefficients
  jointly (as in Lele, 1992) instead of using fixed heuristic alphas, and picks the narrowest
  RHS stencil reaching `acc`. This yields the classical schemes (Padé, Lele's tridiagonal and
  pentadiagonal schemes); `compact=5` and `compact=7` now actually pay off (e.g. `compact=5,
  acc=10` needs 7 instead of 11 RHS points and is ~85x more accurate).
  **Note:** results change for all `compact=` settings except `compact=3, acc=6`.
  `acc` is now the minimum order, as for explicit differences: `compact=3, acc=4` gives the
  4th-order Padé scheme (previously 6th order by accident), while the default `acc=2` now
  gives 4th instead of 2nd order.
- Fix accuracy order detection for high-order schemes (truncation error was compared with an
  absolute tolerance, causing an `OverflowError` from about order 12 on)

## Version 0.14.x

- Time-dependent PDEs via Method of Lines (Forward Euler, RK4, Backward Euler, Crank-Nicolson)
- GPU / JAX / CuPy backend support for operator application
- Truncation error estimation via accuracy order comparison
- Support for non-uniform grids in Laplacian
- Iterative solvers for PDEs (CG, GMRES, BiCGSTAB, LGMRES, MINRES) with preconditioner support
- Eigenvalue problem support (eigs and eigsh methods)
- Robin (mixed) boundary conditions for PDEs
- Fix order-of-accuracy loss for even-order derivatives on non-uniform grids (central stencil was undersized).
  **Note:** results for even-order derivatives on non-uniform grids (`coords=`) change (they become more
  accurate), stencils are one point wider, and the minimum grid size for these derivatives grows by one.
- Fix `PDE.solve()` overwriting the caller's `rhs` and truncating boundary values for integer arrays
- Fix `TimeDependentPDE` not applying Dirichlet values to the initial state
- Fix crash when passing a 0-d array (e.g. JAX/NumPy scalar) as grid spacing

## Version 0.13.x

- Implements compact difference schemes

## Version 0.12.x

- Implements periodic boundary conditions

## Version 0.11.x

- More comfortable API. (Old API still available)

## Version 0.10.x

- Create symbolic representations of finite difference schemes

## Version 0.9.x

- Generate differential operators for generic stencils

## Version 0.8.x

- Formulate and solve partial differential equations

## Version 0.7.*

- Generation of stencils for given FinDiff object
- Generation of matrix representation for arbitrary linear differential operator
