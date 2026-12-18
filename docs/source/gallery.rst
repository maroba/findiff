=======
Gallery
=======

Complete programs that show what a few lines of *findiff* can do. Each
example has a page with the picture, an explanation and the code.


Derivatives of Data
===================

.. toctree::
    :hidden:

    gallery/convergence
    gallery/error_estimate
    gallery/boundary_layer
    gallery/periodic_peak
    gallery/short_waves
    gallery/kepler
    gallery/noisy_data
    gallery/step_size

.. container:: gallery-grid

    .. figure:: images/gallery/convergence_preview.png
        :target: gallery/convergence.html
        :alt: Error against grid spacing for four accuracy orders and numpy.gradient

        :doc:`Accuracy orders <gallery/convergence>`:
        how fast the error falls, compared with ``numpy.gradient``.

    .. figure:: images/gallery/error_estimate_preview.png
        :target: gallery/error_estimate.html
        :alt: True and estimated error of a derivative

        :doc:`Estimating the error <gallery/error_estimate>`
        without knowing the exact result.

    .. figure:: images/gallery/boundary_layer_preview.png
        :target: gallery/boundary_layer.html
        :alt: Derivative of a boundary layer on two grids

        :doc:`A boundary layer <gallery/boundary_layer>`
        on a non-uniform grid.

    .. figure:: images/gallery/periodic_peak_preview.png
        :target: gallery/periodic_peak.html
        :alt: A periodic peak and the errors on a uniform and a clustered grid

        :doc:`A periodic peak <gallery/periodic_peak>`
        on a periodic non-uniform grid.

    .. figure:: images/gallery/short_waves_preview.png
        :target: gallery/short_waves.html
        :alt: Error of four schemes against the points per wavelength

        :doc:`Short waves <gallery/short_waves>`:
        compact schemes against explicit ones.

    .. figure:: images/gallery/kepler_preview.png
        :target: gallery/kepler.html
        :alt: An orbit with acceleration arrows

        :doc:`Newton's law from an orbit <gallery/kepler>`:
        second derivatives in time.

    .. figure:: images/gallery/noisy_data_preview.png
        :target: gallery/noisy_data.html
        :alt: Error of the derivative of noisy data against the grid spacing

        :doc:`Noisy data <gallery/noisy_data>`:
        where noise beats accuracy, and how smoothing helps.

    .. figure:: images/gallery/step_size_preview.png
        :target: gallery/step_size.html
        :alt: The error of a finite difference against its step

        :doc:`The step size <gallery/step_size>`:
        derivatives of Python functions, truncation against round-off.


Fields in Two Dimensions
========================

.. toctree::
    :hidden:

    gallery/critical_points
    gallery/curvature
    gallery/edges
    gallery/field_lines
    gallery/vortices
    gallery/polar
    gallery/ocean_fronts
    gallery/helmholtz
    gallery/strain
    gallery/projection

.. container:: gallery-grid

    .. figure:: images/gallery/critical_points_preview.png
        :target: gallery/critical_points.html
        :alt: A contour map with marked critical points

        :doc:`Peaks, pits and passes <gallery/critical_points>`:
        the critical points of a landscape.

    .. figure:: images/gallery/curvature_preview.png
        :target: gallery/curvature.html
        :alt: A surface coloured by its curvature

        :doc:`The curvature of a surface <gallery/curvature>`
        from first and second derivatives.

    .. figure:: images/gallery/edges_preview.png
        :target: gallery/edges.html
        :alt: An image, its gradient and its Laplacian

        :doc:`Edges in an image <gallery/edges>`
        with gradient and Laplacian.

    .. figure:: images/gallery/field_lines_preview.png
        :target: gallery/field_lines.html
        :alt: Field lines of three charges

        :doc:`The electric field of three charges <gallery/field_lines>`:
        the gradient of a potential.

    .. figure:: images/gallery/vortices_preview.png
        :target: gallery/vortices.html
        :alt: Streamlines and vorticity of a flow

        :doc:`Vortices in a flow <gallery/vortices>`:
        curl and divergence.

    .. figure:: images/gallery/polar_preview.png
        :target: gallery/polar.html
        :alt: A mode of a circular membrane and its Laplacian

        :doc:`The Laplacian in polar coordinates <gallery/polar>`:
        variable coefficients.

    .. figure:: images/gallery/ocean_fronts_preview.png
        :target: gallery/ocean_fronts.html
        :alt: Sea surface temperature and the magnitude of its gradient from dask chunks

        :doc:`Fronts in the ocean <gallery/ocean_fronts>`:
        xarray dimensions by name, dask chunks.

    .. figure:: images/gallery/helmholtz_preview.png
        :target: gallery/helmholtz.html
        :alt: A flow and its curl-free and divergence-free parts

        :doc:`Helmholtz decomposition <gallery/helmholtz>`:
        a flow split into its curl-free and divergence-free parts.

    .. figure:: images/gallery/strain_preview.png
        :target: gallery/strain.html
        :alt: Strain around a hole in a plate under tension

        :doc:`Strain around a hole <gallery/strain>`:
        principal strains from displacements on a polar grid.

    .. figure:: images/gallery/projection_preview.png
        :target: gallery/projection.html
        :alt: A flow and its divergence-free part on a staggered grid

        :doc:`Projection on a staggered grid <gallery/projection>`:
        divergence-free to rounding errors.


Under the Hood
==============

.. toctree::
    :hidden:

    gallery/stencils
    gallery/matrices
    gallery/coefficients
    gallery/error_along_grid
    gallery/modified_wavenumber
    gallery/staggered_compact
    gallery/dispersion
    gallery/boundary_stability
    gallery/stability_regions
    gallery/fill_in
    gallery/multigrid
    gallery/matrix_free
    gallery/difference_calculus

.. container:: gallery-grid

    .. figure:: images/gallery/stencils_preview.png
        :target: gallery/stencils.html
        :alt: Three stencils of the Laplacian

        :doc:`Stencils at the boundary <gallery/stencils>`:
        interior, edge and corner.

    .. figure:: images/gallery/matrices_preview.png
        :target: gallery/matrices.html
        :alt: Patterns of sparse matrices

        :doc:`Operators as matrices <gallery/matrices>`:
        the sparse matrices behind the operators.

    .. figure:: images/gallery/coefficients_preview.png
        :target: gallery/coefficients.html
        :alt: Finite difference coefficients of the first four derivatives

        :doc:`The numbers behind the stencils <gallery/coefficients>`:
        coefficients of all orders and their limit.

    .. figure:: images/gallery/error_along_grid_preview.png
        :target: gallery/error_along_grid.html
        :alt: The relative error of a derivative at every grid point

        :doc:`Where the error sits <gallery/error_along_grid>`:
        one-sided and centered stencils at the boundary.

    .. figure:: images/gallery/modified_wavenumber_preview.png
        :target: gallery/modified_wavenumber.html
        :alt: Modified wavenumber of explicit and compact schemes

        :doc:`The modified wavenumber <gallery/modified_wavenumber>`:
        how many points per wavelength a scheme needs.

    .. figure:: images/gallery/staggered_compact_preview.png
        :target: gallery/staggered_compact.html
        :alt: Modified wavenumbers on a staggered grid

        :doc:`Compact schemes on staggered grids <gallery/staggered_compact>`:
        derivatives between the points.

    .. figure:: images/gallery/dispersion_preview.png
        :target: gallery/dispersion.html
        :alt: A wave packet advected by three schemes

        :doc:`Numerical dispersion <gallery/dispersion>`:
        a wave packet falls behind, animated.

    .. figure:: images/gallery/boundary_stability_preview.png
        :target: gallery/boundary_stability.html
        :alt: Eigenvalues of the second derivative in the complex plane

        :doc:`Stability at the boundary <gallery/boundary_stability>`:
        why high orders can make a problem explode.

    .. figure:: images/gallery/stability_regions_preview.png
        :target: gallery/stability_regions.html
        :alt: Stability regions of forward Euler and RK4

        :doc:`Stability regions <gallery/stability_regions>`:
        time steps for diffusion and advection.

    .. figure:: images/gallery/fill_in_preview.png
        :target: gallery/fill_in.html
        :alt: Sparsity patterns of a matrix and its LU factors

        :doc:`Fill-in <gallery/fill_in>`:
        why direct solvers get expensive in 3D.

    .. figure:: images/gallery/multigrid_preview.png
        :target: gallery/multigrid.html
        :alt: Smoothing by Jacobi, residuals per multigrid cycle and solver times

        :doc:`Multigrid <gallery/multigrid>`:
        a solver whose cost grows like the grid.

    .. figure:: images/gallery/matrix_free_preview.png
        :target: gallery/matrix_free.html
        :alt: Residuals of GMRES with and without preconditioner, time and memory without the matrix

        :doc:`Matrix-free solves <gallery/matrix_free>`:
        Krylov solvers without the matrix.

    .. figure:: images/gallery/difference_calculus_preview.png
        :target: gallery/difference_calculus.html
        :alt: Errors of interpolation, quadrature and summation formulas

        :doc:`Calculus of finite differences <gallery/difference_calculus>`:
        interpolation, Gregory's formula and Euler-Maclaurin.


Differential Equations
======================

.. toctree::
    :hidden:

    gallery/oscillator
    gallery/laplace_poisson
    gallery/heat_plate
    gallery/advection_diffusion
    gallery/heat_equation
    gallery/bratu
    gallery/fisher_kpp
    gallery/allen_cahn
    gallery/stiff_integrators
    gallery/adi
    gallery/absorbing_layers
    gallery/drum
    gallery/double_well
    gallery/double_slit
    gallery/tunneling
    gallery/ground_temperature
    gallery/layered_wall
    gallery/finite_volume
    gallery/ball_modes
    gallery/timoshenko_beam
    gallery/stokes
    gallery/hydrogen
    gallery/capacitor
    gallery/plucked_string
    gallery/yee_cavity
    gallery/gray_scott
    gallery/advection_schemes
    gallery/flux_limiters
    gallery/burgers
    gallery/filtering
    gallery/mehrstellen
    gallery/cylinder_flow
    gallery/embedded_boundary
    gallery/sbp_advection
    gallery/fractional

.. container:: gallery-grid

    .. figure:: images/gallery/oscillator_preview.png
        :target: gallery/oscillator.html
        :alt: The solution of a driven oscillator and its error

        :doc:`A driven oscillator <gallery/oscillator>`:
        a boundary value problem, second against fourth order.

    .. figure:: images/gallery/laplace_poisson_preview.png
        :target: gallery/laplace_poisson.html
        :alt: Solutions of the Laplace and the Poisson equation

        :doc:`Laplace and Poisson equations <gallery/laplace_poisson>`:
        on a square, compared with the exact solutions.

    .. figure:: images/gallery/heat_plate_preview.png
        :target: gallery/heat_plate.html
        :alt: Temperature and heat flow in a plate

        :doc:`Heat flow in a plate <gallery/heat_plate>`:
        Dirichlet and Neumann conditions on different edges.

    .. figure:: images/gallery/advection_diffusion_preview.png
        :target: gallery/advection_diffusion.html
        :alt: Concentration profiles for three Peclet numbers

        :doc:`Advection and diffusion <gallery/advection_diffusion>`:
        with a Robin condition at the outlet.

    .. figure:: images/gallery/heat_equation_preview.png
        :target: gallery/heat_equation.html
        :alt: Temperature profiles of a cooling rod

        :doc:`A rod cools down <gallery/heat_equation>`:
        the heat equation, solved in time.

    .. figure:: images/gallery/bratu_preview.png
        :target: gallery/bratu.html
        :alt: The two solution branches of the Bratu problem

        :doc:`Bratu's equation <gallery/bratu>`:
        a nonlinear problem with two solutions, and Newton's method.

    .. figure:: images/gallery/fisher_kpp_preview.png
        :target: gallery/fisher_kpp.html
        :alt: A travelling front of the Fisher-KPP equation

        :doc:`A travelling front <gallery/fisher_kpp>`:
        the Fisher-KPP equation with nonlinear implicit time steps.

    .. figure:: images/gallery/allen_cahn_preview.png
        :target: gallery/allen_cahn.html
        :alt: Phase separation by the Allen-Cahn equation

        :doc:`Phase separation <gallery/allen_cahn>`:
        the Allen-Cahn equation with IMEX time steps.

    .. figure:: images/gallery/stiff_integrators_preview.png
        :target: gallery/stiff_integrators.html
        :alt: Fronts that meet and vanish, and the work of six integrators

        :doc:`Slow fronts <gallery/stiff_integrators>`:
        adaptive time steps with the stiff integrators of SciPy.

    .. figure:: images/gallery/adi_preview.png
        :target: gallery/adi.html
        :alt: Error and run time of ADI and Crank-Nicolson

        :doc:`ADI <gallery/adi>`:
        diffusion in 2D and 3D with one-dimensional solves.

    .. figure:: images/gallery/absorbing_layers_preview.png
        :target: gallery/absorbing_layers.html
        :alt: Circular waves leaving the grid through a perfectly matched layer

        :doc:`Waves that leave <gallery/absorbing_layers>`:
        perfectly matched and absorbing layers.

    .. figure:: images/gallery/drum_preview.png
        :target: gallery/drum.html
        :alt: Vibration modes of a circular membrane

        :doc:`The modes of a drum <gallery/drum>`:
        an eigenvalue problem on a circle.

    .. figure:: images/gallery/double_well_preview.png
        :target: gallery/double_well.html
        :alt: Energy levels in a double well

        :doc:`Energy levels in a double well <gallery/double_well>`:
        the stationary Schrödinger equation.

    .. figure:: images/gallery/double_slit_preview.png
        :target: gallery/double_slit.html
        :alt: Waves behind a double slit

        :doc:`Double slit <gallery/double_slit>`:
        the wave equation, animated.

    .. figure:: images/gallery/tunneling_preview.png
        :target: gallery/tunneling.html
        :alt: A wave packet at a barrier

        :doc:`Quantum tunneling <gallery/tunneling>`:
        the time-dependent Schrödinger equation, animated.

    .. figure:: images/gallery/ground_temperature_preview.png
        :target: gallery/ground_temperature.html
        :alt: Temperature profiles in the ground over a day

        :doc:`The daily temperature in the ground <gallery/ground_temperature>`:
        a boundary value that changes in time.

    .. figure:: images/gallery/layered_wall_preview.png
        :target: gallery/layered_wall.html
        :alt: The temperature in a wall of brick, insulation and render

        :doc:`Heat flow through a layered wall <gallery/layered_wall>`:
        a jumping coefficient in conservative form.

    .. figure:: images/gallery/finite_volume_preview.png
        :target: gallery/finite_volume.html
        :alt: The temperature and heat flux in a plate with a copper layer

        :doc:`Finite volumes on a plate <gallery/finite_volume>`:
        cells that keep the heat balance exactly.

    .. figure:: images/gallery/ball_modes_preview.png
        :target: gallery/ball_modes.html
        :alt: Eigenvalues of the Laplacian in a ball with their multiplicities

        :doc:`Vibrations of a ball <gallery/ball_modes>`:
        spherical coordinates through the origin and the poles.

    .. figure:: images/gallery/timoshenko_beam_preview.png
        :target: gallery/timoshenko_beam.html
        :alt: The deflection of a thick beam, with and without shear

        :doc:`A thick beam <gallery/timoshenko_beam>`:
        a system of two equations for two fields.

    .. figure:: images/gallery/stokes_preview.png
        :target: gallery/stokes.html
        :alt: Streamlines and pressure of Stokes flow in a lid-driven cavity

        :doc:`Slow viscous flow <gallery/stokes>`:
        the Stokes equations on a staggered grid.

    .. figure:: images/gallery/hydrogen_preview.png
        :target: gallery/hydrogen.html
        :alt: Radial wave functions of hydrogen and the errors of their energies

        :doc:`The hydrogen atom <gallery/hydrogen>`:
        energy levels on a non-uniform grid.

    .. figure:: images/gallery/capacitor_preview.png
        :target: gallery/capacitor.html
        :alt: Potential and field lines of a plate capacitor

        :doc:`A plate capacitor <gallery/capacitor>`:
        conductors as conditions inside the grid.

    .. figure:: images/gallery/plucked_string_preview.png
        :target: gallery/plucked_string.html
        :alt: A plucked string and the error of its kinks

        :doc:`A plucked string <gallery/plucked_string>`:
        the wave equation with kinks, animated.

    .. figure:: images/gallery/yee_cavity_preview.png
        :target: gallery/yee_cavity.html
        :alt: An electromagnetic pulse in a metal box

        :doc:`Light in a box <gallery/yee_cavity>`:
        Maxwell's equations on a Yee grid, animated.

    .. figure:: images/gallery/gray_scott_preview.png
        :target: gallery/gray_scott.html
        :alt: Spots and stripes of the Gray-Scott reaction-diffusion system

        :doc:`Patterns from chemistry <gallery/gray_scott>`:
        a time-dependent system of two fields, animated.

    .. figure:: images/gallery/advection_schemes_preview.png
        :target: gallery/advection_schemes.html
        :alt: A square pulse advected with four schemes

        :doc:`Schemes for advection <gallery/advection_schemes>`:
        centered, upwind and WENO at a jump.

    .. figure:: images/gallery/flux_limiters_preview.png
        :target: gallery/flux_limiters.html
        :alt: Four flux limiters and a square pulse advected with them

        :doc:`Flux limiters <gallery/flux_limiters>`:
        TVD schemes, ENO and WENO at jumps and smooth peaks.

    .. figure:: images/gallery/burgers_preview.png
        :target: gallery/burgers.html
        :alt: A shock wave of the Burgers equation

        :doc:`A shock wave <gallery/burgers>`:
        the Burgers equation with WENO.

    .. figure:: images/gallery/filtering_preview.png
        :target: gallery/filtering.html
        :alt: Transfer functions of filters and a filtered front

        :doc:`Filtering <gallery/filtering>`:
        compact filters keep central schemes stable.

    .. figure:: images/gallery/mehrstellen_preview.png
        :target: gallery/mehrstellen.html
        :alt: Stencils and errors of three Laplacians

        :doc:`The Mehrstellen scheme <gallery/mehrstellen>`:
        fourth order with the 9-point stencil.

    .. figure:: images/gallery/cylinder_flow_preview.png
        :target: gallery/cylinder_flow.html
        :alt: Streamlines around a cylinder on a polar grid

        :doc:`Flow around a cylinder <gallery/cylinder_flow>`
        on a curvilinear grid.

    .. figure:: images/gallery/embedded_boundary_preview.png
        :target: gallery/embedded_boundary.html
        :alt: The solution of the Poisson equation in a flower-shaped domain

        :doc:`A curved boundary <gallery/embedded_boundary>` on a square
        grid: steps against Shortley-Weller.

    .. figure:: images/gallery/sbp_advection_preview.png
        :target: gallery/sbp_advection.html
        :alt: Eigenvalues of two advection operators and the growth of their solutions

        :doc:`Advection with an inflow boundary <gallery/sbp_advection>`:
        summation by parts against one-sided stencils.

    .. figure:: images/gallery/fractional_preview.png
        :target: gallery/fractional.html
        :alt: Fractional relaxation and fractional diffusion

        :doc:`Fractional derivatives <gallery/fractional>`:
        relaxation with memory and diffusion with long jumps.
