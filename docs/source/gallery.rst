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
    gallery/short_waves
    gallery/kepler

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


Under the Hood
==============

.. toctree::
    :hidden:

    gallery/stencils
    gallery/matrices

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


Differential Equations
======================

.. toctree::
    :hidden:

    gallery/oscillator
    gallery/laplace_poisson
    gallery/heat_plate
    gallery/advection_diffusion
    gallery/heat_equation
    gallery/drum
    gallery/double_well
    gallery/double_slit
    gallery/tunneling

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
