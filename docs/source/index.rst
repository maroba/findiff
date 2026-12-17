.. image:: images/findiff_logo.png
    :width: 110
    :align: right
    :alt: findiff logo

=======
findiff
=======

**Finite difference derivatives for NumPy arrays: any order, any accuracy, any number of
dimensions.**

.. figure:: ../assets/derivatives.png
    :width: 100%
    :alt: A function on a two-dimensional grid and three of its derivatives

    A function on a grid and three of its derivatives. Each one is a line of code.


Quick Start
-----------

.. code-block:: bash

    pip install --upgrade findiff

.. code-block:: python

    import numpy as np
    from findiff import Diff

    x = y = np.linspace(-3, 3, 200)
    dx = dy = x[1] - x[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(2 * X) * np.cos(Y) * np.exp(-(X**2 + Y**2) / 4)

    d_dx = Diff(0, dx)  # the derivative along axis 0
    d_dy = Diff(1, dy)  # the derivative along axis 1

    df_dx = d_dx(f)
    d2f_dxdy = (d_dx * d_dy)(f)
    laplace_f = (d_dx**2 + d_dy**2)(f, acc=4)  # fourth order accurate

``Diff`` is a first derivative along one axis. Everything else is built from it with ``+``,
``*`` and ``**``, the way you write the math, also with coefficients that vary over the grid.
At the boundary of the grid *findiff* switches to one-sided stencils, so the accuracy order
holds for the whole array. Uniform, non-uniform and periodic grids work the same way.


What You Can Do With It
-----------------------

.. container:: gallery-grid

    .. figure:: images/gallery/critical_points_preview.png
        :target: gallery/critical_points.html
        :alt: Critical points of a landscape

        :doc:`gallery/critical_points`: find and classify the summits, pits and passes of a
        landscape.

    .. figure:: images/gallery/field_lines_preview.png
        :target: gallery/field_lines.html
        :alt: Field lines of three charges

        :doc:`gallery/field_lines`: the electric field of three charges from the gradient of
        their potential.

    .. figure:: images/gallery/vortices_preview.png
        :target: gallery/vortices.html
        :alt: Vortices in a flow

        :doc:`gallery/vortices`: curl and divergence of a flow.

    .. figure:: images/gallery/kepler_preview.png
        :target: gallery/kepler.html
        :alt: Acceleration of a planet from its orbit

        :doc:`gallery/kepler`: the law of gravitation from the positions of a planet.

    .. figure:: images/gallery/stencils_preview.png
        :target: gallery/stencils.html
        :alt: Stencils at the boundary

        :doc:`gallery/stencils`: the stencils *findiff* uses inside and at the edges.

    .. figure:: images/gallery/drum_preview.png
        :target: gallery/drum.html
        :alt: Vibration modes of a drum

        :doc:`gallery/drum`: the vibration modes of a drum as an eigenvalue problem.

The :doc:`gallery <gallery>` has more examples, each with the picture, an explanation and the
complete program.


Where to Go Next
----------------

* :doc:`getting-started/index`: the essentials on one page, in about ten minutes.
* :doc:`gallery`: examples with pictures and code.
* :doc:`guides/index`: one page per topic, from derivatives on non-uniform grids to
  time-dependent differential equations.
* :doc:`comparison`: is *findiff* the right tool for your problem? A comparison with
  ``numpy.gradient``, automatic differentiation and other packages.
* :doc:`api/index`: every class and function.
* `Changelog <https://github.com/maroba/findiff/blob/master/CHANGES.md>`_: what is new in each
  release.


.. toctree::
    :hidden:
    :caption: Start

    getting-started/index
    comparison

.. toctree::
    :hidden:
    :caption: Learn

    guides/index
    gallery

.. toctree::
    :hidden:
    :caption: Reference

    api/index
    theory/index
    migration
    citation
    Changelog <https://github.com/maroba/findiff/blob/master/CHANGES.md>
