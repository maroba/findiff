=========================
Finite Volumes on a Plate
=========================

.. image:: ../images/gallery/finite_volume.png
    :width: 720
    :align: center
    :alt: The temperature and heat flux in a plate with a copper layer, the heat flux out of the cooled edge, and the error of the mean temperature for two averages of the conductivity

A square plate is heated in a small square (orange) and cooled on its left
edge, where the temperature is held at 0; the other edges are insulated. A
layer of copper (blue), which conducts heat 100 times better than the
plate, runs across it. In the steady state, the temperature solves

.. math::

   \nabla \cdot (a \nabla u) = -q,

with the conductivity :math:`a` and the heat source :math:`q`. Here it is
solved on a cell-centered grid: the unknowns are the temperatures in the
cells, :class:`~findiff.DivGrad` with ``location="cells"`` computes the heat
flux on the faces between them, and
:class:`~findiff.CellBoundaryConditions` imposes the conditions on the faces
of the boundary cells, the edges of the plate.

Most of the heat finds its way into the copper and leaves the plate through
the 1/8 of the cooled edge that the copper occupies: 84% of it (middle
panel). The heat generated in the plate, 0.0625, leaves it through the
cooled edge, and the discrete equation keeps this balance on every grid: the
outflow differs from the source by :math:`3 \cdot 10^{-15}` on
:math:`16^2` cells and by :math:`3 \cdot 10^{-14}` on :math:`256^2`, the
rounding errors of the solver. This is the finite volume property: the flux
through each inner face leaves one cell and enters the next.

How the conductivity of two cells is averaged on the face between them
decides the accuracy (right panel). The arithmetic mean lets the faces next
to the copper conduct as if they were half copper, an error in a layer of
one cell, and the mean temperature converges only with order 1. The
harmonic mean adds the thermal resistances of the two half cells, as for
layers in series, and the temperature converges with order 2: on
:math:`256^2` cells, the error is 290 times smaller. The faces lie on the
edges of the copper layer here; the error is measured against a Richardson
extrapolation of the harmonic solutions on :math:`256^2` and :math:`512^2`
cells.

.. literalinclude:: finite_volume.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`finite_volume.py <finite_volume.py>`.
:doc:`../guides/cell-centered-grids` explains cell-centered grids and
their boundary conditions, and :doc:`../theory/cell-centered-grids` the
ghost cells and the conservation. :doc:`layered_wall` treats a jumping
coefficient on a grid of nodes in 1D.
