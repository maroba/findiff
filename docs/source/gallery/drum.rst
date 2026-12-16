===================
The Modes of a Drum
===================

.. image:: ../images/gallery/drum.png
    :width: 640
    :align: center
    :alt: Eight vibration modes of a circular membrane

The vibration modes of a membrane are the eigenfunctions of the Laplacian
that vanish on the rim, and the frequencies are the square roots of the
eigenvalues. *findiff* works on rectangular grids, but boundary conditions
can be set on any set of grid points. Here all points outside of the unit
circle get the condition :math:`u = 0`, which cuts a round drum out of the
square grid.

The frequencies of a round drum are known: they are zeros of Bessel
functions. Relative to the lowest one they are 1.593, 2.136, 2.295 and
2.653; the computed ratios agree with these to three digits. The modes with
nodal lines through the center come in pairs of equal frequency. The
overtones are no multiples of the lowest frequency, which is why a drum has
no clear pitch.

The rim follows the grid in steps, so the accuracy is of first order in the
grid spacing; the lowest frequency comes out 0.6 % too low on this grid.

.. literalinclude:: drum.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`drum.py <drum.py>`. :doc:`../guides/solving-pdes` explains eigenvalue problems and :doc:`../guides/boundary-conditions` boundary conditions.
