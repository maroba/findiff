===================
The Modes of a Drum
===================

.. image:: ../images/gallery/drum.png
    :width: 640
    :align: center
    :alt: Eight vibration modes of a circular membrane

The vibration modes of a membrane are the eigenfunctions of the Laplacian
that vanish on the rim, and the frequencies are the square roots of the
eigenvalues. *findiff* works on rectangular grids, but an
:class:`~findiff.EmbeddedDomain` cuts any shape out of them, here the unit
disk, given by the level set :math:`x^2 + y^2 - 1`, which is negative
inside.

The frequencies of a round drum are known: they are zeros of Bessel
functions. Relative to the lowest one they are 1.593, 2.136, 2.295 and
2.653; the computed ratios agree with these to three digits. The modes with
nodal lines through the center come in pairs of equal frequency. The
overtones are no multiples of the lowest frequency, which is why a drum has
no clear pitch.

The rim does not pass through the grid points. Where a grid line crosses
it, the neighboring grid point uses the crossing point, at its exact
distance, instead of its neighbor outside (the method of Shortley and
Weller). This keeps the second order of accuracy: the lowest frequency is
off by 0.007 % on this grid of :math:`101 \times 101` points. Cutting the
disk out of the grid in steps, by setting :math:`u = 0` at all grid points
outside, is only of first order, and the frequency is 0.6 % too low.

.. literalinclude:: drum.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`drum.py <drum.py>`. :doc:`../guides/embedded-boundaries` explains embedded domains and
:doc:`embedded_boundary` compares them with the steps.
