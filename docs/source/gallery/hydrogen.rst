=======================================
The Hydrogen Atom on a Non-Uniform Grid
=======================================

.. image:: ../images/gallery/hydrogen.png
    :width: 700
    :align: center
    :alt: Radial wave functions of hydrogen and the errors of their energies on two grids

The wave function of an s state of hydrogen is :math:`u(r)/r`, where, in atomic
units, the radial function :math:`u` solves

.. math::

   -\frac{1}{2}\,u'' - \frac{1}{r}\,u = E\,u, \qquad u(0) = 0.

The exact energies are :math:`E_n = -1/(2n^2)`. Near the nucleus the
potential is steep and the wave functions bend sharply; far away they decay
slowly. A grid with the same spacing everywhere wastes points outside and
has too few near :math:`r = 0`.

On a non-uniform grid, *findiff* takes the coordinates instead of the
spacing. Here both grids have 100 points up to :math:`r = 80`. On the
uniform grid, the first point after the nucleus is at :math:`r = 0.81`, and
the ground state energy is off by 9.4 %. The non-uniform grid puts its first
point at :math:`r = 0.054`, and the errors of the four lowest energies are at
most :math:`2.3 \cdot 10^{-5}`, 700 to 11000 times smaller.

.. literalinclude:: hydrogen.py
    :language: python
    :end-before: def plot(

On a non-uniform grid the matrix of the operator is not symmetric, so the
program uses ``eigs`` instead of ``eigsh``. With a shift ``sigma``, the
eigenvalue solver works with :math:`(H - \sigma)^{-1}`, whose largest
eigenvalues belong to the energies closest to :math:`\sigma`; this finds the
bound states near :math:`E = -1` quickly. The complete program, including the
plot, is
:download:`hydrogen.py <hydrogen.py>`. :doc:`../guides/grids` explains
non-uniform grids and :doc:`../theory/non-uniform-grids` the formulas behind
them; :doc:`double_well` is another eigenvalue problem from quantum
mechanics.
