====================
Vibrations of a Ball
====================

.. image:: ../images/gallery/ball_modes.png
    :width: 720
    :align: center
    :alt: The lowest eigenvalues of the Laplacian in a ball with their multiplicities, a mode of degree two on a sphere inside, and the errors of the lowest eigenvalue of a disk and a ball

The pressure in a spherical cavity whose wall keeps it at zero vibrates in
modes that are eigenfunctions of the Laplacian:

.. math::

    \nabla^2 p = -k^2 p, \qquad p = 0 \text{ on } r = 1 .

They are a spherical Bessel function of the radius times a spherical
harmonic, :math:`p = j_l(k r)\, Y_l^m(\theta, \varphi)`, with :math:`k` a
zero of :math:`j_l`. The eigenvalue :math:`k^2` does not depend on
:math:`m`, so it belongs to all :math:`2l + 1` harmonics of degree
:math:`l`.

:class:`~findiff.SphericalGrid` writes the Laplacian in spherical
coordinates on a grid that contains the whole ball: ``SphericalGrid.ball``
puts the first radius half a step away from the origin and the polar angles
half a step away from the poles, and the stencils of the derivatives run
through the origin and over the poles to the points opposite. With
:math:`14 \times 14 \times 28` points and ``acc=4``, the 17 lowest
eigenvalues come out in groups of 1, 3, 5, 1 and 7 (left panel), as the
degrees :math:`l = 0, 1, 2, 0, 3` demand: :math:`\pi^2 = 9.8696` is
9.8698, :math:`j_{1,1}^2 = 20.191` is 20.185, and the groups split a little
(33.127 to 33.136 for 33.217), since the grid is not symmetric under all
rotations. The eigenvectors of a group are any combinations of its
harmonics; the one in the middle panel is :math:`Y_2^0`, which does not
depend on the azimuth.

The right panel shows the error of the lowest eigenvalue against the number
of radial points, for the disk in polar coordinates
(:class:`~findiff.PolarGrid`, exact :math:`j_{0,1}^2 = 5.7832`) and for the
ball. Both converge with order 2 for ``acc=2``; for ``acc=4``, the disk
converges with order 4 (:math:`10^{-6}` on 40 radii), and the ball falls
from :math:`10^{-2}` to :math:`10^{-4}`, faster, but not yet at a steady
rate on these coarse grids. The origin and the poles do not spoil the
order: the rings of grid points next to them have a larger truncation
error, but they are few, see :doc:`../theory/coordinate-systems`.

.. literalinclude:: ball_modes.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`ball_modes.py <ball_modes.py>`.
:doc:`../guides/polar-coordinates` explains the grids in polar, cylindrical
and spherical coordinates, and :doc:`drum` computes the modes of a disk on a
Cartesian grid instead.
