======================================
Coordinate Systems and Grid Generation
======================================

.. versionadded:: 0.17.0

This page derives the operators of vector calculus in polar, cylindrical
and spherical coordinates, explains how *findiff* handles the origin and the
poles, where these coordinates are singular, and why the accuracy order
survives there. It closes with the grids of :mod:`findiff.grids`: stretched
grids along one axis and grids from their boundary curves. For the usage,
see :doc:`../guides/polar-coordinates` and :doc:`../guides/curvilinear-grids`.


Orthogonal Coordinates
----------------------

In orthogonal coordinates :math:`(q_1, q_2, q_3)`, a small step
:math:`dq_i` moves a distance :math:`h_i\, dq_i` along the unit vector
:math:`e_i`, with the *scale factors* :math:`h_i`: :math:`(1, r)` for polar
coordinates, :math:`(1, r, 1)` for cylindrical and :math:`(1, r, r
\sin\theta)` for spherical ones. Gradient, divergence and Laplacian follow
from the volume element :math:`h_1 h_2 h_3\, dq_1 dq_2 dq_3` and the
divergence theorem:

.. math::

    \nabla f = \sum_i \frac{e_i}{h_i} \frac{\partial f}{\partial q_i},
    \qquad
    \nabla \cdot F = \frac{1}{h_1 h_2 h_3} \sum_i \frac{\partial}{\partial
    q_i} \Big( \frac{h_1 h_2 h_3}{h_i} F_i \Big),
    \qquad
    \nabla^2 = \nabla \cdot \nabla,

and the curl from Stokes' theorem,

.. math::

    (\nabla \times F)_1 = \frac{1}{h_2 h_3} \Big( \frac{\partial (h_3
    F_3)}{\partial q_2} - \frac{\partial (h_2 F_2)}{\partial q_3} \Big)

and cyclically. The vector components :math:`F_i` refer to the local basis
:math:`e_i`, which turns with the position. *findiff* expands the products
with the product rule, for example :math:`\frac{1}{r}\partial_r (r F_r) =
\partial_r F_r + F_r / r`, and takes all derivatives with the stencils of
:class:`~findiff.Diff` along the axes of the grid, of the accuracy order
``acc``. The angle :math:`\varphi` is periodic.


The Singularity at the Origin
-----------------------------

The coefficients :math:`1/r` and :math:`1/r^2` are infinite at the origin,
although the Laplacian of a smooth function is finite there: the
coordinates are singular, not the function. Classical remedies put a grid
point at the origin with a special formula, for example the Cartesian
Laplacian on the points around it, and lose accuracy or symmetry there.

*findiff* follows Mohseni and Colonius (2000) instead. The radii start half
a step away from the origin, :math:`r_j = (j + \tfrac12)\Delta r`, so that
no grid point lies on it. Along a line through the origin, the radius
continues to negative values, and a smooth function :math:`f` continues
smoothly, with the values on the opposite side:

.. math::

    f(-r, \varphi) = f(r, \varphi + \pi).

Together, the two halves of the line are a uniform grid with the spacing
:math:`\Delta r` that runs through the origin, and the radial derivatives
are taken with centered stencils on it, with the values at the opposite
angle, which therefore must be on the grid: the number of angles is even.
Vector components change their sign on the opposite side, since the
directions :math:`e_r` and :math:`e_\varphi` there are opposite:
:math:`F_r(-r, \varphi) = -F_r(r, \varphi + \pi)`. In a ball, the opposite
point is the antipode, :math:`(r, \pi - \theta, \varphi + \pi)`, where
:math:`e_\theta` is the same and :math:`e_r`, :math:`e_\varphi` are
reversed.

On a sphere, the poles :math:`\theta = 0, \pi` are singular in the same
way, with :math:`1/\sin\theta`. The polar angles start half a step away from
the pole, :math:`\theta_j = (j + \tfrac12)\pi / n_\theta`, and a meridian
continues over the pole on the opposite azimuth: the great circle through
both poles is a periodic line of :math:`2 n_\theta` points, on which the
:math:`\theta`-derivatives are periodic stencils. Here :math:`e_\theta`
and :math:`e_\varphi` change their sign, :math:`e_r` does not.


Accuracy Next to the Singular Points
------------------------------------

The derivatives along the continued lines have the full accuracy order
:math:`p` everywhere. But in the ring of grid points next to the origin,
the terms divided by :math:`r = \Delta r / 2` multiply the error of a
derivative by :math:`2/\Delta r`.

This would be worst for the derivatives with respect to the angle. Near the
origin, a smooth field is :math:`a + r\,(b \cos\varphi + c \sin\varphi) +
O(r^2)`, and the components of a smooth vector field in the basis of the
coordinates are :math:`b \cos\varphi + c \sin\varphi + O(r)`: the first
Fourier mode in the angle comes with the lowest power of :math:`r`, and its
derivatives are divided by :math:`r` or :math:`r^2`. A stencil of order
:math:`p` differentiates :math:`\cos\varphi` with a relative error of the
order :math:`\Delta\varphi^p`, and the division would leave the divergence
and the curl in a disk with the order :math:`p - 1`. In a ball, the
derivative with respect to the azimuth is divided by :math:`r \sin\theta`,
which is of the order :math:`\Delta r\, \Delta\theta` next to the origin and
the axis: the order would be :math:`p - 2`, and with :math:`p = 2` the error
would not fall at all. Therefore the stencils of the angular derivatives,
along :math:`\varphi` and along the great circles of :math:`\theta`, are
scaled so that they are exact for :math:`\cos\varphi` and
:math:`\sin\varphi`; for :math:`p = 2` these are

.. math::

    \frac{\partial f}{\partial \varphi} \approx
    \frac{f_{k+1} - f_{k-1}}{2 \sin\Delta\varphi},
    \qquad
    \frac{\partial^2 f}{\partial \varphi^2} \approx
    \frac{f_{k+1} - 2 f_k + f_{k-1}}{4 \sin^2(\Delta\varphi / 2)},

and for higher orders the centered stencils divided by the factor that they
multiply :math:`e^{i\varphi}` with, relative to the exact derivative. The
factor differs from one by the order :math:`\Delta\varphi^p`, so the stencils
keep their order. With them, the gradient, the divergence and the curl have
the order :math:`p` everywhere, also in the rings next to the origin and
the poles.

The Laplacian keeps a truncation error of order :math:`p - 1` in the ring
next to the origin, from the radial term :math:`\frac1r \partial_r` of
functions like :math:`r^{p+1} \cos\varphi`, and next to the poles of a
sphere from :math:`\cot\theta\, \partial_\theta`. In the solution of an
equation, the error is the truncation error weighted with the Green's
function and the area of the cells; the ring has an area of order
:math:`\Delta r^2`, and the solution keeps the order :math:`p`:

.. code:: python

    import numpy as np
    from findiff import PDE, BoundaryConditions, PolarGrid

    for n in (16, 32, 64):
        grid = PolarGrid.disk(1.0, n, 2 * n)
        X, Y = grid.X, grid.Y
        u = X * np.exp(Y)                  # the exact solution
        f = X * np.exp(Y)                  # its Laplacian
        tau = grid.laplacian()(u) - f      # the truncation error
        bc = BoundaryConditions(grid.shape)
        bc[-1, :] = u[-1]
        error = PDE(grid.laplacian(), f, bc).solve() - u
        print(n, np.abs(tau[0]).max(), np.abs(error).max())
    # 16 4.5e-02 1.7e-03
    # 32 1.7e-02 4.2e-04
    # 64 7.3e-03 1.1e-04

The truncation error in the first ring falls by 2.6 and 2.4 when the step is
halved, and by two on finer grids; the error of the solution falls by four.
The same holds at the poles of a sphere and in a ball; the eigenvalues of
the Laplacian in a disk converge with order 2 and 4 for ``acc=2`` and
``acc=4`` (:doc:`../gallery/ball_modes`). This is the supraconvergence of
:doc:`cell-centered-grids` again.

The grid points of the first ring are :math:`\Delta r\, \Delta\varphi / 2`
apart, much closer than elsewhere. Explicit time integration of diffusion
or waves needs time steps that resolve this smallest distance, which makes
explicit methods expensive on fine polar grids; implicit methods are not
affected. Mohseni and Colonius filter the shortest angular waves near the
origin to relax the restriction; *findiff* does not.


Stretched Grids
---------------

The stencils of *findiff* on non-uniform grids keep their order on any grid
(:doc:`non-uniform-grids`), but their error constants grow where the spacing
changes abruptly. A grid :math:`x_j = x(\xi_j)` that is the image of a
uniform grid under a smooth mapping avoids this: its error behaves like that
on the uniform grid of :math:`\xi`, with the local spacing in the role of
:math:`h` (Vinokur, 1983). The three generators are such mappings:

- :func:`~findiff.grids.tanh_stretched` uses :math:`x = \tfrac12 (1 +
  \tanh(\delta(\xi - \tfrac12)) / \tanh(\tfrac{\delta}{2}))`, smooth for
  any strength :math:`\delta`, with a ratio of the largest to the smallest
  spacing of about :math:`\cosh^2(\delta/2)`;
- :func:`~findiff.grids.geometric` uses a constant ratio :math:`q` of
  neighboring spacings, :math:`x \propto q^{\xi n}`, an exponential
  mapping, which is smooth as long as :math:`q` stays close to 1 when the
  grid is refined;
- :func:`~findiff.grids.chebyshev_nodes` are the images of uniform angles
  under :math:`x = -\cos(\pi\xi)`, whose spacing goes to zero like
  :math:`\xi^2` at the ends. Their smallest spacing is about
  :math:`\pi^2 (b-a) / (4 n^2)`.

Where the spacing jumps, as between two uniform grids of different
spacing, the classic three-point second derivative drops to first order;
*findiff*'s wider stencils keep the order, with a larger error.


Transfinite Interpolation
-------------------------

A two-dimensional grid from four boundary curves :math:`W(\eta)`,
:math:`E(\eta)` (the sides :math:`\xi = 0, 1`) and :math:`S(\xi)`,
:math:`N(\xi)` (the sides :math:`\eta = 0, 1`) is the sum of the two linear
interpolations between opposite curves, minus the bilinear interpolation
of the corners, which both contain (Gordon and Hall, 1973):

.. math::

    x(\xi, \eta) = (1-\xi) W(\eta) + \xi E(\eta) + (1-\eta) S(\xi) + \eta
    N(\xi) - \big[ (1-\xi)(1-\eta) S(0) + \xi (1-\eta) S(1) + (1-\xi)\eta
    N(0) + \xi\eta N(1) \big].

It reproduces all four curves exactly and the bilinear map of a
quadrilateral everywhere. The interior is smooth when the curves are; for
strongly concave domains the grid lines can cross, which
:class:`~findiff.CurvilinearGrid` detects as a change of the sign of the
Jacobian. Elliptic grid generators, which solve a Laplace equation for the
coordinates, avoid this at a higher cost (Thompson, Warsi and Mastin,
1985).
