============================================
Polar, Cylindrical and Spherical Coordinates
============================================

Disks, pipes and balls are best described in the coordinates that fit
them. :class:`~findiff.PolarGrid`, :class:`~findiff.CylindricalGrid` and
:class:`~findiff.SphericalGrid` set up a grid in polar :math:`(r, \varphi)`,
cylindrical :math:`(r, \varphi, z)` or spherical :math:`(r, \theta,
\varphi)` coordinates and provide the gradient, divergence, curl and
Laplacian there, also through the origin and the poles, where the formulas
are singular.

.. code:: python

    import numpy as np
    from findiff import (
        PDE,
        BoundaryConditions,
        CylindricalGrid,
        PolarGrid,
        SphericalGrid,
    )
    from findiff.grids import tanh_stretched

.. versionadded:: 0.17.0


Polar Coordinates
-----------------

``PolarGrid.disk`` creates a grid of a whole disk. The arrays on the grid
have the radius along the first axis and the angle along the second; the
grid has the coordinates as arrays, both polar (``R``, ``Phi``) and
Cartesian (``X``, ``Y``):

.. code:: python

    grid = PolarGrid.disk(1.0, n_r=40, n_phi=80, acc=4)
    grid.shape         # (40, 80)
    grid.r[:2]         # 0.0127, 0.0380: half a step, then one more
    grid.r[-1]         # 1.0
    X, Y = grid.X, grid.Y

No grid point lies at the origin: the first radius is half a step away
from it. The Laplacian

.. math::

    \nabla^2 = \frac{\partial^2}{\partial r^2}
    + \frac{1}{r}\frac{\partial}{\partial r}
    + \frac{1}{r^2}\frac{\partial^2}{\partial \varphi^2}

is an operator like any other in *findiff*, and its radial derivatives
reach through the origin to the values on the opposite side:

.. code:: python

    L = grid.laplacian()
    f = np.exp(X) * np.cos(Y) + X**2 * Y
    np.abs(L(f) - 2 * Y).max()  # 2.3e-04, also next to the origin

Vector fields are given by their components in the basis :math:`(e_r,
e_\varphi)` of the coordinates, and ``gradient``, ``divergence`` and
``curl`` work with these components:

.. code:: python

    F_r, F_phi = grid.gradient(X**2 + Y**2)          # 2 r and 0
    div = grid.divergence([grid.R, 0 * grid.R])      # 2
    curl = grid.curl([0 * grid.R, grid.R])           # 2, a rotation

The curl of a field in the plane is the scalar :math:`\frac1r
\partial_r(r F_\varphi) - \frac1r \partial_\varphi F_r`, the component
perpendicular to the plane. For other equations, ``grid.diff("r")``,
``grid.diff("phi", 2)`` and so on give the derivatives with respect to one
coordinate, as operators that can be added and multiplied by numbers and
arrays.


Solving on a Disk
-----------------

The operators work with :class:`~findiff.PDE` and with the eigenvalue
solvers. Since the origin is an ordinary point of the grid, conditions are
only needed on the rim, the last radius:

.. code:: python

    bc = BoundaryConditions(grid.shape)
    bc[-1, :] = 0

    u = PDE(L, -np.ones(grid.shape), bc).solve()
    np.abs(u - (1 - grid.R**2) / 4).max()  # 2.1e-13

    values, modes = L.eigs(grid.shape, k=4, sigma=0, bc=bc)
    np.sort(-values.real)  # 5.78318, 14.68196, 14.68196, 26.37449

These are the vibrations of a drum: the exact eigenvalues are the squared
zeros of the Bessel functions, :math:`j_{0,1}^2 = 5.78319`, :math:`j_{1,1}^2
= 14.68197` (twice, for :math:`\cos\varphi` and :math:`\sin\varphi`) and
:math:`j_{2,1}^2 = 26.37462`. They converge with the accuracy order, 2 or
4, origin included.


Annuli and Stretched Radii
--------------------------

``PolarGrid(r, n_phi)`` takes any increasing, positive radii. Without
``origin=True``, the grid is an annulus, whose inner rim needs conditions as
well. The radii need not be uniform; :func:`findiff.grids.tanh_stretched`
clusters them at both rims, where boundary layers are:

.. code:: python

    r = tanh_stretched(0.5, 1.0, 41, strength=2)
    annulus = PolarGrid(r, n_phi=64, acc=4)

    bc = BoundaryConditions(annulus.shape)
    bc[0, :] = 0
    bc[-1, :] = np.log(2)
    u = PDE(annulus.laplacian(), np.zeros(annulus.shape), bc).solve()
    np.abs(u - np.log(annulus.R / 0.5)).max()  # 9.7e-09

A grid through the origin may have non-uniform radii, too:
``PolarGrid(r, n_phi, origin=True)`` with an even number of angles, so that
every angle has its opposite. The stencils at the origin are accurate when
the first radius is half the distance to the second, as for ``disk``.


Cylindrical Coordinates
-----------------------

``CylindricalGrid`` adds an axis :math:`z` with any increasing coordinates;
``cylinder`` includes the axis :math:`r = 0`:

.. code:: python

    z = np.linspace(0, 2, 41)
    cylinder = CylindricalGrid.cylinder(1.0, n_r=20, n_phi=40, z=z, acc=4)
    cylinder.shape  # (20, 40, 41)

    f = cylinder.R**2 * cylinder.Z
    cylinder.laplacian()(f)  # 4 z

The vector operators take the components :math:`(F_r, F_\varphi, F_z)`, and
``curl`` returns three components.


Spherical Coordinates
---------------------

``SphericalGrid`` has the radius, the polar angle :math:`\theta` from the
:math:`z` axis and the azimuth :math:`\varphi`. The polar angles lie half a
step away from the poles, and the stencils of :math:`\theta`-derivatives
run over a pole to the opposite azimuth, which needs an even number of
azimuths. ``ball`` includes the origin:

.. code:: python

    ball = SphericalGrid.ball(1.0, n_r=16, n_theta=16, n_phi=32, acc=4)
    ball.shape  # (16, 16, 32)

    harmonic = ball.R**2 * (3 * np.cos(ball.Theta) ** 2 - 1)
    np.abs(ball.laplacian()(harmonic)).max()  # 5.8e-03, exact: 0

    grad = ball.gradient(ball.Z)  # (cos θ, -sin θ, 0)

The Laplacian

.. math::

    \nabla^2 = \frac{1}{r^2} \frac{\partial}{\partial r} \Big( r^2
    \frac{\partial}{\partial r} \Big) + \frac{1}{r^2 \sin\theta}
    \frac{\partial}{\partial \theta} \Big( \sin\theta
    \frac{\partial}{\partial \theta} \Big) + \frac{1}{r^2 \sin^2\theta}
    \frac{\partial^2}{\partial \varphi^2}

has the spherical harmonics :math:`Y_l^m` as eigenfunctions of its angular
part, with the eigenvalues :math:`-l(l+1)/r^2`. Vector fields have the
components :math:`(F_r, F_\theta, F_\varphi)`.


Accuracy at the Origin and the Poles
------------------------------------

All derivatives keep their accuracy order for smooth fields, also next to
the origin and the poles: the values on the other side continue a smooth
function along the line through the singular point. The terms divided by
:math:`r` or :math:`\sin\theta` multiply the error of the derivatives in the
rings next to them. Next to the origin and the axis, fields vary with the
angle like :math:`\cos\varphi` and :math:`\sin\varphi`, so the stencils of
the angular derivatives are scaled to be exact for these two functions,
which changes them by no more than their error. With that, the gradient,
the divergence and the curl keep the order ``acc`` in these rings as well,
and the Laplacian is one order less accurate there. In the solution of an
equation, these few rings hardly count, and it keeps the full order; see
:doc:`../theory/coordinate-systems`.

Near the origin, the grid points of the angle lie close together. Explicit
time steps of diffusion or wave equations must therefore be small, as on
any grid with small cells; implicit methods (:doc:`time-dependent-pdes`) do
not have this restriction.


Writing the Operators by Hand
-----------------------------

Any operator with coefficients that depend on the coordinates can also be
written as it stands in the formula, with :class:`~findiff.Diff` on the
axes of the arrays. This is the Laplacian on an annulus:

.. code:: python

    from findiff import Diff

    r = np.linspace(0.1, 10, 100)
    phi = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    dr, dphi = r[1] - r[0], phi[1] - phi[0]
    R, Phi = np.meshgrid(r, phi, indexing="ij")

    laplace_polar = (
        Diff(0, dr) ** 2
        + (1 / R) * Diff(0, dr)
        + (1 / R**2) * Diff(1, dphi, periodic=True) ** 2
    )
    laplace_polar(R**2)  # 4 everywhere

Without the grids above, the origin cannot be on such a grid. For grids
that follow the shape of a domain without a formula for the coordinates,
see :doc:`curvilinear-grids`. The gallery example
:doc:`../gallery/ball_modes` computes the vibrations of a ball.
