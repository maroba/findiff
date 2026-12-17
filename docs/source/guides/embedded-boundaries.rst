===================
Embedded Boundaries
===================

A domain with a curved boundary, such as a disk or the cross section of a
pipe, does not fit a rectangular grid. One way out is a
:doc:`curvilinear grid <curvilinear-grids>` that follows the boundary. The
other is to keep the rectangular grid and *embed* the domain in it:
``EmbeddedDomain`` cuts the domain out of the grid and treats the grid
points next to the boundary with special stencils.

.. code:: python

    import numpy as np
    from findiff import EmbeddedDomain, TimeDependentPDE

Describing the Domain
---------------------

The domain is given by a *level set* function :math:`\phi`, negative inside
and positive outside, with the boundary at :math:`\phi = 0`. The unit disk
is :math:`\phi = x^2 + y^2 - 1`. The boundary values are a number or a
function of the coordinates:

.. code:: python

    x = y = np.linspace(-1.2, 1.2, 49)
    disk = EmbeddedDomain(
        [x, y],
        lambda X, Y: X**2 + Y**2 - 1,
        boundary=lambda X, Y: np.exp(X) * np.sin(Y),
    )
    disk.inside.sum()  # 1245 grid points inside

The grid must contain the whole domain. *findiff* finds the points where
the grid lines cross the boundary, by bisection along each grid line, to
machine precision. ``disk.boundary_points()`` returns them. If the level set
is only known at the grid points, pass the array of its values instead of a
function; the crossings are then found by linear interpolation.

Solving Equations
-----------------

``disk.laplacian()`` is the Laplacian, ``disk.diff(axis, order)`` a first or
second derivative along an axis. They combine with numbers and arrays like
other operators. ``disk.solve`` solves an equation inside the domain with
the boundary values of the domain:

.. code:: python

    X, Y = np.meshgrid(x, y, indexing="ij")
    u = disk.solve(disk.laplacian(), 0)  # Laplace equation
    np.nanmax(np.abs(u - np.exp(X) * np.sin(Y)))  # 2.2e-05

The solution is NaN outside the domain. With the Helmholtz operator
``disk.laplacian() + 4`` and a right-hand side, or with first derivatives
for advection-diffusion problems, it works the same way.

How It Works
------------

At a grid point next to the boundary, the neighbor on the other side of the
boundary is replaced by the crossing point, at its actual distance
:math:`\theta h` with :math:`0 < \theta \le 1`, and the derivatives use the
formulas for three unequally spaced points. This is the method of Shortley
and Weller. The Laplacian is of second order, like on a rectangle.
The simpler alternative, to set the boundary values at all grid points
outside the domain, makes the boundary a staircase, and the error is of
first order; see the comparison in :doc:`../gallery/embedded_boundary`.

The boundary values enter the equations at the grid points next to the
boundary as known terms. Applied to an array, the operators of the domain
leave them out, so that they agree with their matrices;
``disk.boundary_terms(operator)`` returns them. ``disk.solve(L, f)`` is
short for

.. code:: python

    from findiff import PDE

    L = disk.laplacian()
    f = np.zeros(disk.shape)
    rhs = np.where(disk.inside, f - disk.boundary_terms(L), 0)
    u = PDE(L, rhs, disk.boundary_conditions()).solve()

where ``disk.boundary_conditions()`` sets the points outside to zero.

Eigenvalues and Time-Dependent Problems
---------------------------------------

For eigenvalue problems, pass the boundary conditions of the domain to
``eigs``. The matrix is not symmetric near the boundary, so use ``eigs``,
not ``eigsh``. The lowest frequency of a drum, the square root of the
lowest eigenvalue :math:`2.4048^2` of :math:`-\nabla^2` on the unit disk:

.. code:: python

    drum = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1)
    values, modes = (-drum.laplacian()).eigs(
        drum.shape, k=1, sigma=5, bc=drum.boundary_conditions()
    )
    np.sqrt(values.real)  # [2.4038]

For time-dependent problems, pass the boundary terms as the source:

.. code:: python

    L = disk.laplacian()
    t = np.linspace(0, 1, 101)
    u0 = np.zeros(disk.shape)
    pde = TimeDependentPDE(
        L, u0, disk.boundary_conditions(), t, source=disk.boundary_terms(L)
    )
    u = pde.solve(method="backward-euler")

Grid points very close to the boundary make the problem stiff: the
Laplacian has large eigenvalues there. Explicit methods then need very small
time steps, and Crank-Nicolson does not damp these modes, so that the
solution oscillates from step to step. Backward Euler damps them.

The gallery example :doc:`../gallery/drum` computes the vibration modes of
a drum, and :doc:`../theory/embedded-boundaries` explains why the method is
of second order although its stencils next to the boundary are only of first
order.
