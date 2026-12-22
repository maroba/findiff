=================
Conservative Form
=================

Many equations of physics are conservation laws: the change of a quantity
in a volume is what flows in through its boundary. Diffusion with a
variable coefficient, :math:`\nabla \cdot (a \nabla u)`, and convection,
:math:`\nabla \cdot (\mathbf{v} u)`, are written as the divergence of a
flux. A discretization in the same form keeps the property: the flux that
leaves one grid cell enters the next one. ``DivGrad`` and ``Convection``
build these operators.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Convection, DivGrad, PDE

Diffusion with a Variable Coefficient
-------------------------------------

``DivGrad(a, h=...)`` is :math:`\nabla \cdot (a \nabla u) = \sum_k
\partial_k (a\, \partial_k u)` for a coefficient :math:`a` given at the grid
points. It takes the derivative to the midpoints between the grid points
(see :doc:`staggered-grids`), multiplies by the coefficient there and takes
the derivative back. With ``acc=2`` this is

.. math::

    \frac{a_{i+1/2} (u_{i+1} - u_i) - a_{i-1/2} (u_i - u_{i-1})}{h^2}.

.. code:: python

    x = np.linspace(0, 1, 101)
    dx = x[1] - x[0]
    a = 1 + x

    div_grad = DivGrad(a, h=dx)
    u = np.sin(x)
    exact = np.cos(x) - (1 + x) * np.sin(x)  # (a u')'
    print(np.abs(div_grad(u) - exact)[1:-1].max())  # 1.7e-05

    div_grad = DivGrad(a, h=dx, acc=4)
    print(np.abs(div_grad(u) - exact)[2:-2].max())  # 1.9e-09

At the first and the last grid points, the derivative back to the nodes is
extrapolated and less accurate; for boundary value problems, these rows are
replaced by the boundary conditions anyway. From ``acc=4`` on, the stencils
at the first midpoints are one-sided as well, and the operator is one order
less accurate at the ``acc - 1`` grid points next to a boundary that is not
periodic; the solution of a boundary value problem keeps the order ``acc``.
In the interior, the matrix is symmetric, and with periodic boundaries
entirely:

.. code:: python

    A = DivGrad(a, h=dx).matrix(x.shape)
    print(abs(A - A.T)[1:-1, 1:-1].max())  # 0.0

``DivGrad`` is an operator like ``Diff``: it has a ``matrix``, combines with
other operators and goes into ``PDE`` and ``TimeDependentPDE``. In more
dimensions, give one spacing per axis:

.. code:: python

    x = y = np.linspace(0, 1, 41)
    X, Y = np.meshgrid(x, y, indexing="ij")
    a = 1 + X * Y
    div_grad = DivGrad(a, h=(x[1] - x[0], y[1] - y[0]))

    u = np.sin(X) * np.cos(Y)
    f = Y * np.cos(X) * np.cos(Y) - X * np.sin(X) * np.sin(Y) - 2 * a * u

    bc = BoundaryConditions(u.shape)
    for side in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
        bc[side] = u[side]
    solution = PDE(div_grad, f, bc).solve()
    print(np.abs(solution - u).max())  # 2.4e-06

A non-uniform grid takes the coordinates instead of the spacings, one array
per axis: ``DivGrad(a, coords=[x])``. ``periodic`` and ``period`` work as for
``Diff``, for all axes or per axis.

Jumping Coefficients
--------------------

Where the coefficient jumps, between two materials, say, the way it is
carried to the midpoints matters. The default, ``average="arithmetic"``, is
the interpolation of order ``acc``, for ``acc=2`` the mean of the two
neighbors. ``average="harmonic"`` interpolates :math:`1/a` instead, as for
thermal resistances in series. An interpolation of order 4 or more
overshoots next to a jump: between the values 1, 1, 1, 100 it gives -5.2, a
negative conductivity. So where the interpolated value is not between half
the smaller and twice the larger of its two neighbors, as it is wherever the
grid resolves the coefficient, ``DivGrad`` takes the interpolation of order 2
instead. A positive coefficient is then positive at the midpoints for any
``acc``, and the matrix on a periodic uniform grid has no positive
eigenvalues. A boundary face of a cell-centered grid (``location="cells"``)
has one neighboring cell only; the value there is kept between half and
twice the value of that cell, or between zero and twice of it where the
coefficient falls towards the boundary, as the radius does on an axis.

A higher order does not pay at a jump, where the solution has a kink: in the
example below, ``acc=4`` and ``acc=6`` give errors of 0.029 and 0.031 with
the arithmetic mean, like ``acc=2``, and of 4.0e-03 and 6.1e-03 with the
harmonic mean, which is exact for ``acc=2``. With ``location="cells"`` and
``acc`` of 4 and above, a jump within a few cells of the boundary can
moreover give the matrix of a boundary value problem eigenvalues with a
positive real part, so ``acc=2`` is the choice for coefficients that jump.

For a coefficient that is constant on both sides of a jump at a midpoint,
the harmonic mean with ``acc=2`` gives the exact, piecewise linear solution
of :math:`(a u')' = 0`:

.. code:: python

    x = np.linspace(0, 1, 20)  # the jump at x = 0.5 lies at a midpoint
    a = np.where(x < 0.5, 1.0, 10.0)

    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 1
    q = 1 / 0.55  # the flux a u'
    exact = np.where(x < 0.5, q * x, q * 0.5 + q * (x - 0.5) / 10)

    for average in ("arithmetic", "harmonic"):
        div_grad = DivGrad(a, h=x[1] - x[0], average=average)
        u = PDE(div_grad, np.zeros_like(x), bc).solve()
        print(average, np.abs(u - exact).max())
    # arithmetic 0.031
    # harmonic 1.2e-15

If you know the coefficient at the midpoints, give it there directly, as a
list with one array per axis. Along a non-periodic axis there is one
midpoint less than grid points. In 1D, the mean of :math:`1/a` over each
cell, :math:`a_{i+1/2} = h / \int_{x_i}^{x_{i+1}} dx / a`, gives the exact
solution of :math:`(a u')' = 0` at the grid points, wherever the jumps are:

.. code:: python

    a_mid = np.where(x[:-1] + (x[1] - x[0]) / 2 < 0.5, 1.0, 10.0)
    div_grad = DivGrad([a_mid], h=x[1] - x[0])

:doc:`../gallery/layered_wall` compares the three ways for the heat flow
through a wall of brick and insulation.

Convection
----------

``Convection(v, h=...)`` is the convection of :math:`u` by a given velocity
:math:`\mathbf{v}`, in one of three forms:

- ``form="advective"`` (the default): :math:`\mathbf{v} \cdot \nabla u`;
- ``form="conservative"``: :math:`\nabla \cdot (\mathbf{v} u)`;
- ``form="skew"``: the mean of both.

For a divergence-free velocity, :math:`\nabla \cdot \mathbf{v} = 0`, the three
are the same operator, and the transport equation :math:`u_t + \mathbf{v}
\cdot \nabla u = 0` keeps both the total amount :math:`\int u` and the
energy :math:`\int u^2`. The discretizations differ, though. On a periodic
grid, the conservative form keeps :math:`\sum u` exactly, and the
skew-symmetric form keeps :math:`\sum u^2`: its matrix is antisymmetric. In
1D the velocity is a number or an array; in more dimensions, give one
component per axis:

.. code:: python

    from findiff import TimeDependentPDE

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    v = [np.sin(X) * np.cos(Y), -np.cos(X) * np.sin(Y)]  # divergence-free
    u0 = np.exp(-4 * ((X - np.pi) ** 2 + (Y - np.pi / 2) ** 2))
    t = np.linspace(0, 4, 401)

    for form in ("advective", "conservative", "skew"):
        convection = Convection(v, h=(h, h), form=form, periodic=True)
        u = TimeDependentPDE(-1 * convection, u0, None, t).solve(method="rk4")
        energy = (u**2).sum() / (u0**2).sum() - 1
        print(form, energy)
    # advective 1.0
    # conservative -0.24
    # skew -3.5e-09

On this coarse grid, the advective form doubles the energy, the
conservative form loses a quarter of it; with the skew-symmetric form only
the time stepping changes it. The derivatives are centered differences of
order ``acc``, which oscillate at steep fronts; for shocks, see
:doc:`upwind-and-weno`.

The accuracy order of both operators is fixed when they are created; to
change it, create a new operator with ``acc``.
:doc:`../theory/staggered-grids` explains why the conservative and the
skew-symmetric forms keep what they keep.
