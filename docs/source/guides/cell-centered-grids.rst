===================
Cell-Centered Grids
===================

.. versionadded:: 0.17.0

On a cell-centered grid, the domain is divided into cells, and the values
live at the centers of the cells: the average temperature of a control
volume, the density of a cell in a finite volume code. The boundary of the
domain runs along the faces of the outer cells, half a cell away from the
nearest values, so there is no value *on* the boundary that a condition
could replace. Instead, the conditions are imposed through **ghost cells**
beyond the faces.

.. code:: python

    import numpy as np
    from findiff import PDE, CellBoundaryConditions, Diff, DivGrad, Laplacian

Values in Cells
---------------

With :math:`n` cells of width :math:`h` on :math:`[0, 1]`, the centers are
at :math:`(i + \tfrac12) h`. The derivatives are the usual ones; give the
width of the cells as the spacing:

.. code:: python

    n = 40
    h = 1 / n
    x = (np.arange(n) + 0.5) * h  # the cell centers

    d2_dx2 = Diff(0, h) ** 2

On non-uniform cells, give the coordinates of the :math:`n + 1` faces and
``location="cells"``; the derivative is then taken at the centers of the
cells, the midpoints of the faces:

.. code:: python

    t = np.linspace(0, 1, n + 1)
    faces = t + 0.2 * np.sin(np.pi * t) / np.pi  # finer cells at the ends
    centers = (faces[:-1] + faces[1:]) / 2

    d_dx = Diff(0, faces, location="cells")
    np.abs(d_dx(np.sin(centers)) - np.cos(centers)).max()  # 3.0e-04

On a periodic axis, give the :math:`n` faces of one period and ``period``.


Conditions on the Faces
-----------------------

A :class:`~findiff.CellBoundaryConditions` object for the number of cells
collects conditions on the faces of the domain: ``dirichlet(axis, side,
value)`` fixes the value on a face, ``neumann(axis, side, value)`` the
derivative along ``axis`` there. ``side`` is 0 for the face at the lower
end of the axis and -1 for the one at the upper end. The value is a number
or an array with one value per cell along the face. Use it with
:class:`~findiff.PDE` like :class:`~findiff.BoundaryConditions`:

.. code:: python

    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 1.0)  # u(0) = 1 on the left face
    bc.neumann(0, -1, 0.0)   # u'(1) = 0 on the right face

    u = PDE(Diff(0, h) ** 2, -np.ones(n), bc).solve()
    exact = 1 + x - x**2 / 2
    np.abs(u - exact).max()  # 7.8e-05

The equation holds in every cell; no equation is replaced. For each
condition, the values in the ghost cells beyond the face are extrapolated
from the values in the nearest cells and the condition, with a polynomial of
a degree that keeps the accuracy order of the operator: with ``acc=2``, the
classical :math:`u_{-1} = 2g - u_0` for a value :math:`g` on the face and
:math:`u_{-1} = u_0 - h g` for a derivative. The ghost values are then
eliminated from the equations, so the matrix has one row and one column per
cell. Higher accuracy orders take more ghost cells and keep their order:

.. code:: python

    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.exp(X) * np.sin(2 * Y)

    bc = CellBoundaryConditions((n, n))
    bc.dirichlet(0, 0, np.sin(2 * x))          # one value per cell along the face
    bc.neumann(0, -1, np.e * np.sin(2 * x))
    bc.neumann(1, 0, 2 * np.exp(x))
    bc.dirichlet(1, -1, np.exp(x) * np.sin(2))

    for acc in (2, 4):
        L = Laplacian(h=[h, h], acc=acc)
        u = PDE(L, -3 * exact, bc).solve()
        print(acc, np.abs(u - exact).max())  # 2: 7.4e-04, 4: 8.5e-07

With Neumann conditions on all faces, the solution is determined up to a
constant only; ``pin=(index, value)`` fixes the value in one cell (see
:doc:`solving-pdes`). Iterative solvers work as with
:class:`~findiff.BoundaryConditions`; the FFT and multigrid solvers, which
are built for grids of nodes, do not take cell conditions, and neither do
``TimeDependentPDE`` and ``NonlinearPDE`` yet.


Finite Volumes
--------------

For diffusion with a variable coefficient, :class:`~findiff.DivGrad` with
``location="cells"`` takes the flux :math:`a\,\partial_k u` on the faces
and its divergence in the cells, the finite volume method. With the
harmonic average of the coefficient, a coefficient that jumps at a face is
treated exactly in 1D:

.. code:: python

    n = 10
    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    a = np.where(x < 0.5, 1.0, 10.0)  # a jump at the face x = 0.5

    bc = CellBoundaryConditions(n)
    bc.dirichlet(0, 0, 0.0)
    bc.dirichlet(0, -1, 1.0)
    L = DivGrad(a, h=h, location="cells", average="harmonic")
    u = PDE(L, np.zeros(n), bc).solve()  # piecewise linear, exact

The flux through each inner face enters the two cells next to it with
opposite signs, and the flux through a boundary face comes from the
condition there. So the divergence summed over all cells is the flux through
the boundary, up to rounding errors: what the sources put into the domain
leaves it through the faces. This holds for ``acc=2``. With higher orders,
the values in the cells are values at their centers and not means over the
cells, and their sum is the integral of the divergence only up to the order
:math:`h^2` of the midpoint rule: the inner fluxes still cancel, but the sum
differs from the flux through the boundary by that much (by 5.6e-04 for
:math:`a = 1 + x^2`, :math:`u = \sin 2x` on 20 cells with ``acc=4``, and by a
quarter of that on 40 cells). ``bc.apply(operator, u)`` applies an operator
with the conditions, and ``bc.matrix(operator)`` returns it as ``A`` and
``b`` with ``A @ u.ravel() + b``, for your own time stepping:

.. code:: python

    A, b = bc.matrix(L)
    A.shape  # (10, 10)

``Diff(..., location="cells")`` and ``DivGrad(..., location="cells")`` take
the faces as coordinates on non-uniform grids. Mixed derivatives work as long
as they do not reach the corner beyond two faces with conditions (a periodic
axis has no faces). Eigenvalue problems take cell conditions as well, with
homogeneous values: ``L.eigsh(shape, bc=bc)``.

The gallery example :doc:`../gallery/finite_volume` computes heat conduction
through two materials this way, and :doc:`../theory/cell-centered-grids`
explains the ghost cells and their accuracy.
