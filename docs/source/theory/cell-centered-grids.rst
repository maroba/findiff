===================
Cell-Centered Grids
===================

.. versionadded:: 0.17.0

On a cell-centered grid, the unknowns live at the centers of cells, and the
boundary of the domain runs along the faces of the outer cells. This page
explains how *findiff* imposes conditions on these faces with ghost cells,
why the order of the solution is higher than the truncation error at the
boundary suggests, and why the finite volume form conserves exactly. For
the usage, see :doc:`../guides/cell-centered-grids`.


Cells and Faces
---------------

Along an axis with faces :math:`x_{-1/2} < x_{1/2} < \cdots < x_{n-1/2}`,
cell :math:`i` lies between :math:`x_{i-1/2}` and :math:`x_{i+1/2}`, and its
value belongs to the center :math:`x_i`. Inside, the derivatives are the
finite differences of :doc:`finite-differences` on the centers. In a finite
volume method the unknowns are cell averages rather than point values; both
differ by :math:`\tfrac{h^2}{24} u''`, which does not matter for order 2 but
does for order 4, where *findiff* treats the values as point values.

A value or a derivative given on the face :math:`x_{-1/2}` is half a cell away
from the nearest unknown. There is no grid point whose equation a condition
could replace, as on a grid of nodes (:doc:`boundary-value-problems`).


Ghost Cells
-----------

Instead, the grid is extended by ghost cells :math:`x_{-1}, x_{-2}, \ldots`
beyond the face, mirrored at it, and the centered stencils are used in every
cell. The values in the ghost cells come from the polynomial :math:`p` of
degree :math:`m` through the values of the :math:`m` nearest cells that also
satisfies the condition on the face, :math:`p(x_{-1/2}) = g` or
:math:`p'(x_{-1/2}) = g`:

.. math::

    u_{-k} = p(x_{-k}) = \sum_{j=0}^{m-1} w_{kj}\, u_j + w_k\, g .

Each ghost value is a linear function of the unknowns and the boundary value,
so the ghost cells are eliminated: the operator on the extended grid becomes
a matrix with one row and one column per cell, :math:`A`, and a vector from
the boundary values, :math:`b`. For order 2 and :math:`m = 1`, these are
the classical formulas

.. math::

    u_{-1} = 2g - u_0 \quad \text{(value)}, \qquad
    u_{-1} = u_0 - h\, g \quad \text{(derivative)},

the mean of :math:`u_{-1}` and :math:`u_0` equal to the value, and their
centered difference equal to the derivative. Both keep the matrix of the
second derivative symmetric.


Accuracy at the Boundary
------------------------

The extrapolation has an error of order :math:`h^{m+1}`, and the second
derivative divides it by :math:`h^2`. For :math:`m = 1` and a value on the
face, the truncation error in the first cell does not even vanish:

.. math::

    \frac{u_{-1} - 2 u_0 + u_1}{h^2} - u''(x_0) = -\tfrac14\, u''(x_{-1/2}) + O(h).

Still, the solution is of second order. The error of the solution is the
truncation error weighted with the discrete Green's function, :math:`e_i =
\sum_j G_{ij}\, \tau_j\, h`, and with a value given on the face, the Green's
function vanishes there: in the first cell, half a cell from the face,
:math:`G_{i0} = O(h)`. The truncation error of order 1 in that cell thus
contributes :math:`O(h \cdot 1 \cdot h) = O(h^2)` to the solution, as much as
the interior with its truncation error of order :math:`h^2`. This
*supraconvergence* (Manteuffel and White, 1986) is easy to watch:

.. code:: python

    import numpy as np
    from findiff import PDE, CellBoundaryConditions, Diff

    for n in (20, 40, 80):
        h = 1 / n
        x = (np.arange(n) + 0.5) * h
        bc = CellBoundaryConditions(n)
        bc.dirichlet(0, 0, 1.0)
        bc.dirichlet(0, -1, np.e)
        u = np.exp(x)
        truncation = bc.apply(Diff(0, h) ** 2, u) - u
        solution = PDE(Diff(0, h) ** 2, u, bc).solve()
        print(n, truncation[0], np.abs(solution - u).max())
    # 20 -0.2498 8.3e-04
    # 40 -0.2500 2.1e-04
    # 80 -0.2500 5.3e-05

With a derivative given on the face, the Green's function does not vanish
there, :math:`G_{i0} = O(1)`, and a truncation error of order :math:`h^q`
in the boundary cells contributes :math:`O(h^{q+1})`: one order is lost
instead of two. For order 2, the linear ghost value is the centered
difference on the face, whose truncation error is of order :math:`h` in the
first cell, and the solution is of order 2.

For accuracy order :math:`p`, *findiff* takes :math:`m = p - 1` for values,
and :math:`m = p` for derivatives from :math:`p = 4` on, which gives
truncation errors of order :math:`h^{p-2}` and :math:`h^{p-1}` in the
boundary cells and the order :math:`p` for the solution; the second
derivative of order 4 has two ghost cells on each side. On non-uniform
cells, the ghost cells are the mirror images of the boundary cells, and the
polynomials are taken in the physical coordinates.


Conservation
------------

In the finite volume form :math:`\nabla \cdot (a \nabla u)`, the flux
:math:`F_{i+1/2} = a_{i+1/2} (u_{i+1} - u_i) / h` is computed once for each
face, and its divergence in cell :math:`i` is :math:`(F_{i+1/2} -
F_{i-1/2}) / h`. Summed over the cells, the inner fluxes cancel in pairs:

.. math::

    h \sum_{i=0}^{n-1} \frac{F_{i+1/2} - F_{i-1/2}}{h} = F_{n-1/2} - F_{-1/2},

which is the flux through the boundary. With the ghost values, the flux
through a face with a derivative :math:`g` is exactly :math:`a\, g`, and
through a face with a value :math:`g` it is :math:`a\,(u_0 - g)/(h/2)`, the
one-sided difference over half a cell. So the discrete equation balances
the sources in the domain and the fluxes through its faces up to rounding
errors, as the continuous one does by the divergence theorem, and in several
dimensions face by face. On a grid of nodes, a condition replaces the
equation in a boundary point, and the balance holds only up to the
truncation error. This is why finite volume codes, from heat conduction to
the Euler equations, work with cells (Patankar, 1980; LeVeque, 2002).

This balance is that of the second order scheme. With ``acc=4`` and above,
the divergence in a cell is a combination of the fluxes through several
faces, :math:`(F_{i-3/2} - 27 F_{i-1/2} + 27 F_{i+1/2} - F_{i+3/2}) / (24
h)` for order 4. The sum over the cells still telescopes, to the difference
of :math:`(-F_{j-1} + 26 F_j - F_{j+1}) / 24` at the two boundary faces
:math:`j`, which involves the fluxes at the neighboring faces and differs
from the flux :math:`F_j` through the boundary by the order :math:`h^2`. No
scheme can avoid this: values of the divergence at the cell centers that are
accurate to more than second order add up to the midpoint rule for its
integral, which differs from the integral, the flux through the boundary,
by :math:`h^2 (F''(b) - F''(a)) / 24`. Exact balance with higher order needs
the means over the cells as unknowns instead of the values at the centers.

With a coefficient that jumps at a face, the harmonic average
:math:`a_{i+1/2} = 2 a_i a_{i+1} / (a_i + a_{i+1})` gives the flux of the
exact, piecewise linear solution in 1D, since the resistances :math:`h /
(2a)` of the two half cells add up.


Corners
-------

A mixed derivative :math:`\partial_x \partial_y` in the cell at a corner
needs the value in the ghost cell beyond both faces. The conditions on the
two faces do not determine it, so *findiff* refuses such operators where
both faces have conditions; along a periodic axis there are no faces, and
mixed derivatives work.
