======================
The Mehrstellen Scheme
======================

The usual way to get a more accurate Laplacian is a higher accuracy order,
``Laplacian(h=..., acc=4)``, whose stencil reaches two points in each
direction. The *Mehrstellen* scheme of Collatz gets fourth order for the
Poisson equation :math:`\nabla^2 u = f` with a stencil that only reaches the
nearest neighbors, including the diagonal ones. It is more accurate than the
wide stencil, needs no special formulas near the boundary, and its matrix
has the same number of entries.

.. code:: python

    import numpy as np
    from findiff import BoundaryConditions, Laplacian, MehrstellenLaplacian, PDE

Solving the Poisson Equation
----------------------------

The trick is that the right-hand side is weighted as well: the discrete
equation is :math:`L u = R f`, where *L* is the 9-point stencil (in 2D) and
*R* averages *f* with its neighbors. ``MehrstellenLaplacian`` is the
operator *L*; its method ``rhs`` applies *R*:

.. code:: python

    n = 41
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.exp(X) * np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    f = np.exp(X) * np.sin(2 * np.pi * Y) * (
        (1 - 5 * np.pi**2) * np.sin(np.pi * X) + 2 * np.pi * np.cos(np.pi * X)
    )

    bc = BoundaryConditions((n, n))
    for edge in (0, -1):
        bc[edge, :] = exact[edge, :]
        bc[:, edge] = exact[:, edge]

    L = MehrstellenLaplacian(h=[h, h])
    u = PDE(L, L.rhs(f), bc).solve()
    print(np.abs(u - exact).max())  # 1.9e-06

The same problem with the standard Laplacians:

==========================================  =========  ==================
operator                                    error      entries per row
==========================================  =========  ==================
``Laplacian(h=[h, h])``                     2.9e-03    5
``Laplacian(h=[h, h], acc=4)``              3.9e-05    9
``MehrstellenLaplacian(h=[h, h])``          1.9e-06    9
==========================================  =========  ==================

The stencil of *L* in 2D, for equal spacings, and that of *R*:

.. math::

    L = \frac{1}{6h^2}
    \begin{bmatrix} 1 & 4 & 1 \\ 4 & -20 & 4 \\ 1 & 4 & 1 \end{bmatrix},
    \qquad
    R = \frac{1}{12}
    \begin{bmatrix} 0 & 1 & 0 \\ 1 & 8 & 1 \\ 0 & 1 & 0 \end{bmatrix}.

The right-hand side *f* must be known on the whole grid, boundary included,
because *R* uses the neighbors of the points next to the boundary.
``MehrstellenLaplacian`` works in any number of dimensions (19 points in 3D)
and with different spacings along the axes. In 1D it is Numerov's method
for :math:`u'' = f`.

Other Equations
---------------

For the Helmholtz equation :math:`\nabla^2 u + k^2 u = f`, apply *R* to the
term :math:`k^2 u` as well; the operator *R* is ``L.rhs_operator``:

.. code:: python

    pde = PDE(L + k**2 * L.rhs_operator, L.rhs(f), bc)

The same goes for any term with a constant factor times *u*, and for
eigenvalue problems: :math:`\nabla^2 u = \lambda u` becomes the generalized
eigenvalue problem :math:`L u = \lambda R u`. For the lowest eigenvalue
:math:`-2\pi^2` of the unit square:

.. code:: python

    zero = BoundaryConditions((n, n))
    for edge in (0, -1):
        zero[edge, :] = 0
        zero[:, edge] = 0

    values, modes = L.eigs((n, n), k=1, sigma=-20, bc=zero, M=L.rhs_operator)
    print(values.real + 2 * np.pi**2)  # [-2.1e-06]; 1.0e-02 with Laplacian(h=[h, h])

The scheme is of fourth order with Dirichlet and periodic boundary
conditions (``periodic=True``, or a list with one entry per axis). Where a
boundary condition contains a derivative, the order drops to two near that
boundary, and it only works for the Laplacian with constant coefficients.

The gallery example :doc:`../gallery/mehrstellen` compares the
convergence of the three Laplacians, and the theory is on the page
:doc:`../theory/filters-and-mehrstellen`.
