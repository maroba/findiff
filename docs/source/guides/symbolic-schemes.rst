================
Symbolic Schemes
================

*findiff* can write finite difference schemes as *SymPy* expressions. That
helps when you derive an iteration scheme of your own, check a scheme from
a paper, or generate code for another language.

As an example, this page derives the Jacobi iteration for the Poisson
equation in two dimensions,

.. math::

    \nabla^2 u = \rho


A Mesh and Its Functions
========================

A ``SymbolicMesh`` has named coordinates and a symbol for the grid spacing
along each of them. Functions on the mesh are symbols with indices:

.. code:: python

    from sympy import Eq, solve, symbols

    from findiff import SymbolicDiff, SymbolicMesh

    mesh = SymbolicMesh("x, y")
    dx, dy = mesh.spacing  # the symbols \Delta x and \Delta y
    u = mesh.create_symbol("u")
    rho = mesh.create_symbol(r"\rho")

    m, n = symbols("m, n")
    u[m, n]  # the value of u at the grid point (m, n)


Derivatives
===========

``SymbolicDiff`` is a derivative of a given degree along one axis. It is
evaluated at a grid point, given by its indices, with the grid points that
you choose as offsets from it:

.. code:: python

    d2_dx2 = SymbolicDiff(mesh, axis=0, degree=2)
    d2_dy2 = SymbolicDiff(mesh, axis=1, degree=2)

    laplacian = d2_dx2(u, at=(m, n), offsets=(-1, 0, 1)) + d2_dy2(
        u, at=(m, n), offsets=(-1, 0, 1)
    )

The result is the usual five point formula:

.. math::

    \frac{u_{m,n+1} + u_{m,n-1} - 2 u_{m,n}}{\Delta y^2}
    + \frac{u_{m+1,n} + u_{m-1,n} - 2 u_{m,n}}{\Delta x^2}

Other offsets give other schemes. One-sided offsets serve at the boundary,
for example at the first grid point along :math:`x`:

.. code:: python

    d2_dx2(u, at=(0, n), offsets=(0, 1, 2, 3))
    # (2*u[0, n] - 5*u[1, n] + 4*u[2, n] - u[3, n])/\Delta x**2


Deriving the Iteration Scheme
=============================

The discretized equation is an ordinary *SymPy* equation. Solved for
:math:`u_{m,n}`, it says how to update a grid point from its neighbors,
which is the Jacobi iteration:

.. code:: python

    equation = Eq(laplacian, rho[m, n])
    update = solve(equation, u[m, n])[0]

    h = symbols("h")
    update.subs({dx: h, dy: h}).simplify()

For equal grid spacings :math:`h` along both axes:

.. math::

    u_{m,n} = \frac{1}{4}\left(u_{m+1,n} + u_{m-1,n} + u_{m,n+1} + u_{m,n-1}\right)
              - \frac{h^2}{4}\rho_{m,n}

The API reference of :doc:`../api/symbolic` has all options.
