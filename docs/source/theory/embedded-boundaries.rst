===================
Embedded Boundaries
===================

A rectangular grid fits a rectangle. For a domain with a curved boundary,
there are two ways: a grid that follows the boundary (see
:doc:`curvilinear-grids`), or the rectangular grid with the domain cut out
of it, an *embedded boundary*. This page explains the second way, the
method of Shortley and Weller, which ``EmbeddedDomain`` implements.

The Domain and Its Boundary
---------------------------

The domain :math:`\Omega` is given by a level set function :math:`\phi`:
negative inside, positive outside, zero on the boundary. Its unknowns are
the values at the grid points inside. Most of them have all their
neighbors inside, and there the usual central differences apply. The grid
points next to the boundary have a neighbor outside, where the solution is
not defined.

The simplest remedy is to give the grid points outside the value of the
boundary condition at some point of the boundary nearby. The boundary of the
discrete problem is then a staircase of grid points, off by up to a grid
spacing :math:`h` from the true boundary. The solution is shifted by about
:math:`h |\nabla u|`: the method is of first order, whatever the order of
the stencils inside.

The Shortley-Weller Formula
---------------------------

Shortley and Weller use the point where the grid line crosses the boundary
instead. Let a grid point :math:`x_i` have its neighbors along an axis at
the distances :math:`\theta_- h` and :math:`\theta_+ h`, with
:math:`0 < \theta_\pm \le 1`: a neighbor is the next grid point
(:math:`\theta = 1`) or the crossing with the boundary, where the boundary
value :math:`g` is known. The parabola through the three points gives

.. math::
    :label: shortley-weller

    u''(x_i) \approx \frac{2}{h^2} \left(
    \frac{u_-}{\theta_-(\theta_- + \theta_+)}
    + \frac{u_+}{\theta_+(\theta_- + \theta_+)}
    - \frac{u_i}{\theta_- \theta_+} \right),

the formula for second derivatives on non-uniform grids (see
:doc:`non-uniform-grids`) with the three points :math:`x_i - \theta_- h`,
:math:`x_i` and :math:`x_i + \theta_+ h`. For :math:`\theta_\pm = 1` it is
the usual central difference. The Laplacian is the sum of
:eq:`shortley-weller` over the axes; first derivatives come from the
parabola in the same way.

The crossings are the zeros of :math:`\phi` along the grid lines. If
:math:`\phi` is a function, *findiff* finds them by bisection, to machine
precision. If :math:`\phi` is only known at the grid points, it interpolates
linearly between the two values, which moves the crossing by
:math:`O(h^2)` for smooth :math:`\phi` and keeps the second order.

Local and Global Error
----------------------

Taylor expansion of :eq:`shortley-weller` gives

.. math::

    u'' + \frac{(\theta_+ - \theta_-) h}{3} u''' + O(h^2).

At the grid points next to the boundary, where :math:`\theta_+ \ne
\theta_-`, the truncation error is of first order only. Yet the solution is
of second order. On the unit disk, with :math:`u = e^x \sin 2y + x y^2`,
the largest truncation errors :math:`\tau`, at the grid points next to the
boundary and elsewhere, and the largest error of the solution are:

.. list-table::
    :header-rows: 1

    * - :math:`h`
      - :math:`\tau` at the boundary
      - :math:`\tau` elsewhere
      - error of :math:`u`
    * - 0.1
      - :math:`2.6 \cdot 10^{-1}`
      - :math:`2.4 \cdot 10^{-2}`
      - :math:`1.2 \cdot 10^{-3}`
    * - 0.05
      - :math:`2.0 \cdot 10^{-1}`
      - :math:`6.9 \cdot 10^{-3}`
      - :math:`2.9 \cdot 10^{-4}`
    * - 0.025
      - :math:`8.7 \cdot 10^{-2}`
      - :math:`1.8 \cdot 10^{-3}`
      - :math:`7.4 \cdot 10^{-5}`
    * - 0.0125
      - :math:`3.1 \cdot 10^{-2}`
      - :math:`4.5 \cdot 10^{-4}`
      - :math:`1.9 \cdot 10^{-5}`

The reason is the structure of the matrix. In the equation of a grid
point next to the boundary, the boundary value is known and moves to the
right-hand side, and the diagonal of the row is larger than the sum of its
other entries by the weight of the boundary value, which is at least
:math:`1/h^2` because :math:`\theta \le 1`. The error :math:`e` of the
solution solves the discrete equation with the truncation error
:math:`\tau` as its right-hand side. Where the row is diagonally dominant by
:math:`1/h^2`, a truncation error :math:`\tau` causes an error of at most
about :math:`h^2 \tau`, that is :math:`O(h^3)` for :math:`\tau = O(h)`.
In the interior, the truncation error is :math:`O(h^2)`, and the discrete
maximum principle bounds its effect by :math:`O(h^2)`: the matrix of
:math:`-\nabla^2` is an M-matrix, with a positive diagonal and no positive
entries elsewhere, like on a rectangle. Bramble and Hubbard turned this
argument into a proof of second order convergence.

A computation that shows the same with *findiff*:

.. code:: python

    import numpy as np
    from findiff import EmbeddedDomain

    def exact(X, Y):
        return np.exp(X) * np.sin(2 * Y) + X * Y**2

    for n in (49, 97):
        x = y = np.linspace(-1.2, 1.2, n)
        X, Y = np.meshgrid(x, y, indexing="ij")
        domain = EmbeddedDomain([x, y], lambda X, Y: X**2 + Y**2 - 1, boundary=exact)
        source = -3 * np.exp(X) * np.sin(2 * Y) + 2 * X
        u = domain.solve(domain.laplacian(), source)
        print(np.nanmax(np.abs(u - exact(X, Y))))

The errors are :math:`2.9 \cdot 10^{-4}` and :math:`7.4 \cdot 10^{-5}`, a
quarter for half the spacing.

Points Close to the Boundary
----------------------------

When a grid point lies very close to the boundary, :math:`\theta` is small
and the coefficients in :eq:`shortley-weller` are large, like
:math:`1/(\theta h^2)`. The solution is still accurate, because the
equation of the point then says little more than that its value is the
boundary value nearby. But the matrix gets badly conditioned, and for a
point that lies on the boundary up to roundoff, the coefficients reach
:math:`10^{16}/h^2`. *findiff* therefore counts a grid point closer to the
boundary than :math:`10^{-6} h` as a point on the boundary: its value is the
boundary value at the grid point, and its neighbors use it like a crossing.
This moves the boundary by at most :math:`10^{-6} h`.

The large coefficients for small :math:`\theta` also make the matrix
*stiff*: its largest eigenvalues are of the order of :math:`1/(\theta h^2)`
instead of :math:`1/h^2`. For time-dependent problems, explicit methods
need time steps of the order of :math:`\theta h^2`, and Crank-Nicolson does
not damp the corresponding modes; backward Euler is the safe choice (see
:doc:`time-dependent`).

Eigenvalues
-----------

The matrix of :eq:`shortley-weller` is not symmetric near the boundary,
because the weights of the left and the right neighbor differ. Its
eigenvalues are real for the Laplacian in practice, and the lowest ones
converge with the second order, but they must be computed with a solver
for non-symmetric matrices (``eigs``, not ``eigsh``). Symmetric variants
exist, such as the method of Gibou, Fedkiw, Cheng and Kang, with a larger
truncation error at the boundary, but still of second order for the
solution.

The gallery example :doc:`../gallery/embedded_boundary` compares the
staircase with Shortley-Weller, and :doc:`../gallery/drum` computes the
vibrations of a round drum.
