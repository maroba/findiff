==========================
Boundaries and Periodicity
==========================

In the interior of a grid, *findiff* uses centered stencils. Near the
boundary there are not enough points on one side, and something else is
needed. This page explains the choices, their accuracy and their stability.

.. code:: python

    import numpy as np
    from findiff import Diff


One-Sided Stencils
------------------

By default, the points too close to the boundary for a centered stencil get
one-sided stencils of the same accuracy order. For the second derivative
with ``acc=2``, the first point uses the forward stencil with the offsets
:math:`0, 1, 2, 3`, and the last point the mirrored backward stencil. So the
accuracy order holds at every point, and the result has the full order
everywhere.

The price is a larger error near the boundary. As shown in
:doc:`finite-differences`, the error constants of one-sided stencils are much
larger than those of centered ones: 11 times for the second derivative with
``acc=2``, 363 times with ``acc=6``. On a given grid, the error is therefore
largest at the boundary, where it often decides the overall error.
:doc:`../gallery/error_along_grid` shows the error along a grid.


Stability
---------

For a single derivative, accuracy is all that counts. In differential
equations that are integrated in time, the boundary stencils have a second
effect: they change the *eigenvalues* of the operator, and these decide
whether the solution stays bounded.

The second derivative with ``acc=2`` and Dirichlet conditions has a symmetric
matrix, and its eigenvalues are known exactly. On the interior points of a
grid with spacing :math:`h` on :math:`[0, 1]`, they are

.. math::

    \lambda_m = -\frac{4}{h^2} \sin^2\!\left(\frac{m \pi h}{2}\right)
    \approx -(m\pi)^2, \qquad m = 1, 2, \ldots

all real and negative, as for the exact second derivative. The diffusion
equation :math:`u_t = u_{xx}` lets every mode decay, as it should.

.. code:: python

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]

    matrix = (Diff(0, h) ** 2).matrix(x.shape).toarray()[1:-1, 1:-1]
    eigenvalues = np.linalg.eigvals(matrix)
    np.sort(eigenvalues.real)[-3:]     # -88.76, -39.47, -9.87

One-sided stencils of higher order make the matrix non-symmetric, and its
eigenvalues can leave the negative real axis:

.. list-table:: Eigenvalues of the second derivative on 101 points, with Dirichlet conditions
    :header-rows: 1

    * - acc
      - one-sided stencils (default)
      - ``boundary="centered"``
    * - 2
      - real, negative
      - real, negative
    * - 4
      - complex, negative real parts
      - real, negative
    * - 6
      - 4 with positive real part
      - real, negative
    * - 8
      - 4 with positive real part
      - real, negative

An eigenvalue with positive real part is a mode that grows exponentially, so
the diffusion equation becomes unstable from ``acc=6`` on, whatever the time
step. Complex eigenvalues are harmless for diffusion, but for the wave
equation :math:`u_{tt} = u_{xx}` they mean growing oscillations, so it
becomes unstable from ``acc=4`` on. :doc:`../gallery/boundary_stability`
shows the eigenvalues in the complex plane.

**Centered boundary closure.** With ``Diff(..., boundary="centered")``,
points near the boundary use the widest *centered* stencil that fits into
the grid instead: the second point a three-point stencil, the third a
five-point stencil, and so on. Only the boundary points themselves, where no
centered stencil fits, keep a one-sided stencil; with Dirichlet conditions,
their rows are replaced by the conditions anyway. The accuracy order drops to
2 next to the boundary, but the spectrum stays real and negative for any
``acc``. *findiff* checks this before it integrates in time: if a second
derivative has eigenvalues that make the problem unstable, it warns and
recommends ``boundary="centered"``; see :doc:`time-dependent`.

**Symmetry.** Only symmetric matrices can be passed to ``eigsh``, the
efficient eigenvalue solver for symmetric problems. The second derivative
with ``acc=2`` and Dirichlet conditions is symmetric; one-sided stencils of
higher order and non-uniform grids are not, and ``eigsh`` raises a
``ValueError`` then. Use ``eigs`` or ``acc=2`` in that case; see
:doc:`boundary-value-problems`.


Periodic Axes
-------------

On a periodic axis, the last grid point is the neighbor of the first, so
every point has neighbors on both sides and gets the centered stencil. The
matrix is *circulant*: each row is the row above, shifted by one position,
with the entries wrapping around.

.. code:: python

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    matrix = Diff(0, x[1] - x[0], periodic=True).matrix(x.shape).toarray()
    all(np.allclose(np.roll(matrix[0], i), matrix[i]) for i in range(64))   # True

The eigenvectors of a circulant matrix are the discrete Fourier modes
:math:`e^{i k x_j}`, and the eigenvalues follow from the weights of the
stencil in closed form. They are the *modified wavenumbers* of
:doc:`fourier-analysis`. With centered stencils, the eigenvalues of the
second derivative are real and negative and those of the first derivative
purely imaginary, for every accuracy order, so periodic problems have none of
the stability problems above.
