===============
Staggered Grids
===============

On a staggered grid, a derivative is taken halfway between the points where
the function is known. This page derives the formulas, shows why they are
more accurate than formulas on the grid points, and explains the properties
that make staggered grids the standard for flow and Maxwell solvers. The
:doc:`guide <../guides/staggered-grids>` shows how to use them.

.. code:: python

    import math

    import numpy as np
    from findiff import Diff, coefficients

Formulas at Midpoints
---------------------

The derivation of :doc:`finite-differences` works for any offsets, not only
for integers. For the first derivative at a midpoint, the offsets of the
neighboring grid points are :math:`\pm\tfrac12, \pm\tfrac32, \dots` in units
of the spacing :math:`h`, and ``coefficients`` accepts them:

.. code:: python

    for offsets in ([-0.5, 0.5], [-1.5, -0.5, 0.5, 1.5]):
        print(coefficients(1, offsets=offsets))
    # weights -1, 1 (order 2) and 1/24, -27/24, 27/24, -1/24 (order 4)

The two-point formula :math:`(f_{i+1} - f_i)/h`, of first order at
:math:`x_i`, is of second order at :math:`x_{i+1/2}`. The reason is the
symmetry: the weights of a stencil that is symmetric about the point of the
derivative are antisymmetric for odd and symmetric for even derivatives, and
every second term of the Taylor series cancels. A stencil with :math:`n`
points for the derivative of order :math:`d` reaches the order :math:`n - d`,
or :math:`n - d + 1` if :math:`n - d` is odd. On the grid points, symmetric
stencils have an odd number of points; at midpoints, an even number. So the
first derivative of order :math:`p` takes :math:`p` points at a midpoint and
:math:`p + 1` on a grid point, and the second derivative takes
:math:`p + 2` points at a midpoint and :math:`p + 1` on a grid point.

*findiff* uses these symmetric stencils where they fit into the grid, and
stencils with :math:`p + d` points near a boundary, as for the derivatives on
the grid points. On non-uniform grids it checks every stencil for symmetry;
the two-point stencil at the midpoint between two grid points is always
symmetric.

The Error Constant
------------------

Staggered formulas are not only shorter; their errors are smaller. The
leading error term of a formula of order :math:`p` for the first derivative
is :math:`C h^p f^{(p+1)}` with :math:`C = \sum_j c_j\, o_j^{p+1}/(p+1)!` (see
:doc:`finite-differences`):

.. code:: python

    def error_constant(stencil, order):
        moments = sum(
            c * o ** (order + 1)
            for c, o in zip(stencil["coefficients"], stencil["offsets"])
        )
        return moments / math.factorial(order + 1)

    for acc, offsets in ((2, [-0.5, 0.5]), (4, [-1.5, -0.5, 0.5, 1.5])):
        on_points = error_constant(coefficients(1, acc=acc)["center"], acc)
        at_midpoint = error_constant(coefficients(1, offsets=offsets), acc)
        print(acc, on_points, at_midpoint, on_points / at_midpoint)
    # 2: 1/6 and 1/24, a factor 4; 4: -1/30 and -3/640, a factor 7.1

For the sixth order the factor is 10.2: the staggered formula is as accurate
as the formula on the grid points on a grid that is coarser by
:math:`4^{1/2} = 2`, :math:`7.1^{1/4} = 1.6` and :math:`10.2^{1/6} = 1.5`.
The reason is that the points of the staggered stencil are closer to the
point of the derivative: half a spacing instead of a whole one for the
nearest neighbors.

Fourier analysis tells the same (see :doc:`fourier-analysis`). The modified
wavenumber of the second order formula at midpoints is
:math:`k'h = 2\sin(kh/2)`, instead of :math:`\sin(kh)` on the grid points.
For the shortest wave on the grid, :math:`kh = \pi`, it is 2 instead of 0:
the staggered derivative sees the zigzag of the grid, the centered derivative
on the grid points does not.

Odd-Even Decoupling
-------------------

The zigzag :math:`f_i = (-1)^i` is a problem on the grid points. Its centered
first derivative vanishes, so the gradient of a zigzag pressure is zero, and
the second derivative obtained by applying the first derivative twice, a
five-point stencil with weights :math:`(1, 0, -2, 0, 1)/4h^2`, couples only
every other point. The even and the odd points form two independent grids,
and solutions develop zigzag noise that the operator cannot see. On a
staggered grid, the derivative to the midpoints and back gives the
three-point stencil :math:`(1, -2, 1)/h^2`, which couples neighbors:

.. code:: python

    n = 16
    h = 2 * np.pi / n
    zigzag = (-1.0) ** np.arange(n)
    d = Diff(0, h, periodic=True)
    print(np.abs(d(d(zigzag))).max())  # 0: the zigzag is invisible
    laplace = Diff(0, h, periodic=True, to="nodes") * Diff(
        0, h, periodic=True, to="midpoints"
    )
    print(laplace(zigzag)[:2] * h**2)  # -4, 4: it is not

The null space of the staggered Laplacian on a periodic grid holds only the
constants; that of the collocated one also holds the zigzag (in two
dimensions, three checkerboard patterns more).

Integration by Parts
--------------------

For periodic functions, :math:`\int f' g \, dx = -\int f g' \, dx`. The
staggered derivatives keep this rule exactly: on a periodic grid, the matrix
of the derivative to the nodes is the negative transpose of the derivative to
the midpoints, for every accuracy order.

.. code:: python

    for acc in (2, 4, 6):
        to_mid = Diff(0, h, acc=acc, periodic=True, to="midpoints").matrix(n)
        to_nodes = Diff(0, h, acc=acc, periodic=True, to="nodes").matrix(n)
        print(acc, abs(to_nodes + to_mid.T).max())  # 0.0

The Laplacian :math:`D_\text{nodes} D_\text{mid} = -D_\text{mid}^T
D_\text{mid}` is therefore symmetric and negative semidefinite, like the
continuous one. In several dimensions, the discrete divergence (to the
nodes) is the negative adjoint of the discrete gradient (to the midpoints),
which is the discrete form of Gauss's theorem. This is why the projection in
:doc:`../gallery/projection` removes the divergence exactly: the Poisson
matrix is the divergence of the gradient, not an approximation of it.

Discrete operators with such properties are called *mimetic*: they mimic the
identities of vector calculus. Two of them hold on any grid: partial
derivatives along different axes commute exactly (their matrices are
Kronecker products, see :doc:`operators`), so the curl of a gradient and the
divergence of a curl vanish to rounding errors. The staggered grid adds the
adjointness of gradient and divergence, and it puts each component of a
vector field where its derivatives are needed: the normal velocity on the
cell faces, where it is the flux through them. :doc:`../gallery/yee_cavity`
uses this for Maxwell's equations, where the divergence of the magnetic field
stays zero.

Variable Coefficients
---------------------

The diffusion operator :math:`(a u')'` with a variable coefficient is,
written out, :math:`a u'' + a' u'`. Discretizing this *non-conservative*
form is consistent, but the discrete fluxes between neighboring points no
longer cancel, and the derivative :math:`a'` is large where the coefficient
jumps, for instance between two materials. The *conservative* form keeps the
structure of the operator: the flux :math:`a u'` at the midpoints, with the
derivative to the midpoints, and its derivative back at the nodes,

.. math::

   \left. (a u')' \right|_i \approx
   \frac{a_{i+1/2} (u_{i+1} - u_i) - a_{i-1/2} (u_i - u_{i-1})}{h^2},

which is :class:`~findiff.DivGrad`. The sum of these values times :math:`h`
telescopes to the difference of the boundary fluxes, as the integral does,
and with :math:`D_\text{nodes} = -D_\text{mid}^T` the matrix
:math:`-D_\text{mid}^T A D_\text{mid}` (with :math:`A` the diagonal matrix
of the :math:`a_{i+1/2}`) is symmetric, and negative semidefinite for
positive coefficients.

The coefficient is needed at the midpoints. If it is known at the nodes,
the mean of the two neighbors is natural, but for a jumping coefficient the
*harmonic* mean :math:`2 / (1/a_i + 1/a_{i+1})` is better: in 1D the flux
:math:`q = a u'` is continuous, so between two nodes
:math:`u_{i+1} - u_i = q \int_{x_i}^{x_{i+1}} dx / a`. The resistances
:math:`1/a` add up, like those of layers in series. With the exact mean
:math:`h / \int_{x_i}^{x_{i+1}} dx / a` at each midpoint, the scheme gives the
exact solution at the nodes of :math:`(a u')' = 0` for any coefficient,
which :doc:`../gallery/layered_wall` shows. This is the classical
recommendation of Patankar (1980) for heat conduction.

Convection has a similar choice. The advective form
:math:`\mathbf{v} \cdot \nabla u` and the conservative form
:math:`\nabla \cdot (\mathbf{v} u)` agree for a divergence-free velocity, but
their discretizations do not. The conservative one keeps the total amount
:math:`\sum u`, its matrix has columns that sum to zero on a periodic grid.
Their mean, the *skew-symmetric* form, has an antisymmetric matrix for any
velocity (with centered derivatives on a periodic grid), so it keeps
:math:`\sum u^2`, the discrete energy, which the advective and the
conservative form do not (Morinishi et al., 1998):

.. code:: python

    from findiff import Convection

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    v = 1 + 0.5 * np.sin(x)
    for form in ("advective", "conservative", "skew"):
        A = Convection(v, h=x[1] - x[0], form=form, periodic=True).matrix(x.shape)
        print(form, abs(A.sum(axis=0)).max(), abs(A + A.T).max())
    # advective 0.5 0.25
    # conservative 0.0 0.25
    # skew 0.25 0.0

Boundaries
----------

Along a non-periodic axis with :math:`N` grid points there are :math:`N - 1`
midpoints, and the derivative to the nodes must be extrapolated at the first
and the last node, which lie outside the midpoints. Its stencils there are
one-sided and less accurate, and the matrices are no longer exact transposes.
For problems with boundary conditions, the boundary rows are replaced anyway
(see :doc:`boundary-value-problems`); what matters is the spectrum of the
Laplacian on the interior points:

.. code:: python

    def interior_eigenvalues(acc, n=51):
        to_mid = Diff(0, 1.0, acc=acc, to="midpoints").matrix(n)
        to_nodes = Diff(0, 1.0, acc=acc, to="nodes").matrix(n - 1)
        laplace = (to_nodes @ to_mid).toarray()[1:-1, 1:-1]
        return np.linalg.eigvals(laplace)

    for acc in (2, 4, 6, 8):
        ev = interior_eigenvalues(acc)
        print(acc, ev.real.max() < 0, np.abs(ev.imag).max())
    # real and negative for acc=2 and 4; complex (0.76 and 1.6) for 6 and 8

All eigenvalues have a negative real part, so diffusion problems are stable
for every order. For ``acc=4`` they are even real, unlike those of the fourth
order second derivative on the grid points with one-sided boundary stencils
(see :doc:`boundaries`), which makes the staggered Laplacian of fourth order
usable for wave equations, too.
