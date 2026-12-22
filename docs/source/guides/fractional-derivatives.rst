======================
Fractional Derivatives
======================

.. versionadded:: 0.17.0

A fractional derivative :math:`D^\alpha` has an order :math:`\alpha` that
need not be an integer: the half derivative applied twice is the first
derivative. Fractional derivatives describe processes with memory, such as
the relaxation of viscoelastic materials, and diffusion with long jumps.
They are not local: the derivative at a point depends on all values of the
function between the *terminal* :math:`a`, where the derivative starts, and
the point. The classical approximation is the formula of Grünwald and
Letnikov, the backward difference of fractional order,

.. math::

    D^\alpha f(x) \approx h^{-\alpha} \sum_{k=0}^{n} (-1)^k \binom{\alpha}{k}
    f(x - k h), \qquad n = \frac{x - a}{h}.

``FractionalDiff`` builds this formula and its versions of higher order as
an operator, which can be applied to arrays and used in differential
equations like ``Diff``:

.. code:: python

    import numpy as np
    from scipy.special import erfcx

    from findiff import (
        PDE,
        BoundaryConditions,
        FractionalDiff,
        Identity,
        TimeDependentPDE,
    )

:doc:`../theory/fractional-derivatives` derives the formulas, and the
gallery example :doc:`../gallery/fractional` shows the solutions of a
fractional relaxation equation and of fractional diffusion.


Derivatives of Arrays
---------------------

``FractionalDiff(axis, alpha, h)`` is the derivative of order ``alpha``
along ``axis`` of an equidistant grid with spacing ``h``. Its terminal is the
first grid point. The half derivative of :math:`x` is
:math:`2\sqrt{x/\pi}`:

.. code:: python

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]

    half = FractionalDiff(0, 0.5, h=h)
    print(np.abs(half(x) - 2 * np.sqrt(x / np.pi)).max())  # 1.3e-15

The result is exact here, because the formula is exact for polynomials of
low degree. The Grünwald-Letnikov formula is of first order. ``acc`` sets the
order, from 1 to 6, with the formulas of Lubich: for :math:`e^x`, the error
falls from :math:`6 \cdot 10^{-3}` to :math:`2 \cdot 10^{-9}`:

.. code:: python

    f = np.exp(x)
    for acc in (1, 2, 4):
        d = FractionalDiff(0, 0.5, h=h, acc=acc)
        print(acc, d(f)[-1])  # the exact value is 2.8548878...
    # 1 2.8491830
    # 2 2.8548501
    # 4 2.8548878

These orders hold for all smooth functions, up to the terminal: near the
terminal, *starting weights* correct the formula so that it is exact for
polynomials. On arrays with several axes, the operator differentiates along
its axis, and every line along that axis starts at its first point.

A negative order gives the Riemann-Liouville *integral*: ``alpha=-1`` is the
integral from the terminal, and ``alpha=-0.5`` the half integral:

.. code:: python

    integral = FractionalDiff(0, -1, h=h, acc=4)
    print(np.abs(integral(np.cos(x)) - np.sin(x)).max())  # 1.6e-9


Riemann-Liouville and Caputo
----------------------------

There are two common definitions of the fractional derivative. The
*Riemann-Liouville* derivative is the limit of the Grünwald-Letnikov
formula, and the default. It does not vanish for constants: the half
derivative of 1 is :math:`1/\sqrt{\pi x}`, which is infinite at the
terminal. The *Caputo* derivative first subtracts the Taylor polynomial of
:math:`f` at the terminal, of degree :math:`\lceil\alpha\rceil - 1`, so it
vanishes for constants:

.. code:: python

    rl = FractionalDiff(0, 0.5, h=h, acc=4)
    caputo = FractionalDiff(0, 0.5, h=h, acc=4, kind="caputo")
    one = np.ones_like(x)
    print(rl(one)[-1], 1 / np.sqrt(np.pi))  # 0.5642 0.5642
    print(np.abs(caputo(one)).max())  # 3.6e-15

Differential equations with initial values, like the relaxation equation
below, use the Caputo derivative: its initial values are those of
:math:`f` and its ordinary derivatives. At the terminal, where the
Riemann-Liouville derivative of a function that does not vanish there is
infinite, ``FractionalDiff`` returns zero.


Left, Right and Riesz
---------------------

``side="left"``, the default, starts at the first grid point and sums over
the points to the left of :math:`x`. ``side="right"`` starts at the last
grid point and sums over the points to the right; for integer orders, it is
:math:`(-1)^\alpha D^\alpha`, so the right first derivative is
:math:`-f'`. ``side="both"`` is the *Riesz derivative*

.. math::

    \frac{\partial^\alpha}{\partial |x|^\alpha}
    = -\frac{D_\text{left}^\alpha + D_\text{right}^\alpha}
            {2 \cos(\pi\alpha/2)},

the fractional Laplacian :math:`-(-\Delta)^{\alpha/2}` in one dimension. For
:math:`\alpha = 2`, it is the second derivative.


Fractional Differential Equations
---------------------------------

A ``FractionalDiff`` is an operator like ``Diff``: it can be added to other
operators and has a matrix, so ``PDE`` solves equations with it. The
relaxation equation :math:`D^\alpha y = -y` with :math:`y(0) = 1` is an
equation in time for the Caputo derivative; for :math:`\alpha = 1/2`, its
solution is :math:`e^t \operatorname{erfc}(\sqrt t)`, which *SciPy* has as
``erfcx(sqrt(t))``. The initial value is a boundary condition at the
terminal:

.. code:: python

    t = np.linspace(0, 5, 201)
    bc = BoundaryConditions(t.shape)
    bc[0] = 1

    d = FractionalDiff(0, 0.5, h=t[1], kind="caputo", acc=3)
    y = PDE(d + Identity(), np.zeros_like(t), bc).solve()
    print(np.abs(y - erfcx(np.sqrt(t))).max())  # 0.02

The error is large, although ``acc=3``. The reason is the solution, not the
formula: it starts like :math:`1 - 2\sqrt{t/\pi}`, and the starting weights
are only exact for polynomials. Solutions of fractional equations of order
:math:`\alpha` behave like the powers :math:`t^{k + j\alpha}` at the
terminal. ``exponents`` sets the powers for which the starting weights are
exact; with those below ``acc``, the formula keeps its order:

.. code:: python

    d = FractionalDiff(
        0, 0.5, h=t[1], kind="caputo", acc=3, exponents=[0, 0.5, 1, 1.5, 2, 2.5]
    )
    y = PDE(d + Identity(), np.zeros_like(t), bc).solve()
    print(np.abs(y - erfcx(np.sqrt(t))).max())  # 1.3e-6

Many exponents, or exponents close to each other, make the system for the
starting weights ill-conditioned, and ``FractionalDiff`` refuses them; for
small :math:`\alpha`, use a lower ``acc``.


Fractional Diffusion
--------------------

The diffusion equation with the Riesz derivative of order
:math:`1 < \alpha < 2`, :math:`u_t = \partial^\alpha u / \partial|x|^\alpha`,
describes particles that make long jumps. Its solutions have tails that fall
off like :math:`|x|^{-1-\alpha}`, not like a Gaussian. With implicit time
steps, the Grünwald-Letnikov formula makes this equation unstable: the
operator has eigenvalues with positive real part. The *shifted* formulas of
Meerschaert and Tadjeran (``acc=1``) and of Tian, Zhou and Deng (``acc=2``)
shift the sum by one grid point, which makes the operator symmetric and
negative definite:

.. code:: python

    x = np.linspace(-1, 1, 201)
    h = x[1] - x[0]
    u0 = np.exp(-((x / 0.05) ** 2))
    bc = BoundaryConditions(x.shape)
    bc[0] = 0
    bc[-1] = 0

    riesz = FractionalDiff(0, 1.5, h=h, side="both", shifted=True, acc=2)
    t = np.linspace(0, 0.01, 21)
    u = TimeDependentPDE(riesz, u0, bc, t).solve()
    print(u.max(), u[np.abs(x) > 0.5].max())  # 0.465 0.0016

Without ``shifted=True``, the same computation ends with values of
:math:`10^{46}` (and of :math:`10^{75}` with ``acc=1``). The shifted
formulas assume that the function vanishes at the terminal and outside of
the grid, as with the boundary conditions :math:`u = 0` here; they have no
starting weights and only the Riemann-Liouville kind.


Weights and Matrices
--------------------

``fractional_weights(alpha, n, acc)`` returns the weights of the sum, the
binomial coefficients :math:`(-1)^k \binom{\alpha}{k}` for ``acc=1``:

.. code:: python

    from findiff.fractional import fractional_weights

    print(fractional_weights(0.5, 5))
    # [ 1.  -0.5  -0.125  -0.0625  -0.0390625]
    print(fractional_weights(1, 4, acc=2))  # the backward formula of order 2
    # [ 1.5 -2.   0.5  0. ]

Since every point depends on all points between it and the terminal, the
matrix of the operator is a full triangle along its axis (and full with
``side="both"``): for :math:`n` points, it has about :math:`n^2/2` entries.
Equations in one dimension with thousands of points are no problem; in two
dimensions, the matrix has :math:`n^2/2` entries for each of the :math:`n`
lines.

The weights and the starting weights are computed with as many digits as
the grid needs and then rounded, so the accuracy orders hold on grids of
any size. What remains is the round-off of the sum itself, as for any
derivative: about :math:`10^{-16} h^{-\alpha}` times the size of the data,
and more for a high ``acc``, whose starting weights are larger. The
derivative of order 2.5 of :math:`e^x` on 6400 points has a relative error
of :math:`2 \cdot 10^{-5}` with ``acc=2`` and of :math:`3 \cdot 10^{-3}`
with ``acc=6``, all of it round-off: on such grids, a high accuracy order
does not pay for :math:`\alpha > 2`.
