=======================
Time-Dependent Problems
=======================

*findiff* solves time-dependent problems with the **method of lines**:
derivatives in space become finite differences, which turns the partial
differential equation into a system of ordinary differential equations in
time, one for each grid point. A time stepper integrates this system. This
page explains when that works and what limits the time step. For the
practical side, see :doc:`../guides/time-dependent-pdes`.


The Method of Lines
-------------------

With the matrix :math:`A` of the spatial operator (:doc:`operators`), the
equation :math:`u_t = L u + s(t)` becomes

.. math::

    \frac{d\mathbf{u}}{dt} = A\,\mathbf{u} + \mathbf{s}(t),

where :math:`\mathbf{u}` holds the values at all grid points. Boundary
conditions enter as in :doc:`boundary-value-problems`: Dirichlet values are
imposed at every time, and the rows of the other conditions are enforced at
every step. Problems of second order in time, :math:`u_{tt} = L u + s`, are
treated as the first-order system for :math:`u` and :math:`v = u_t`, or
directly with the Störmer-Verlet method.


Stability
---------

Expand the solution in eigenvectors of :math:`A`. Each component evolves on
its own, like the scalar equation :math:`y' = \lambda y` with the eigenvalue
:math:`\lambda`. A time stepper with step :math:`\Delta t` multiplies the
component in each step by the *stability function*
:math:`R(z)` at :math:`z = \lambda \Delta t`:

.. list-table::
    :header-rows: 1

    * - method
      - :math:`R(z)`
      - order
    * - forward Euler
      - :math:`1 + z`
      - 1
    * - SSP-RK3
      - :math:`1 + z + z^2/2 + z^3/6`
      - 3
    * - RK4
      - :math:`1 + z + z^2/2 + z^3/6 + z^4/24`
      - 4
    * - backward Euler
      - :math:`1 / (1 - z)`
      - 1
    * - Crank-Nicolson
      - :math:`(1 + z/2) / (1 - z/2)`
      - 2

The numerical solution stays bounded only if :math:`|R(\lambda \Delta t)|
\le 1` for all eigenvalues: all the scaled eigenvalues must lie in the
*stability region* of the method. :doc:`../gallery/stability_regions` shows
the regions together with the eigenvalues of typical operators.

**Diffusion.** The second derivative with ``acc=2`` has real eigenvalues down
to about :math:`-4D/h^2` (:doc:`boundaries`). Forward Euler is stable on the
interval :math:`[-2, 0]` of the real axis, so it needs

.. math::

    \Delta t \le \frac{h^2}{2D}.

SSP-RK3 reaches to :math:`-2.51` and RK4 to :math:`-2.79`, which allows a step
1.26 and 1.4 times larger. All these limits
shrink with the square of the grid spacing: halving :math:`h` costs four times
as many steps. Such *stiff* problems are better solved with implicit methods.

**Advection.** The centered first derivative has purely imaginary
eigenvalues, up to :math:`\pm i c/h` for ``acc=2``. The stability region of
forward Euler contains no point of the imaginary axis except zero, so forward
Euler with centered differences is unstable for advection, whatever the time
step. RK4 contains the imaginary axis up to :math:`\pm 2.83i`, so it is
stable for Courant numbers :math:`c \Delta t / h \le 2.83`, and SSP-RK3 up
to :math:`\pm 1.73i`. Higher accuracy orders have larger eigenvalues and
need smaller steps. SSP-RK3 is made for the nonlinear schemes for jumps and
shocks: it keeps the total variation and the maximum bounded wherever
forward Euler does (:doc:`upwind-schemes`).

**Implicit methods.** Backward Euler and Crank-Nicolson are *A-stable*: their
stability region contains the whole left half-plane, so they are stable for
every time step as long as no eigenvalue has a positive real part.
Crank-Nicolson is of second order but damps the stiffest modes only weakly,
:math:`R(z) \to -1` for :math:`z \to -\infty`, so sharp initial data can leave
slowly decaying oscillations from step to step. Backward Euler damps them
strongly, at first order. Each implicit step solves a linear system with the
matrix :math:`I - \theta \Delta t A`. The time step is constant, so *findiff*
factorizes this matrix once and reuses the factors in every step.

**Waves.** The Störmer-Verlet method integrates
:math:`u_{tt} = \lambda u` stably if :math:`\Delta t^2 |\lambda| \le 4`, which
for the wave equation with ``acc=2`` is the Courant condition
:math:`c \Delta t \le h`. It needs real, negative eigenvalues; complex ones,
as produced by one-sided boundary stencils from ``acc=4`` on, make it
unstable (:doc:`boundaries`).

**Computing the limits.** The function
:func:`findiff.analysis.stable_time_step` evaluates the condition
:math:`|R(\lambda \Delta t)| \le 1` for the eigenvalues of a given operator
on a given grid (:doc:`../guides/analysis`). For the diffusion equation with
forward Euler it returns :math:`h^2 / (2D)`, for upwind advection the Courant
condition :math:`c \Delta t \le h`. If the matrix of the operator is not
normal, as for upwind differences with an inflow boundary, the eigenvalues
allow larger time steps than are usable, and the function also evaluates
the condition for the symbol of the operator (the von Neumann condition).

**The modified equation.** Stability says that errors do not grow; the
*modified equation* says what kind of error the scheme makes (Warming and
Hyett, 1974). Expand the factor :math:`R(\Delta t\,\sigma(k))` by which a
step multiplies the Fourier mode :math:`e^{ikx}` (:math:`\sigma` is the
symbol of the spatial operator) and write
:math:`\log R / \Delta t = \sum_m b_m (ik)^m`. Then the numerical solution
satisfies

.. math::

    u_t = \sum_m b_m \frac{\partial^m u}{\partial x^m}

up to terms of higher order. For the first order upwind scheme of
:math:`u_t + c\,u_x = 0` with forward Euler,

.. math::

    u_t + c\,u_x = \frac{c\,h}{2}\,(1 - \nu)\, u_{xx} + \ldots,
    \qquad \nu = \frac{c \Delta t}{h}:

the scheme adds a numerical diffusion, which is positive (stabilizing) for
:math:`\nu < 1`, vanishes at :math:`\nu = 1`, where the scheme shifts the
solution exactly by one cell per step, and turns negative beyond, where the
scheme is unstable. :func:`findiff.analysis.modified_equation` computes the
coefficients :math:`b_m` for any scheme.

**Accuracy in time.** The total error is the sum of the errors in space and
in time. A time stepper of order :math:`q` has an error that falls like
:math:`\Delta t^q`. If the time step is limited by stability, as for explicit
methods in diffusion problems, the temporal error is usually much smaller than
the spatial one. With implicit methods, the time step is limited only by
accuracy.


Runge-Kutta Methods
-------------------

An explicit Runge-Kutta method with :math:`s` stages evaluates the right-hand
side :math:`f(u, t) = A u + g(t)` at intermediate values and combines the
results:

.. math::

    k_i = f\Big(u^n + \Delta t \sum_{j<i} a_{ij} k_j,\; t_n + c_i \Delta t\Big),
    \qquad
    u^{n+1} = u^n + \Delta t \sum_{i=1}^s b_i k_i,

with the nodes :math:`c_i = \sum_j a_{ij}`. The coefficients form the
*Butcher tableau*, :math:`A` strictly lower triangular for an explicit method.
The method has order :math:`p` if its Taylor expansion agrees with the one of
the exact solution up to :math:`\Delta t^p`; this gives 1, 1, 2, 4 and 9
algebraic *order conditions* for the orders 1 to 5, for example
:math:`\sum_i b_i = 1`, :math:`\sum_i b_i c_i = 1/2`,
:math:`\sum_{i,j} b_i a_{ij} c_j = 1/6` (Butcher, 2016).
:class:`findiff.ButcherTableau` checks them. Applied to :math:`y' = \lambda y`,
the method multiplies :math:`y` by the stability polynomial

.. math::

    R(z) = 1 + \sum_{k=1}^{s} b^T A^{k-1} \mathbf{1}\, z^k,

which agrees with :math:`e^z` up to :math:`z^p`. For :math:`s = p \le 4` the
polynomial is the Taylor polynomial of :math:`e^z`, whatever the tableau; more
stages than the order leave free coefficients that can enlarge the stability
region.

**Strong stability preservation.** Schemes for jumps and shocks such as TVD
and WENO are designed so that one forward Euler step does not increase the
total variation (or a maximum, or some other convex functional
:math:`\|\cdot\|`) as long as :math:`\Delta t \le \Delta t_{FE}`. A
Runge-Kutta method that can be written as a convex combination of forward
Euler steps (the Shu-Osher form),

.. math::

    u^{(i)} = \sum_{j<i} \Big(\alpha_{ij}\, u^{(j)}
    + \beta_{ij} \Delta t\, f(u^{(j)})\Big), \qquad
    \alpha_{ij} \ge 0,\; \sum_j \alpha_{ij} = 1,\; \beta_{ij} \ge 0,

keeps the property for :math:`\Delta t \le C\, \Delta t_{FE}` with the
*SSP coefficient* :math:`C = \min \alpha_{ij} / \beta_{ij}`, by the triangle
inequality (Gottlieb, Shu and Tadmor, 2001). As each method needs :math:`s`
evaluations per step, the effective coefficient :math:`C / s` measures the
efficiency:

.. list-table::
    :header-rows: 1

    * - method
      - stages :math:`s`
      - order
      - :math:`C`
      - :math:`C / s`
    * - forward Euler
      - 1
      - 1
      - 1
      - 1
    * - ``ssprk2`` (Heun)
      - 2
      - 2
      - 1
      - 0.5
    * - ``ssprk3`` (Shu and Osher)
      - 3
      - 3
      - 1
      - 0.33
    * - ``ssprk43`` (Kraaijevanger)
      - 4
      - 3
      - 2
      - 0.5
    * - ``ssprk104`` (Ketcheson)
      - 10
      - 4
      - 6
      - 0.6

No explicit SSP Runge-Kutta method has an order above four, and one of order
four needs at least five stages (Gottlieb, Shu and Tadmor, 2001; Ruuth
and Spiteri, 2002). SSPRK(10,4) of
Ketcheson (2008) is the most efficient one of order four: nine forward Euler
steps of length :math:`\Delta t / 6` and two convex combinations, which need
only two arrays. With the first-order upwind scheme, whose forward Euler limit
is the Courant number 1, the total variation indeed stays bounded up to the
Courant numbers 1, 2 and 6, and grows just beyond. RK4 is not SSP: some of
its coefficients :math:`\beta_{ij}` are negative.

**Low storage.** A general Runge-Kutta method keeps all :math:`s` stages
:math:`k_i` in memory. The *2N-storage* methods of Williamson (1980) need
two arrays, whatever the number of stages:

.. math::

    \delta u \leftarrow a_i\, \delta u + \Delta t\, f(u, t_n + c_i \Delta t),
    \qquad u \leftarrow u + b_i\, \delta u, \qquad i = 1, \ldots, s.

The method of Carpenter and Kennedy (1994), ``lsrk45``, has five stages and
order four; the extra stage enlarges the stability region, which reaches to
:math:`-4.66` on the real axis and to :math:`\pm 3.34i` on the imaginary axis
(RK4: :math:`-2.79` and :math:`\pm 2.83i`).

The modified equation and the stability limits of any explicit Runge-Kutta
method follow from :math:`R(z)` as for the built-in methods, so
:func:`~findiff.analysis.stability_function`,
:func:`~findiff.analysis.stable_time_step` and
:func:`~findiff.analysis.modified_equation` accept a
:class:`~findiff.ButcherTableau`.

Multistep Methods
-----------------

A linear :math:`k`-step method combines the last :math:`k` solutions and
rates,

.. math::

    \sum_{j=0}^{k} \alpha_j\, u^{n+1-j} = \Delta t \sum_{j=0}^{k} \beta_j\,
    f(u^{n+1-j}),

and is explicit if :math:`\beta_0 = 0`. The Adams-Bashforth methods have
:math:`u^{n+1} - u^n` on the left and extrapolate the rate from earlier
steps, e.g. :math:`u^{n+1} = u^n + \Delta t\, (\tfrac32 f^n - \tfrac12
f^{n-1})` for order 2. The backward differentiation formulas (BDF) take the
rate at the new time only and differentiate the polynomial through
:math:`u^{n+1}, \ldots, u^{n+1-k}`:
:math:`\sum_{m=1}^{k} \tfrac{1}{m} \nabla^m u^{n+1} = \Delta t\, f(u^{n+1})`,
with the backward difference :math:`\nabla u^{n+1} = u^{n+1} - u^n`
(Curtiss and Hirschfelder, 1952). The leapfrog method is the central
difference :math:`u^{n+1} = u^{n-1} + 2 \Delta t\, f(u^n)`.

**Stability.** For :math:`y' = \lambda y`, the solutions grow like
:math:`\zeta^n`, where :math:`\zeta` runs over the roots of the
characteristic polynomial

.. math::

    \rho(\zeta) - z\, \sigma(\zeta) = 0, \qquad
    \rho(\zeta) = \sum_j \alpha_j \zeta^{k-j}, \quad
    \sigma(\zeta) = \sum_j \beta_j \zeta^{k-j}, \quad z = \lambda \Delta t.

One root approximates :math:`e^z`; the others are *parasitic*. The method is
stable for :math:`z` if all roots satisfy :math:`|\zeta| \le 1` (the root
condition), and ``stability_function`` gives :math:`\max |\zeta|` in place
of :math:`|R(z)|`. Two barriers of Dahlquist limit what is possible: a
stable :math:`k`-step method has an order of at most :math:`k + 2`, and an
A-stable one, stable for all :math:`\mathrm{Re}\, z \le 0`, has an order of
at most 2. BDF2 is A-stable; BDF3 to BDF6 are stable in a sector
:math:`|\arg(-z)| \le \alpha` with :math:`\alpha = 86°, 73°, 51°, 18°`,
which contains the negative real axis and so all of diffusion, and BDF7 is
not stable at all (Hairer and Wanner, 1996). Leapfrog is stable only on
the imaginary segment :math:`|z| \le 1`: its parasitic root
:math:`\zeta \approx -1 + z` grows for any damping. The filter of Robert
(1966) and Asselin (1972),
:math:`\bar u^n = u^n + \nu (u^{n+1} - 2 u^n + \bar u^{n-1})`, damps it, but
also the physical modes slightly, and reduces the order to 1.

**Starting.** The first :math:`k - 1` steps need another method. A local
error :math:`O(\Delta t^{p+1})` in a fixed number of steps adds
:math:`O(\Delta t^{p+1})` to the global error, so a starting method of order
:math:`p \ge k - 1` keeps the order :math:`k`. *findiff* takes RK4 for the
explicit methods and, for BDF, backward Euler extrapolated with the step
sequence :math:`\Delta t, \Delta t/2, \ldots, \Delta t/(k-1)` (Aitken-Neville):
it is accurate enough and, like BDF, damps stiff modes. Each BDF step is
then a backward Euler step of length :math:`\Delta t / \alpha_0` from
:math:`-\sum_{j \ge 1} \alpha_j u^{n+1-j} / \alpha_0`, with one
factorization for all steps.


Implicit-Explicit Methods
-------------------------

Many problems have the form

.. math::

    \frac{d\mathbf{u}}{dt} = A\,\mathbf{u} + \mathbf{s}(t)
    + \mathbf{N}(\mathbf{u}, t),

with a stiff linear part :math:`A` (diffusion) and a nonstiff, possibly
nonlinear part :math:`\mathbf{N}` (reaction, slow advection). An
implicit-explicit (IMEX) Runge-Kutta method has two Butcher tableaux, an
implicit one :math:`(a_{ij}, b_j)` for :math:`A` and :math:`\mathbf{s}`, and
an explicit one :math:`(\tilde a_{ij}, \tilde b_j)` for :math:`\mathbf{N}`.
Its stages are

.. math::

    \mathbf{U}_i = \mathbf{u}^n
    + \Delta t \sum_{j < i} \tilde a_{ij}\, \mathbf{N}(\mathbf{U}_j, t_j)
    + \Delta t \sum_{j \le i} a_{ij}\, \big(A\,\mathbf{U}_j + \mathbf{s}(t_j)\big),

so each stage solves a linear system with the matrix
:math:`I - a_{ii} \Delta t A`. The methods of Ascher, Ruuth and Spiteri
that *findiff* implements have the same diagonal :math:`a_{ii} = \gamma` in
all implicit stages, so one factorization serves all stages and all steps:

.. list-table::
    :header-rows: 1

    * - method
      - order
      - implicit stages
      - :math:`\gamma`
    * - ``imex-euler``
      - 1
      - 1
      - 1
    * - ``imex-rk2``: ARS(2,2,2)
      - 2
      - 2
      - :math:`1 - 1/\sqrt{2}`
    * - ``imex-rk3``: ARS(3,4,3)
      - 3
      - 3
      - 0.43587

The implicit parts are L-stable: stable for any step and damping the
stiffest components completely, :math:`R(z) \to 0` for
:math:`z \to -\infty`. The time step is limited only by the explicit
part, :math:`\Delta t\, \|\partial \mathbf{N} / \partial \mathbf{u}\|
\lesssim 1`, typically independent of the grid. For problems where :math:`A`
is very stiff, such as diffusion on a fine grid with boundary values,
the order of the third-order method can fall towards two (*order
reduction*), because its stages are less accurate than its final
combination.


Operator Splitting: ADI
-----------------------

For diffusion in two or three dimensions, the matrix
:math:`I - \tfrac12 \Delta t A` of Crank-Nicolson couples all grid points,
and its LU factors fill in: in 3D they have far more entries than
:math:`A`. If the operator is a sum of parts along single axes,
:math:`A = A_1 + \dots + A_d` (no mixed derivatives), the **alternating
direction implicit** method of Douglas replaces this matrix by a product of
one-dimensional ones. With :math:`\theta = 1/2`:

.. math::

    \mathbf{Y}_0 &= \mathbf{u}^n + \Delta t\,\big(A\,\mathbf{u}^n + \bar{\mathbf{s}}\big), \\
    \big(I - \theta \Delta t A_j\big)\,\mathbf{Y}_j &=
    \mathbf{Y}_{j-1} - \theta \Delta t A_j\,\mathbf{u}^n,
    \qquad j = 1, \dots, d, \\
    \mathbf{u}^{n+1} &= \mathbf{Y}_d,

with the source :math:`\bar{\mathbf{s}}` averaged over the step. Combining
the stages gives

.. math::

    \big(I - \theta \Delta t A_1\big) \cdots \big(I - \theta \Delta t A_d\big)
    \big(\mathbf{u}^{n+1} - \mathbf{u}^n\big)
    = \Delta t\,\big(A\,\mathbf{u}^n + \bar{\mathbf{s}}\big).

Multiplying out the product gives :math:`I - \theta \Delta t A` plus
terms like :math:`\theta^2 \Delta t^2 A_1 A_2`, which is Crank-Nicolson
plus a perturbation of size :math:`\Delta t^2 (\mathbf{u}^{n+1} -
\mathbf{u}^n) = O(\Delta t^3)` per step. So ADI is of second order, like
Crank-Nicolson. For the Laplacian, whose parts commute and have negative
eigenvalues, it is stable for any time step in two and three dimensions.
Each matrix :math:`I - \theta \Delta t A_j` couples only the points along
grid lines in direction :math:`j`; its LU factors have no fill-in, and the
cost of a step is proportional to the number of grid points. The boundary
rows take the Dirichlet values of the new time in each stage, which is why
ADI is restricted to Dirichlet conditions. :doc:`../gallery/adi` compares it
with Crank-Nicolson. The original ADI method of Peaceman and Rachford is a
variant for two dimensions.


Adaptive Time Steps
-------------------

The integrators of SciPy (``scipy.integrate.solve_ivp``) take a system of
ordinary differential equations without constraints. *findiff* therefore
eliminates the boundary conditions. With the rows :math:`b` of the boundary
points and :math:`i` of the other points, the conditions read
:math:`B_{bb}\,\mathbf{u}_b + B_{bi}\,\mathbf{u}_i = \mathbf{g}(t)`, which
gives the boundary values

.. math::

    \mathbf{u}_b = B_{bb}^{-1}\big(\mathbf{g}(t) - B_{bi}\,\mathbf{u}_i\big)

for Dirichlet, Neumann and Robin conditions alike, as long as each
condition involves the value at its own boundary point. The integrators
solve for :math:`\mathbf{u}_i` alone; the right hand side first completes
:math:`\mathbf{u}` by the boundary values, then evaluates the operator. The
implicit integrators need the Jacobian of this reduced system,

.. math::

    J_{ii} - J_{ib}\,B_{bb}^{-1} B_{bi},

where :math:`J` is the Jacobian of the operator, the matrix :math:`A` for a
linear one. For problems of second order in time the unknowns are
:math:`\mathbf{u}_i` and :math:`\mathbf{v}_i`, with the Jacobian
:math:`\begin{pmatrix} 0 & I \\ J & 0 \end{pmatrix}`.

The integrators estimate the error of each step with an embedded method of
lower order and accept the step if the estimate is below
:math:`\text{atol} + \text{rtol}\,|\mathbf{u}|` in a weighted norm; the next
step is chosen to keep it there. For explicit integrators (RK23, RK45,
DOP853) this works only as long as accuracy limits the step. On a stiff
problem, steps beyond the stability limit make the error estimate grow, the
integrator rejects them, and the steps settle at the stability limit,
:math:`\Delta t \sim h^2` for diffusion, however smooth the solution. The
implicit integrators Radau (Radau IIA of order 5) and BDF (backward
differentiation formulas of variable order 1 to 5), and LSODA, which
switches between Adams and BDF methods, are stable for large steps and
follow the accuracy alone. :doc:`../gallery/stiff_integrators` shows the
difference.


Absorbing Boundaries
--------------------

Waves in open space leave any bounded region. On a grid that ends, a
condition like :math:`u = 0` reflects them completely. Bérenger's
**perfectly matched layer** absorbs them instead. For the Helmholtz equation
:math:`\nabla^2 u + k^2 u = f`, the time dependence :math:`e^{-i\omega t}`
and outgoing waves :math:`e^{ikx}`, it continues the coordinate across the
layer into the complex plane,

.. math::

    \tilde x = x + \frac{i}{k} \int^x \sigma(\xi)\, d\xi,
    \qquad
    \frac{\partial}{\partial \tilde x} = \frac{1}{s(x)} \frac{\partial}{\partial x},
    \qquad s = 1 + \frac{i \sigma(x)}{k}.

The solutions are analytic in :math:`x`, so they continue as well: the
outgoing wave becomes :math:`e^{ik\tilde x} = e^{ikx}\,e^{-\int \sigma}`
and decays in the layer, while the equation is unchanged where
:math:`\sigma = 0`. In the continuous problem, the interface between the
two regions reflects nothing for any angle of incidence and any frequency.
The wave that is reflected at the outer edge of a layer of width :math:`d`
and comes back has the amplitude
:math:`R = e^{-2\int_0^d \sigma}`. With the profile
:math:`\sigma = \sigma_{\max} (\xi/d)^m`, *findiff* chooses
:math:`\sigma_{\max} = (m + 1)\ln(1/R) / (2d)` for a given ``reflection``
:math:`R`. Dividing by :math:`k` makes the decay the same for all
frequencies.

Along each axis the stretched Laplacian is

.. math::

    \frac{1}{s} \frac{\partial}{\partial x}
    \left(\frac{1}{s} \frac{\partial u}{\partial x}\right)
    = \frac{1}{s^2} \frac{\partial^2 u}{\partial x^2}
    - \frac{s'}{s^3} \frac{\partial u}{\partial x}.

*findiff* discretizes the right hand side with the exact :math:`s'`: the
second derivative keeps its compact stencil, and outside the layer the
operator is the ordinary Laplacian. Composing two first derivatives would
use a stencil of twice the width, which decouples neighbouring points. On
the grid, the layer reflects a little because :math:`\sigma` changes from
point to point; this reflection falls with :math:`h^2`. In 1D, with
:math:`k = 20` and a layer of width 0.5 sampled by 200 points, it is
:math:`4 \cdot 10^{-6}`.

In **time**, the complex stretching corresponds to a damping that differs
for each frequency and needs further fields. The simpler **absorbing
layer** adds the damping term of the telegraph equation,

.. math::

    u_{tt} = c^2 \nabla^2 u - \gamma u_t,
    \qquad \gamma = 2 c \sigma.

A wave whose frequency is well above :math:`\gamma` decays like
:math:`e^{-\int \sigma}` along its path, as in the PML. Longer waves are
overdamped: they spread diffusively and are partly reflected where
:math:`\gamma` changes, which makes such layers imperfect. A layer several
wavelengths wide with a moderate damping (``reflection`` around
:math:`10^{-3}`) reflects about a percent of the amplitude or less.
:doc:`../gallery/absorbing_layers` shows both kinds of layers.


Systems and Algebraic Equations
-------------------------------

For several fields :math:`u_1, \ldots, u_m`, the method of lines stacks
their grid values into one vector, field after field, and the block matrix
of the system (see :doc:`boundary-value-problems`) becomes the matrix
:math:`A` of the ODE system :math:`\dot{\mathbf{u}} = A \mathbf{u} +
\mathbf{s}`. Every method for one field works unchanged, and boundary
conditions replace the rows of their field as before. Stability is a
property of the whole matrix: the explicit time step depends on the
eigenvalues of :math:`A`, not of its blocks. The wave equation
:math:`u_{tt} = c^2 u_{xx}` as the system :math:`u_t = v`,
:math:`v_t = c^2 u_{xx}` has the block matrix with the eigenvalues
:math:`\pm i c k_h` and gives the same solution as the solver for problems
of second order in time, which integrates this system internally.

On a staggered grid, the blocks are rectangular. Maxwell's equations in one
dimension, :math:`E_t = H_x`, :math:`H_t = E_x`, with :math:`E` on the
nodes and :math:`H` on the midpoints, give a matrix whose off-diagonal
blocks are the differences :math:`D` and :math:`-D^T` (up to the boundary
rows), so it is skew-symmetric with purely imaginary eigenvalues, and the
discrete energy is conserved by the exact time integration. This is the
scheme of Yee (1966) in one dimension, and the staggering avoids the
spurious modes of central differences on a collocated grid.

**Algebraic equations.** Some equations have no time derivative, such as a
constraint or a field that follows from the others:

.. math::

    M \dot{\mathbf{u}} = A \mathbf{u} + \mathbf{s},

with a diagonal *mass matrix* :math:`M` that is 1 for the differential and
0 for the algebraic equations. This is a differential-algebraic system
(DAE). Explicit methods cannot solve it, because they need
:math:`\dot{\mathbf{u}}` from :math:`M^{-1}`. The backward Euler method

.. math::

    (M - \Delta t\, A)\, \mathbf{u}^{n+1} = M \mathbf{u}^n
    + \Delta t\, \mathbf{s}^{n+1}

needs no inverse of :math:`M`: its algebraic rows read
:math:`0 = (A \mathbf{u}^{n+1} + \mathbf{s}^{n+1})_i`, so the constraints
hold exactly at the end of every step, and its stiff accuracy makes it
convergent with order 1 for DAEs of index 1, those whose algebraic
equations can be solved for the algebraic fields (Hairer and Wanner,
1996). The Crank-Nicolson method only enforces the average of the
constraints at two time levels, which lets errors oscillate, so
*findiff* accepts algebraic equations only with ``'backward-euler'``.


What findiff Checks
-------------------

Instabilities are easy to produce and hard to diagnose from a solution full
of overflow. *findiff* checks two things before it integrates:

- **The spectrum of each second derivative.** One-sided boundary stencils of
  high order can give eigenvalues with positive real part (unstable for any
  method) or complex eigenvalues (unstable for waves). *findiff* computes the
  eigenvalues of the one-dimensional operator along each axis, on at most 201
  points, and warns if they make the problem unstable, recommending
  ``boundary="centered"`` (:doc:`boundaries`,
  :doc:`../gallery/boundary_stability`).
- **The time step of explicit methods.** *findiff* estimates the eigenvalue of
  largest magnitude of the operator with ARPACK, applying the operator without
  assembling its matrix, and checks whether :math:`|R(\lambda \Delta t)|`
  exceeds the growth of the exact solution. If it does, the warning names the
  largest stable time step, or an implicit method if no time step helps, as
  for forward Euler with advection.

For nonlinear operators the eigenvalues of the Jacobian take the place of
those of :math:`A`, and the implicit methods solve a nonlinear system in each
step with Newton's method (:doc:`nonlinear-problems`).
