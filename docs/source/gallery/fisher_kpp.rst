==================
A Travelling Front
==================

.. image:: ../images/gallery/fisher_kpp.png
    :width: 760
    :align: center
    :alt: A front of the Fisher-KPP equation at five times, its position and its speed compared with the asymptotic formula

The Fisher-KPP equation

.. math::

    u_t = u_{xx} + u\,(1 - u)

describes a population that grows where it is, :math:`u(1 - u)`, and
spreads by diffusion, :math:`u_{xx}`. Starting from a step, the population
invades the empty region on the right in a front of fixed shape. Fisher and
Kolmogorov, Petrovsky and Piskunov found its speed: 2. Bramson showed much
later that the front approaches this speed slowly, with a delay that grows
like :math:`\tfrac32 \log t`:

.. math::

    x_{\text{front}}(t) = 2t - \tfrac32 \log t + \text{const} + o(1).

The reaction term makes the equation nonlinear. ``TimeDependentPDE`` takes
the operator as a function of ``u``. Explicit methods only evaluate it, but
they need time steps smaller than :math:`h^2/2` for the diffusion.
Crank-Nicolson has no such limit; for a nonlinear operator it solves a
nonlinear system in each time step with Newton's method. With the
Jacobian of the operator, :math:`\partial_{xx} + (1 - 2u)`, given as a
findiff operator, Newton needs three steps per time step, the last of which
only confirms that it has converged:

.. literalinclude:: fisher_kpp.py
    :language: python
    :end-before: def plot(

The time step is 0.1, five times larger than forward Euler could take on
this grid, :math:`h^2/2 = 0.02`, and accurate enough for the front. The middle panel compares the position of the front, where
:math:`u = 1/2`, with Bramson's formula, the right panel the speed with its
derivative :math:`2 - \tfrac{3}{2t}`: after a short transient, *findiff*
follows the slow approach to 2. At :math:`t = 40` the speed is 1.972.

The complete program, including the plot, is :download:`fisher_kpp.py
<fisher_kpp.py>`. :doc:`../guides/nonlinear-problems` explains nonlinear
time-dependent problems, and :doc:`bratu` a nonlinear boundary value
problem.
