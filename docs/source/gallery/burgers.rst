============
A Shock Wave
============

.. image:: ../images/gallery/burgers.png
    :width: 760
    :align: center
    :alt: Solutions of the Burgers equation with WENO and with centered differences

The inviscid Burgers equation

.. math::

   \frac{\partial u}{\partial t} + \frac{\partial}{\partial x}\,\frac{u^2}{2} = 0

is the simplest nonlinear conservation law. Each value of :math:`u` moves
with the speed :math:`u`, so the crests of a wave overtake its troughs. The
wave steepens, and at some time it would turn over; instead, a jump forms, a
shock, which stays sharp from then on. Starting from
:math:`u = \sin(2\pi x)` on a periodic domain, the shock forms at
:math:`t = 1/(2\pi) \approx 0.16` at :math:`x = 1/2` and stays there, while
the wave on both sides runs into it and loses height. The exact solution
follows from the characteristics :math:`x = \xi + t \sin(2\pi\xi)`, along
which :math:`u` is constant; the black lines show it.

``WENO`` takes the flux :math:`F(u) = u^2/2` and its derivative, the speed
:math:`F'(u) = u`, and returns :math:`\partial F(u)/\partial x`. Since the
flow goes to the right where :math:`u > 0` and to the left where
:math:`u < 0`, it splits the flux into two parts, one for each direction
(Lax-Friedrichs splitting), and differentiates each from its upwind side:

.. literalinclude:: burgers.py
    :language: python
    :end-before: def plot(

With WENO (left), only one grid point lies inside the shock, and nothing
oscillates. Away from the shock, the solution agrees with the exact one to
:math:`10^{-6}`. Centered differences of the flux (right) are just as
accurate before the shock forms, but then they produce strong wiggles, which
grow until the solution blows up soon after :math:`t = 0.2`.

The complete program, including the plot, is :download:`burgers.py
<burgers.py>`. :doc:`advection_schemes` compares the schemes for linear
advection, and :doc:`../guides/upwind-and-weno` explains the operators.
