=======
Gallery
=======

Two complete programs that show what a few lines of *findiff* can do. Each
one solves a time-dependent partial differential equation and writes the
animation shown above it.


Double Slit
===========

.. image:: images/double_slit.gif
    :width: 420
    :align: center
    :alt: Waves behind a double slit interfere

The wave equation :math:`u_{tt} = u_{xx} + u_{yy}` in a basin. A plane wave
arrives at the left wall and passes through two slits. Behind the wall the
two circular waves add up where crest meets crest and cancel where crest
meets trough: the interference pattern of Young's experiment.

The whole physics is in the boundary conditions. The slits are points of the
left wall whose value is prescribed as a function of time; everywhere else
on the boundary the solution is zero. The equation is of second order in
time, so the initial velocity ``v0`` is passed, and the explicit Verlet
method does the time stepping.

.. literalinclude:: gallery/double_slit.py
    :language: python
    :pyobject: simulate

The complete program, including the animation, is
:download:`double_slit.py <gallery/double_slit.py>`. See
:doc:`guides/time-dependent-pdes` for wave equations and time-dependent
boundary values.


Quantum Tunneling
=================

.. image:: images/tunneling.gif
    :width: 480
    :align: center
    :alt: A wave packet is partly reflected by a barrier and partly transmitted

The time-dependent Schrödinger equation
:math:`i\,\psi_t = -\tfrac{1}{2}\psi_{xx} + V(x)\,\psi` for a particle that
runs against a potential barrier. The barrier is higher than the energy of
the particle, so a classical particle would bounce back. The wave function
splits instead: most of it is reflected, the rest appears on the other side.

The operator has an imaginary factor and a variable coefficient, the
potential. The Crank-Nicolson method conserves the total probability, which
is one before and after the collision.

.. literalinclude:: gallery/tunneling.py
    :language: python
    :pyobject: simulate

The complete program is :download:`tunneling.py <gallery/tunneling.py>`.
See :doc:`guides/time-dependent-pdes` for complex-valued problems.
