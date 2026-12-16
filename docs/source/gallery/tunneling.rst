=================
Quantum Tunneling
=================

.. image:: ../images/gallery/tunneling.gif
    :width: 420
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

.. literalinclude:: tunneling.py
    :language: python
    :end-before: def animate(

The complete program, including the animation, is
:download:`tunneling.py <tunneling.py>`. :doc:`../guides/time-dependent-pdes` explains complex-valued problems.
