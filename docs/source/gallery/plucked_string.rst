================
A Plucked String
================

.. image:: ../images/gallery/plucked_string.gif
    :width: 520
    :align: center
    :alt: Animation of a plucked string over one period, with the error below

A string of length one, fixed at both ends, is pulled up at :math:`x = 0.3`
and let go. Its displacement solves the wave equation
:math:`u_{tt} = u_{xx}`, a problem of second order in time:
``TimeDependentPDE`` takes the initial velocity ``v0``, here zero, and the
Störmer-Verlet method integrates it.

The exact solution goes back to d'Alembert: the initial shape splits into two
halves that travel to the left and to the right and are reflected at the ends
with the opposite sign. Each half carries a kink, which runs along the string
and is never smoothed out. After one period, at :math:`t = 2`, the string is
back in its initial shape.

The kinks are hard for any finite difference scheme, because the derivatives
jump there. The scheme moves short waves slightly slower than long ones, so
small ripples trail behind each kink; they are the error shown in the lower
panel, at most 2 % of the amplitude. Smaller time steps do not help, the
error comes from the grid.

.. literalinclude:: plucked_string.py
    :language: python
    :end-before: def animate(

There is a curious exception. With the time step equal to the grid spacing,
``simulate(courant=1)``, the errors of space and time cancel exactly for this
equation, and the computed string agrees with d'Alembert's solution to
:math:`10^{-13}`, kinks included. This works only in one dimension and only
for the second order stencil (with ``acc=4`` this time step is even unstable),
but it shows that the errors of a scheme are not
always independent. The complete program, including the animation, is
:download:`plucked_string.py <plucked_string.py>`.
:doc:`../guides/time-dependent-pdes` explains problems of second order in
time, :doc:`../theory/time-dependent` the stability of the time step, and
:doc:`double_slit` shows the wave equation in two dimensions.
