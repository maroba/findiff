================
A Rod Cools Down
================

.. image:: ../images/gallery/heat_equation.png
    :width: 640
    :align: center
    :alt: Temperature profiles of a cooling rod at five times

The temperature of a rod whose ends are held at zero solves the heat equation
:math:`u_t = D\,u_{xx}`. ``TimeDependentPDE`` solves it with the method of
lines: *findiff* discretizes the right-hand side in space, and a time stepper,
here Crank-Nicolson, integrates the result in time.

The initial profile is the sum of two sine modes. Each mode keeps its shape
and decays exponentially, at a rate proportional to the square of its wave
number. The mode with five times the wave number therefore decays 25 times
faster: the wiggles are gone after about a time of one, and the smooth hump
that remains fades slowly. The computed profiles agree with the exact solution
to :math:`10^{-4}`.

.. literalinclude:: heat_equation.py
    :language: python
    :end-before: def plot(

With ``store_every`` the solver returns the solution at intermediate times, not
only the last one. The same works in two or three dimensions with the
``Laplacian`` as the operator. The complete program, including the plot, is
:download:`heat_equation.py <heat_equation.py>`.
:doc:`../guides/time-dependent-pdes` explains the time steppers and how to
choose the time step.
