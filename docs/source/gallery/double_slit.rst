===========
Double Slit
===========

.. image:: ../images/gallery/double_slit.gif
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

.. literalinclude:: double_slit.py
    :language: python
    :end-before: def animate(

The complete program, including the animation, is
:download:`double_slit.py <double_slit.py>`. :doc:`../guides/time-dependent-pdes` explains wave equations and time-dependent boundary values.
