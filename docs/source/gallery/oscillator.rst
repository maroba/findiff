===============================================
A Driven Oscillator as a Boundary Value Problem
===============================================

.. image:: ../images/gallery/oscillator.png
    :width: 640
    :align: center
    :alt: The solution of a driven oscillator and the error of second and fourth order

The ordinary differential equation

.. math::

   u'' - u' + 5\,u = \cos 2t, \qquad u(0) = 0, \quad u(10) = 1

describes an oscillator driven by an external force. The term :math:`-u'` is a
negative friction that feeds energy into the oscillation, which is why the
amplitude grows. Unlike an initial value problem, the solution is fixed by its
values at both ends of the interval. Written with *findiff*, the differential
operator is one line, the two boundary values are two more, and ``PDE.solve``
returns the solution on the whole grid at once.

The exact solution is known, so the error can be measured. With 300 grid
points, the second order operator is off by 3.7 at the largest values of about
100. The same grid with ``acc=4`` brings the error down to 0.003, a thousand
times less, at practically the same cost.

.. literalinclude:: oscillator.py
    :language: python
    :end-before: def plot(

The complete program, including the exact solution and the plot, is
:download:`oscillator.py <oscillator.py>`. :doc:`../guides/solving-pdes` explains
boundary value problems.
