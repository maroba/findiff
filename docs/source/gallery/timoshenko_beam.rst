============
A Thick Beam
============

.. image:: ../images/gallery/timoshenko_beam.png
    :width: 700
    :align: center
    :alt: The deflection of a thick steel beam with and without shear, and the ratio of the deflections for several slendernesses

A beam under a load bends. The Euler-Bernoulli theory of beams assumes that
the cross sections stay perpendicular to the axis of the beam, so that their
rotation is the slope :math:`w'` of the deflection, and gives
:math:`EI\, w'''' = q`. This holds for slender beams. In a thick beam, the
cross sections also shear, and their rotation :math:`\theta` differs from
:math:`w'`. The theory of Timoshenko (1921) has two equations for the two
fields,

.. math::

   \kappa G A\, (w'' - \theta') = -q, \qquad
   E I\, \theta'' + \kappa G A\, (w' - \theta) = 0,

with Young's modulus :math:`E`, the shear modulus :math:`G`, the area
:math:`A` and the second moment of area :math:`I` of the cross section, and
the shear correction factor :math:`\kappa = 5/6` of a rectangle. In
*findiff*, the system is one :class:`~findiff.BlockOperator` with a row for
each equation and a column for each field, see ``solve`` in the program
below.

A simply supported beam rests on its ends: there, the deflection is zero,
:math:`w = 0`, and there is no bending moment, :math:`\theta' = 0`. These
are one Dirichlet condition for :math:`w` and one Neumann condition for
:math:`\theta` at each end.

The left picture shows a steel beam of length 1 m and height 33 cm under a
load of 10 kN/m. The shear adds 28% to the deflection of the
Euler-Bernoulli theory. The exact solution is a polynomial of degree four,
which the derivatives of accuracy order 4 reproduce to rounding errors. The
right picture shows the deflection at midspan relative to that of the
Euler-Bernoulli theory: the shear matters for short beams and fades like
:math:`(\text{height}/\text{length})^2`.

.. literalinclude:: timoshenko_beam.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`timoshenko_beam.py <timoshenko_beam.py>`.
:doc:`../guides/systems-of-pdes` explains block operators and systems of
equations.
