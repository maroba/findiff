===================================
The Electric Field of Three Charges
===================================

.. image:: ../images/gallery/field_lines.png
    :width: 640
    :align: center
    :alt: Field lines of three charges on top of their potential

The electric field is the negative gradient of the potential,
:math:`\vec E = -\nabla \varphi`. The potential of two positive charges and
one negative charge is given on a grid of 201 × 201 points. The gradient
operator returns an array of shape ``(2, 201, 201)`` with the two components
of the field.

The colors show the potential, red where it is positive and blue where it is
negative; the lines follow the field from the positive charges to the
negative one. The same three lines of code turn any potential into its
field: a height into a slope, a pressure into a force, a temperature into a
heat flux.

.. literalinclude:: field_lines.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`field_lines.py <field_lines.py>`. :doc:`../guides/vector-calculus` explains the gradient operator.
