================================
Heat Flow Through a Layered Wall
================================

.. image:: ../images/gallery/layered_wall.png
    :width: 700
    :align: center
    :alt: The temperature in a wall of brick, insulation and render, and the errors of three averages of the conductivity

A house wall of 24 cm brick, 12 cm insulation and 2 cm render separates
20 °C inside from −10 °C outside. In the steady state, the temperature solves

.. math::

   \frac{d}{dx}\left(k \frac{du}{dx}\right) = 0,

where the thermal conductivity :math:`k` jumps from 0.8 W/(m K) in the brick
to 0.035 W/(m K) in the insulation, by a factor of 23. The heat flux
:math:`-k\,u'` is the same in all layers, so the temperature is piecewise
linear and falls mostly in the insulation. The wall loses
:math:`30\,\text{K} / \sum_j d_j/k_j = 8.0` W per square meter.

:class:`~findiff.DivGrad` discretizes :math:`(k u')'` in conservative form:
the flux is computed at the midpoints between the grid points, with the
conductivity there, and its difference at the grid points. How the
conductivity gets to the midpoints decides the accuracy:

- the arithmetic mean of the two neighboring grid values,
  ``DivGrad(k, h=h)``, lets a midpoint next to the insulation conduct as if
  it were half brick. On 20 grid points, the temperatures are off by up to
  4 °C, and the heat flux by 16%;
- the harmonic mean, ``DivGrad(k, h=h, average="harmonic")``, adds the
  thermal resistances :math:`1/k` instead, as for layers in series. The heat
  flux is right to 0.03%, the temperatures are still off by 2 °C, because
  the layer boundaries do not lie on midpoints;
- the mean of :math:`1/k` over each cell between two grid points,
  given as one array of midpoint values per axis, ``DivGrad([k_mid], h=h)``,
  gives the exact temperatures at the grid points, wherever the layer
  boundaries are: in 1D, the flux between two grid points is exactly their
  temperature difference divided by the resistance of the cell.

The arithmetic and the harmonic mean converge with only about first order,
because the coefficient is not smooth.

.. literalinclude:: layered_wall.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`layered_wall.py <layered_wall.py>`.
:doc:`../guides/conservative-form` explains ``DivGrad`` and the conservative
forms of convection, and :doc:`ground_temperature` shows the heat equation in
time.
