===================================
The Daily Temperature in the Ground
===================================

.. image:: ../images/gallery/ground_temperature.png
    :width: 700
    :align: center
    :alt: Temperature profiles in the ground and the daily temperature at four depths

The surface of the ground warms up by day and cools down at night. Below the
surface, heat moves by conduction, and the temperature :math:`u(z, t)` solves
the heat equation :math:`u_t = D\,u_{zz}`. Here the surface swings by
:math:`\pm 10` °C around 15 °C and is warmest at 2 pm. In *findiff*, a
boundary value that changes in time is a function of time:
``bc[0] = surface``.

The daily cycle enters the ground as a damped wave. After a few days the
ground has forgotten its initial temperature, and the solution approaches

.. math::

   u = \bar u + A\, e^{-z/d} \cos\!\left(\omega t - \frac{z}{d}\right),
   \qquad d = \sqrt{2D/\omega},

where :math:`\omega` is the angular frequency of one day. For moist soil,
:math:`D = 5 \cdot 10^{-7}` m²/s, the damping depth :math:`d` is 11.7 cm. The
swing falls from 10 °C at the surface to 4.3 °C at 10 cm and 0.8 °C at 30 cm,
and below 54 cm it is less than one percent of its value at the surface. The
peak comes later with depth, by 3¼ hours every 10 cm: at 30 cm the ground is
warmest shortly before midnight. On the tenth day, the computed temperatures
agree with this solution to 0.005 °C.

.. literalinclude:: ground_temperature.py
    :language: python
    :end-before: def plot(

The same physics, with the cycle of a year instead of a day, explains why
cellars stay cool in summer. The damping depth is larger by a factor
:math:`\sqrt{365} \approx 19`, 2.2 m, and at a depth of 3 m the warmest time
of the year comes two and a half months late. The complete program, including the plot, is
:download:`ground_temperature.py <ground_temperature.py>`.
:doc:`../guides/time-dependent-pdes` explains time-dependent boundary values,
and :doc:`heat_equation` shows the heat equation with fixed boundary values.
