==================================
Compact Schemes on Staggered Grids
==================================

.. image:: ../images/gallery/staggered_compact.png
    :width: 600
    :align: center
    :alt: Modified wavenumbers of explicit and compact schemes on a staggered grid

On a staggered grid, derivatives are taken halfway between the points where
the function is known, as for the pressure gradient on the faces of the
cells of a flow solver. ``Diff(0, h, to="midpoints")`` does this with
explicit stencils, and with ``compact=3`` with the compact schemes of Lele
(1992): the tridiagonal scheme of sixth order is

.. math::

    \frac{9}{62} f'_{i-1} + f'_i + \frac{9}{62} f'_{i+1}
    = \frac{63}{62}\, \frac{f_{i+1/2} - f_{i-1/2}}{h}
    + \frac{17}{62}\, \frac{f_{i+3/2} - f_{i-3/2}}{3h}.

The figure shows the modified wavenumbers :math:`k_\text{eff}`, computed by
applying each operator to the waves :math:`e^{ikx}` on a periodic grid (see
:doc:`modified_wavenumber`). The legend gives the points per wavelength each
scheme needs for an error below 1 %.

The staggered schemes keep the shortest wave on the grid: at
:math:`kh = \pi`, the compact scheme of sixth order returns
:math:`k_\text{eff} h = 2.61`, while every centered scheme on the points
themselves returns zero there, which is the odd-even decoupling of
:doc:`../theory/staggered-grids`. The compact scheme of sixth order needs
3.2 points per wavelength, the explicit one of the same order 3.8, the one of
second order 12.8, and the compact scheme of sixth order on the points 3.9.

.. literalinclude:: staggered_compact.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`staggered_compact.py <staggered_compact.py>`.
:doc:`../guides/compact-fd` explains the options of the compact schemes and
:doc:`../theory/fourier-analysis` their derivation.
