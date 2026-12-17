=============
Flux Limiters
=============

.. image:: ../images/gallery/flux_limiters.png
    :width: 760
    :align: center
    :alt: Four flux limiters in Sweby's diagram, and a square pulse and a bump advected with them

A TVD scheme reconstructs the solution between grid points with a straight
line whose slope a *flux limiter* :math:`\phi(r)` reduces near jumps and
extrema, so that no new maxima or minima appear. The limiter is a function
of the ratio :math:`r` of consecutive differences, and it has to stay in the
region on the left (Sweby's diagram) for the scheme to be TVD; in the darker
part, the scheme is of second order where the solution is smooth. Here the
four limiters of ``TVD`` advect a square pulse and a smooth bump once around
a periodic domain, :math:`u_t + u_x = 0`, with 200 grid points and
``ssprk3`` time steps at the Courant number 0.4, together with ``ENO`` and
``WENO``:

.. literalinclude:: flux_limiters.py
    :language: python
    :end-before: def plot(

The mean errors after one period, on the half of the domain with the
square pulse and on the half with the bump, and the range of the solution:

.. list-table::
    :header-rows: 1

    * - scheme
      - square pulse
      - bump
      - min, max
    * - TVD, ``minmod``
      - 0.080
      - 0.023
      - 0, 1
    * - TVD, ``van Leer``
      - 0.053
      - 0.011
      - 0, 1
    * - TVD, ``MC``
      - 0.047
      - 0.008
      - 0, 1
    * - TVD, ``superbee``
      - 0.018
      - 0.011
      - 0, 1
    * - ENO3
      - 0.051
      - 0.002
      - 0, 1
    * - WENO5
      - 0.036
      - 0.0001
      - −0.0004, 1.0004

All TVD schemes keep the solution between 0 and 1. ``minmod``, the lower
edge of the second order region, is the most careful: it smears the jumps
over the most points and cuts the top of the bump, because at a maximum
every TVD scheme falls back to first order. ``superbee``, the upper edge,
keeps the jumps sharpest, but it steepens everything: the bump gets steep
flanks and a flat top, and its error is no smaller than with ``van Leer``.
``MC`` and ``van Leer`` lie in between and are the usual choices.

ENO and WENO do not fall back to first order at the top of the bump. ENO3
is about as good as the TVD schemes at the jumps and much better on the
bump. WENO5, of fifth order, is the most accurate on both, at the price of
over- and undershoots of a few ten-thousandths at the jumps: where the
solution must not leave its bounds at all, as concentrations that must not
become negative, a TVD scheme is the safe choice.

The complete program, including the plot, is :download:`flux_limiters.py
<flux_limiters.py>`. :doc:`../guides/upwind-and-weno` shows how to use the
schemes, :doc:`../theory/upwind-schemes` derives the TVD region, and
:doc:`advection_schemes` compares them with linear schemes.
