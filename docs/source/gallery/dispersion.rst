====================
Numerical Dispersion
====================

.. image:: ../images/gallery/dispersion.gif
    :width: 540
    :align: center
    :alt: A wave packet advected once around a periodic grid by three schemes

The advection equation :math:`u_t = -u_x` moves everything to the right with
speed one. On a periodic grid of length :math:`2\pi`, a wave packet should keep
its shape and be back at its start after the time :math:`2\pi`. The gray curve
is this exact solution, the colored curves are computed with
``TimeDependentPDE`` and the classical Runge-Kutta method, for three
discretizations of :math:`u_x`.

The packet is made of waves with about 11 grid points per wavelength. A finite
difference scheme replaces their wavenumber :math:`k` by a smaller modified
wavenumber :math:`k_\text{eff}` (see :doc:`modified_wavenumber`), and the speed
of the packet, the group velocity, becomes :math:`dk_\text{eff}/dk` instead of
one. For the second order scheme it is :math:`\cos kh = 0.83`: after one period
the packet lags behind by more than one unit of length and has fallen apart
into a train of wiggles, with an error as large as the packet itself. The
sixth order scheme lags by 0.02 and has an error of 0.09; the compact scheme of
the same order lags by 0.002, with an error of 0.008.

.. literalinclude:: dispersion.py
    :language: python
    :end-before: def animate(

The complete program, including the animation, is
:download:`dispersion.py <dispersion.py>`. :doc:`../theory/fourier-analysis`
explains dispersion, :doc:`../guides/time-dependent-pdes` the time stepping and
:doc:`../guides/compact-fd` the compact schemes.
