=================
Stability Regions
=================

.. image:: ../images/gallery/stability_regions.png
    :width: 700
    :align: center
    :alt: Stability regions of forward Euler and RK4 with the eigenvalues of diffusion and advection

``TimeDependentPDE`` uses the method of lines: in space, the differential
operator becomes a matrix; in time, a method for ordinary differential
equations advances the grid values. One step multiplies a mode with eigenvalue
:math:`\lambda` of the matrix by a factor :math:`R(dt\,\lambda)`, which is
:math:`1 + z` for forward Euler and the Taylor polynomial of :math:`e^z` up to
:math:`z^4` for RK4. The method is stable if :math:`|R(dt\,\lambda)| \le 1`
for every eigenvalue: all points :math:`dt\,\lambda` must lie in the shaded
stability region.

**Diffusion** :math:`u_t = D\,u_{xx}` has negative real eigenvalues down to
almost :math:`-4D/h^2`. Forward Euler is stable on the real axis from
:math:`-2` to :math:`0`, so it needs :math:`dt \le h^2/(2D)`;
:func:`findiff.analysis.stable_time_step` computes this limit for any
operator, grid and method. With :math:`0.9` times this step, all eigenvalues lie in the blue disk; with
:math:`1.25` times, the fastest modes lie outside and grow. RK4 reaches
:math:`-2.79` on the real axis and is still stable with the larger step. The
limit falls with :math:`h^2`: halving the grid spacing takes four times as
many steps.

**Advection** :math:`u_t = -c\,u_x` with central differences on a periodic
grid has purely imaginary eigenvalues, up to :math:`\pm i\,c/h`. The disk of
forward Euler touches the imaginary axis only at zero, so forward Euler is
unstable for every time step, however small. RK4 covers the imaginary axis up
to :math:`\pm 2.83\,i` and is stable for Courant numbers :math:`c\,dt/h` up to
2.83: stable with 1, unstable with 3.

Backward Euler and Crank-Nicolson are stable in the whole left half-plane
(A-stable), so diffusion and advection are stable with them for any time step;
the step only limits the accuracy. findiff estimates the largest eigenvalue
before an explicit method starts and warns if the step is too large. The
stability functions :math:`R` are available as
:func:`findiff.analysis.stability_function`, and :doc:`../guides/analysis`
explains the tools for the stability analysis.

.. literalinclude:: stability_regions.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`stability_regions.py <stability_regions.py>`.
:doc:`../guides/time-dependent-pdes` explains how to choose the time step and
:doc:`../theory/time-dependent` the method of lines.
