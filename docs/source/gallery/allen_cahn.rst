================
Phase Separation
================

.. image:: ../images/gallery/allen_cahn.png
    :width: 760
    :align: center
    :alt: A noisy mixture separates into red and blue regions at three times, and its free energy falls in the same way for IMEX with 160 steps and RK4 with 800 steps

The Allen-Cahn equation

.. math::

    u_t = \varepsilon^2 \nabla^2 u + u - u^3

describes the separation of a mixture into two phases, :math:`u = 1` and
:math:`u = -1`. Starting from small random values, regions of either phase
form, and then the interfaces between them, of width about
:math:`\varepsilon`, shorten and straighten: small regions shrink and
vanish. The free energy

.. math::

    E(u) = \int \frac{\varepsilon^2}{2} |\nabla u|^2 + \frac{(1 - u^2)^2}{4}
    \, dx

decreases all the time.

The equation has two parts of a different nature. The diffusion is linear
and *stiff*: its largest eigenvalue is :math:`8 \varepsilon^2 / h^2`, so
explicit methods need time steps below about :math:`h^2 / (4\varepsilon^2)`.
The reaction :math:`u - u^3` is nonlinear but not stiff. An
**implicit-explicit (IMEX)** method treats the diffusion implicitly, which
costs only linear systems with a fixed matrix, and the reaction explicitly,
which costs no Newton iterations. Pass the linear part as the operator and
the rest as ``explicit``:

.. literalinclude:: allen_cahn.py
    :language: python
    :end-before: def plot(

On the periodic grid of 200 × 200 points, ``imex-rk2`` takes 160 steps of
:math:`\Delta t = 0.25`; RK4 needs 800 steps for stability. The free
energies of both agree within 1.3 % over the whole time, a difference that
comes from the moments when small regions vanish slightly earlier or later.
For fine grids the gap grows: halving :math:`h` costs RK4 four times as many
steps, but IMEX no more than before.

The complete program, including the plot, is :download:`allen_cahn.py
<allen_cahn.py>`. :doc:`../guides/time-dependent-pdes` describes the IMEX
methods, and :doc:`../theory/time-dependent` how they work.
