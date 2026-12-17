===========
Slow Fronts
===========

.. image:: ../images/gallery/stiff_integrators.png
    :width: 760
    :align: center
    :alt: Five fronts of the Allen-Cahn equation vanish in pairs at times 1.7, 520 and 3100; the stiff integrators of SciPy need fewer than 3400 evaluations up to time 30000, the explicit ones 35000 to 62000 up to time 200

In one dimension, the Allen-Cahn equation

.. math::

    u_t = \varepsilon^2 u_{xx} + u - u^3

keeps fronts between :math:`u = 1` and :math:`u = -1` for a very long
time. Two neighbouring fronts at distance :math:`d` attract each other with
a force that falls like :math:`e^{-\sqrt{2}\, d / \varepsilon}`, so they move
very slowly until they come close and annihilate in a short burst. With
:math:`\varepsilon = 0.03` and five fronts, the left panel shows three such
events: at :math:`t \approx 1.7`, 520 and 3100 (note the logarithmic time
axis). After the last one, nothing happens any more.

Such problems call for **adaptive time steps**: large while the fronts
creep, small when they meet. The integrators of SciPy's
``scipy.integrate.solve_ivp`` choose their steps by estimating the error of
each step, and ``TimeDependentPDE`` takes them as methods. With
``store_every=1`` the solution is returned at the times of ``t``, which
here are spaced logarithmically; the integrators choose their own steps in
between:

.. literalinclude:: stiff_integrators.py
    :language: python
    :end-before: def plot(

The right panel counts the evaluations of the right hand side. The
**stiff** integrators BDF, Radau and LSODA solve linear systems with the
Jacobian, here given as a findiff operator, and are stable for any step
size. They reach :math:`t = 30\,000` with 1815 (BDF), 3395 (Radau) and
1644 (LSODA) evaluations, most of them in the early phase and around the
three events; in between, the steps become very large.
The **explicit** integrators RK45, DOP853 and RK23 are stable only for
steps below about :math:`h^2 / (2\varepsilon^2)` and need 62 000, 55 000
and 35 000 evaluations just to reach :math:`t = 200`. Their effort grows
linearly with time; at :math:`t = 30\,000` it would be about 150 times
larger. Their adaptive steps follow stability, not accuracy.

The complete program, including the plot, is :download:`stiff_integrators.py
<stiff_integrators.py>`. :doc:`../guides/time-dependent-pdes` lists the
integrators, and :doc:`../theory/time-dependent` explains how the boundary
conditions enter them.
