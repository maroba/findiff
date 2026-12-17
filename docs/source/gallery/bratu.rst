=====================================
A Nonlinear Problem: Bratu's Equation
=====================================

.. image:: ../images/gallery/bratu.png
    :width: 760
    :align: center
    :alt: The two solution branches of the Bratu problem, the two solutions for one parameter, and the residuals of Newton's method

The Bratu problem

.. math::

    u'' + \lambda e^u = 0, \qquad u(0) = u(1) = 0,

models, among other things, the ignition of a combustible material: the
term :math:`\lambda e^u` is heat released by a reaction that speeds up with
the temperature :math:`u`. For :math:`\lambda < 3.5138` it has two
solutions, a cool one and a hot one; above that value, it has none, and the
material ignites. The exact solutions are

.. math::

    u(x) = -2 \log \frac{\cosh((x - \tfrac12)\,\theta/2)}{\cosh(\theta/4)},
    \qquad \theta = \sqrt{2\lambda}\,\cosh(\theta/4),

one for each of the two roots :math:`\theta`. ``NonlinearPDE`` solves the
equation with Newton's method. Which of the two solutions it finds depends
on the initial guess: zero leads to the lower one, a large parabola to the
upper one. Once one solution is known, it is a good initial guess for a
slightly different :math:`\lambda`: so the program follows both branches
from :math:`\lambda = 0.25` to :math:`3.45`, close to the turning point:

.. literalinclude:: bratu.py
    :language: python
    :end-before: def plot(

On the left, the dots are the solutions of *findiff* on 101 points and the
black curves the exact ones: the largest error is :math:`2.5\cdot10^{-4}`
on the lower branch and :math:`5.6\cdot10^{-4}` on the upper branch, both
of second order like the stencil of ``u''``. In the middle are the two
solutions for :math:`\lambda = 0.85`.

On the right are the norms of the residuals of Newton's method at
:math:`\lambda = 1`: once the iterates are close to a solution, the number
of correct digits doubles in each step, until the rounding errors of the
matrix are reached. That is the quadratic convergence of Newton's method,
which needs the exact Jacobian, here the operator
``d2 + lam * np.exp(u) * Identity()``. Without ``jacobian``, *findiff*
approximates it by finite differences, with the same result. From the far
initial guess, the first steps are damped, so the residual does not grow.

The complete program, including the plot, is :download:`bratu.py
<bratu.py>`. :doc:`../guides/nonlinear-problems` shows how to set up
nonlinear problems, and :doc:`../theory/nonlinear-problems` explains
Newton's method and the Jacobian.
