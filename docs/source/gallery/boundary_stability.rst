=========================
Stability at the Boundary
=========================

.. image:: ../images/gallery/boundary_stability.png
    :width: 760
    :align: center
    :alt: Eigenvalues of the second derivative for two boundary treatments and an exploding heat equation

In a time-dependent problem, the eigenvalues of the spatial operator decide
the fate of the solution. In the heat equation :math:`u_t = u_{xx}`, a mode
with eigenvalue :math:`\lambda` of the discrete second derivative changes like
:math:`e^{\lambda t}`. With :math:`u = 0` at both ends, the exact eigenvalues
are :math:`-\pi^2 n^2`: negative and real, so every mode decays.

The left panel shows the eigenvalues of ``Diff(0, dx, acc=acc) ** 2`` on 51
grid points, times :math:`dx^2`. For ``acc=2`` they are negative and real, as
they should be. The one-sided stencils at the boundary, which keep the
accuracy order up to the edge of the grid, move a few of them into the complex
plane: for ``acc=4`` to :math:`\pm 1.46\,i` with a negative real part, for
``acc=6`` to :math:`1.92 \pm 2.67\,i` and for ``acc=8`` to
:math:`4.81 \pm 5.54\,i`, with a positive real part. These modes grow. The
scaled eigenvalues hardly depend on the grid, so the growth rate rises like
:math:`1/dx^2` when the grid gets finer.

The right panel solves the heat equation with ``acc=6`` and Crank-Nicolson
steps. With the one-sided stencils, the error grows from the start and by
more than nine orders of magnitude between :math:`t = 0.01` and
:math:`t = 0.015`. Complex eigenvalues are harmless for the heat equation as
long as their real part is negative, but they make problems of second order
in time unstable: the wave equation already explodes with ``acc=4``.

``boundary="centered"`` uses the widest centered stencil that fits near the
boundary instead. Its eigenvalues (middle panel) stay negative and real for
every accuracy order, and the error of the heat equation stays at
:math:`7 \cdot 10^{-8}`. The price is a lower order at the points next to the
boundary; :doc:`error_along_grid` shows how much. findiff checks the spectrum
when a time-dependent problem is set up and warns if it is unstable.

.. literalinclude:: boundary_stability.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`boundary_stability.py <boundary_stability.py>`.
:doc:`../guides/time-dependent-pdes` explains the time steppers and
:doc:`../theory/boundaries` the boundary stencils.
