===================================
A Periodic Peak on a Clustered Grid
===================================

.. image:: ../images/gallery/periodic_peak.png
    :width: 760
    :align: center
    :alt: A narrow periodic peak, two grids, and the errors of the derivative on both

The periodic function :math:`f(x) = e^{10(\cos x - 1)}` has a peak of width
about 0.5 at :math:`x = 0` and is almost zero on the rest of the period
:math:`2\pi`. A uniform grid spends most of its points where nothing
happens. The mapping :math:`x = \xi - 0.5 \sin\xi` of a uniform grid in
:math:`\xi` puts twice as many points per length near the peak as the
uniform grid, and three times as many as far from it. It is periodic
itself: the grid repeats with the period :math:`2\pi`.

``Diff`` takes the coordinates and the ``period``:

.. literalinclude:: periodic_peak.py
    :language: python
    :start-after: return np.linspace(-np.pi, np.pi, n, endpoint=False)
    :end-before: def plot(

With 40 points and ``acc=4``, the largest error of the derivative is
:math:`4.5 \cdot 10^{-3}` on the clustered grid and
:math:`3.1 \cdot 10^{-2}` on the uniform one. Both converge with the
accuracy order, but the clustered grid needs about 40 % fewer points for
the same error. The stencils wrap around at the ends of the period like on
a uniform periodic grid, so there is no boundary and no one-sided stencil.

The complete program, including the plot, is :download:`periodic_peak.py
<periodic_peak.py>`. :doc:`../guides/grids` explains periodic non-uniform
grids, and :doc:`boundary_layer` shows the same effect at a boundary.
