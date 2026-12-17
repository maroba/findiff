=========
Filtering
=========

.. image:: ../images/gallery/filtering.png
    :width: 760
    :align: center
    :alt: Transfer functions of four filters, and the Burgers equation with and without a filter

Central differences and compact schemes do not damp any wave. In nonlinear
problems, the waves that are too short for the grid pile up until the
solution blows up. Here this happens with the viscous Burgers equation

.. math::

    u_t + u u_x = \nu u_{xx}, \qquad \nu = 0.002,

on a periodic domain, starting from :math:`u = 0.5 + \sin 2\pi x`. The
solution steepens into a front a few thousandths wide, less than the grid
spacing :math:`1/128 \approx 0.008`. The derivatives are
compact of sixth order, the time steps RK4:

.. literalinclude:: filtering.py
    :language: python
    :start-after: NU = 0.002
    :end-before: FILTERS =

**Left:** the transfer functions :math:`T(\omega)` of four filters, the
factor by which they multiply a wave with :math:`\omega = kh`. All remove the
shortest wave (:math:`\omega = \pi`) and keep the long ones. The order
``acc`` decides how flat :math:`T` is near 0, ``alpha`` where it drops:
at :math:`\omega = \pi/2`, four points per wavelength, the filter with
``acc=8, alpha=0.45`` keeps 99.4 % of the wave, the explicit one
(``alpha=0``) 93.7 %.

**Middle:** without a filter, short waves have grown behind the front at
:math:`t = 0.25`. Shortly after, at :math:`t \approx 0.28`, the solution
blows up.

**Right:** with the filter ``Filter(0, acc=8, alpha=0.45, periodic=True)``
after every time step, the run reaches :math:`t = 0.5`, and the solution
differs from the one on 1024 points (black) by at most 0.034, at the front
itself. On 1024 points, the front is resolved and no filter is needed. The
only difference between the two runs on 128 points is the argument
``filter`` of ``solve``.

The filter does not make the front sharper than the grid allows; it keeps
the computation going, with the error of the under-resolved front confined
to the front. For shocks without viscosity, the :doc:`WENO scheme <burgers>`
is the better tool.

The complete program, including the plot, is :download:`filtering.py
<filtering.py>`. :doc:`../guides/filters` explains the filter and
:doc:`../theory/filters-and-mehrstellen` how it is constructed.
