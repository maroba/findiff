=====================
Waves That Leave
=====================

.. image:: ../images/gallery/absorbing_layers.png
    :width: 760
    :align: center
    :alt: Circular waves from a point source leave the grid through a PML; with u = 0 at the edges they form a standing wave pattern. The error against the exact solution is a thousandth with the PML and a tenth without. A pulse in time leaves a ten-thousandth of its energy behind with an absorbing layer and all of it without

Waves in open space leave the region of interest and never return. A grid,
however, ends, and with a condition like :math:`u = 0` at its edges every
outgoing wave is reflected back. For the point source of the Helmholtz
equation

.. math::

    \nabla^2 u + k^2 u = \delta(\mathbf{x}),

the exact solution in the plane is the outgoing circular wave
:math:`u = -\tfrac{i}{4} H_0^{(1)}(k r)`. The second panel shows what
:math:`u = 0` at the edges makes of it: a standing wave pattern with
errors of the size of the solution itself.

A **perfectly matched layer** (PML) of width 1 around the grid absorbs the
waves instead. :class:`~findiff.PML` stretches the coordinates in the
layer into the complex plane, :math:`\partial_x \to \frac{1}{s(x)}
\partial_x` with :math:`s = 1 + i\sigma(x)/k`. An outgoing wave
:math:`e^{ikx}` becomes :math:`e^{ikx}\, e^{-\int \sigma\, dx}`: it decays
in the layer, and, in the continuous problem, without any reflection at its
inner edge. ``pml.laplacian(k)`` is the stretched Laplacian:

.. literalinclude:: absorbing_layers.py
    :language: python
    :pyobject: helmholtz

Outside the layer (dashed square), the first panel shows the clean circular
wave. Its error against the exact solution, third panel, is about
:math:`10^{-3}` and grows slowly with the distance: that is the phase error
of the second order differences, which falls with :math:`h^2`, not a
reflection. With :math:`u = 0` at the edges the error is a hundred times
larger.

**In time**, the wave equation :math:`u_{tt} = \nabla^2 u` gets a damping
term in the same layer, :math:`u_{tt} = \nabla^2 u - \gamma u_t` with
:math:`\gamma = 2c\sigma` from ``pml.damping()``:

.. literalinclude:: absorbing_layers.py
    :language: python
    :pyobject: pulse

The last panel follows the energy of a ring-shaped pulse inside the dashed
square. Once the pulse has crossed the layer, about :math:`3 \cdot 10^{-4}`
of the energy remains, and it keeps leaving; with :math:`u = 0` at the edges
the pulse comes back with all its energy. Such a damping layer is not
perfectly matched: the change of the damping reflects a little, the more
the longer the waves are compared with the layer. Layers several
wavelengths wide and a moderate nominal reflection, here
``reflection=1e-3``, work best.

The complete program, including the plot, is :download:`absorbing_layers.py
<absorbing_layers.py>`. :doc:`../guides/time-dependent-pdes` and
:doc:`../guides/solving-pdes` explain how to use the layers,
:doc:`../theory/time-dependent` how they work.
