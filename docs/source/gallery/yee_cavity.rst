================
Light in a Box
================

.. image:: ../images/gallery/yee_cavity.gif
    :width: 420
    :align: center
    :alt: Animation of an electromagnetic pulse in a metal box with a metal post

A pulse of light in a box with metal walls and a metal post. In two
dimensions, a wave with the electric field :math:`E_z` along :math:`z` and
the magnetic field :math:`(H_x, H_y)` in the plane solves Maxwell's equations

.. math::

   \frac{\partial H_x}{\partial t} = -\frac{\partial E_z}{\partial y}, \qquad
   \frac{\partial H_y}{\partial t} = \frac{\partial E_z}{\partial x}, \qquad
   \frac{\partial E_z}{\partial t} = \frac{\partial H_y}{\partial x}
   - \frac{\partial H_x}{\partial y}

in units with the speed of light :math:`c = 1`. The scheme of Yee (1966), the
basis of most electromagnetic simulations, puts the fields on a staggered
grid: :math:`E_z` on the grid points, :math:`H_x` halfway between them in
:math:`y` and :math:`H_y` halfway in :math:`x`. Every derivative in the
equations then takes a field from where it lives to where the other field
lives. The time steps are staggered as well: :math:`H` is updated half a step
before :math:`E` (leapfrog). On metal, :math:`E_z = 0`.

.. literalinclude:: yee_cavity.py
    :language: python
    :pyobject: simulate

The magnetic field has no sources, :math:`\nabla\cdot\mathbf{H} = 0`, and the
scheme keeps it so: the divergence of the updates of :math:`H_x` and
:math:`H_y` is :math:`-\partial_x\partial_y E_z + \partial_y\partial_x E_z`,
and the two discrete derivatives along different axes commute exactly. During
the whole run, the divergence of :math:`H` stays below
:math:`10^{-13}`.

The accuracy of the scheme can be checked with the lowest mode of the empty
box, :math:`E_z = \sin(\pi x)\sin(\pi y)`, which oscillates with the angular
frequency :math:`\omega = \pi\sqrt 2`. ``mode_frequency`` measures it in the
simulation. The scheme has its own dispersion relation,

.. math::

   \left(\frac{2}{\Delta t}\sin\frac{\omega\,\Delta t}{2}\right)^2
   = 2\left(\frac{2}{h}\sin\frac{\pi h}{2}\right)^2,

and the measured frequency agrees with it to :math:`10^{-8}`. It is lower
than :math:`\pi\sqrt 2` by :math:`1.3\cdot 10^{-4}` of its value on
:math:`41 \times 41` points, and by a quarter of that on
:math:`81 \times 81` points: second order in the grid spacing.

The complete program, including the animation, is :download:`yee_cavity.py
<yee_cavity.py>`. :doc:`../guides/staggered-grids` explains the operators on
staggered grids, and :doc:`double_slit` solves the wave equation for a single
field.
