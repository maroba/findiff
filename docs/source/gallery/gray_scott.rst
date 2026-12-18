=======================
Patterns from Chemistry
=======================

.. image:: ../images/gallery/gray_scott.gif
    :width: 600
    :align: center
    :alt: Animation: five seeds grow into dividing spots on the left and into a labyrinth of stripes on the right

Two chemicals diffuse in a thin layer and react with each other. The
substrate :math:`u` is fed from a reservoir at the rate :math:`F`; the
autocatalyst :math:`v` turns it into more of itself, :math:`u + 2v \to 3v`,
and decays at the rate :math:`F + k`. The Gray-Scott model describes this
by two coupled equations,

.. math::

   u_t = D_u \nabla^2 u - u v^2 + F (1 - u), \qquad
   v_t = D_v \nabla^2 v + u v^2 - (F + k)\, v.

The substrate diffuses twice as fast as the catalyst, and this difference
turns a uniform state into patterns (Turing, 1952). Pearson (1993) showed
how many different patterns the two parameters :math:`F` and :math:`k`
produce. The animation starts from the same five square seeds of
:math:`v` for two pairs of parameters. On the left, the seeds grow into
spots that divide again and again until they fill the layer. On the right,
they grow into a labyrinth of stripes.

In *findiff*, the diffusion is one :class:`~findiff.BlockOperator` with a
Laplacian for each field. The reaction is a function of the two fields and
the ``explicit`` term of :class:`~findiff.TimeDependentPDE`, see ``solve``
in the program below. The grid has 96 points along each axis and is
periodic, so no boundary conditions are needed (``None``). With the
diffusion constants of Pearson, :math:`D_u = 2 \cdot 10^{-5}` and
:math:`D_v = 10^{-5}`, and a grid spacing of :math:`2.5/128`, the explicit
Euler method is stable with time steps of 1; it takes 10 000 of them, which
take a few seconds.

.. literalinclude:: gray_scott.py
    :language: python
    :end-before: def animate(

The complete program, including the animation, is
:download:`gray_scott.py <gray_scott.py>`. The guide
:doc:`../guides/time-dependent-pdes` explains time-dependent systems.
