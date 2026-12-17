=======================
Advection and Diffusion
=======================

.. image:: ../images/gallery/advection_diffusion.png
    :width: 640
    :align: center
    :alt: Steady concentration profiles for three Peclet numbers

A substance is carried along by a flow of speed :math:`v` and spreads by
diffusion with coefficient :math:`D`. The steady concentration solves

.. math::

   D\,u'' - v\,u' = 0.

It is held at :math:`u = 1` at the inlet. At the outlet, the Robin condition
:math:`u + \tfrac{D}{v}\,u' = 0` describes a substance that leaves with the
flow. *findiff* takes a Robin condition :math:`\alpha u + \beta u' = g` as the
tuple ``(alpha, Diff(...), beta, g)``.

The ratio :math:`v/D`, the Péclet number, decides the shape. Where diffusion
dominates, the concentration falls gently over the whole interval. Where the
flow dominates, the concentration stays at one and drops in a thin layer at
the outlet. For :math:`v/D = 50` the layer is only a few grid points wide, and
the error grows from :math:`10^{-5}` to :math:`3 \cdot 10^{-3}`. A grid that
is denser at the outlet helps, see :doc:`boundary_layer`.

.. literalinclude:: advection_diffusion.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`advection_diffusion.py <advection_diffusion.py>`.
:doc:`../guides/boundary-conditions` explains Robin conditions.
