===========================
The Helmholtz Decomposition
===========================

.. image:: ../images/gallery/helmholtz.png
    :width: 760
    :align: center
    :alt: A flow and its curl-free and divergence-free parts

Every smooth flow :math:`\mathbf{v}` is the sum of a curl-free part, the
gradient of a potential :math:`\varphi`, and a divergence-free part. Taking
the divergence of :math:`\mathbf{v} = \nabla\varphi + \mathbf{w}` with
:math:`\nabla\cdot\mathbf{w} = 0` gives the Poisson equation

.. math::

   \nabla^2 \varphi = \nabla \cdot \mathbf{v},

so the decomposition takes three steps with *findiff*: the divergence of the
flow, a boundary value problem for :math:`\varphi`, and its gradient. What is
left of the flow is the divergence-free part.

The flow on the left is made of a sink, a source and a vortex. The curl-free
part in the middle contains the sink and the source, colored by the
divergence of the flow; the divergence-free part on the right contains the
vortex, colored by the vorticity. Since the flow vanishes far away, the
potential is set to zero on the edges of the grid.

The two parts were known when the flow was built, so the decomposition can
be checked. On a grid with spacing 0.05, the parts are accurate to
:math:`1.6 \cdot 10^{-4}` for a flow of speed up to 2.1. With ``acc=4``,
halving the spacing divides the error by 16; with ``acc=2`` it is 0.011 on
this grid. The curl of the computed gradient is zero up to rounding errors,
because derivatives along different axes commute also on the grid. The
divergence of the rest is not exactly zero, but :math:`2 \cdot 10^{-3}`
compared with up to 11 for the flow: the Laplacian of the Poisson equation
is not exactly the divergence of the gradient on the grid.

.. literalinclude:: helmholtz.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`helmholtz.py <helmholtz.py>`. :doc:`../guides/vector-calculus`
explains gradient, divergence and curl, :doc:`../guides/solving-pdes` the
Poisson equation. :doc:`vortices` shows curl and divergence of another flow.
