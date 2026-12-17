=================================
Advection with an Inflow Boundary
=================================

.. image:: ../images/gallery/sbp_advection.png
    :width: 760
    :align: center
    :alt: Eigenvalues of two advection operators and the largest value of their solutions over time

A pulse enters the interval :math:`[0, 1]` through its left end and leaves
through the right end: :math:`u_t + u_x = 0`, with the inflow value
:math:`u(0, t) = g(t)`. Only the left end has a boundary condition; at
the right end, the solution leaves the domain.

The obvious discretization takes central differences of fourth order, with
one-sided stencils at the ends, and sets :math:`u_0 = g(t)` at the first
grid point:

.. literalinclude:: sbp_advection.py
    :language: python
    :pyobject: strong

The summation-by-parts operator of the same order instead imposes the
inflow value weakly, with a penalty term (SAT) that pulls :math:`u_0`
towards :math:`g`:

.. literalinclude:: sbp_advection.py
    :language: python
    :pyobject: sbp_sat

**Left:** the eigenvalues of both operators on 81 points. Those of the
one-sided stencils with the strong inflow value have positive real parts,
up to :math:`0.37/h`: their modes grow like :math:`e^{0.37 t/h}`, faster on
finer grids. All eigenvalues of SBP-SAT have negative real parts, on any
grid: the scheme satisfies an energy estimate, like the equation itself.
**Right:** the largest value of the solution. With the strong inflow value,
the unstable modes grow from roundoff to :math:`10^8` while the pulse is
still in the domain. With SBP-SAT, the pulse crosses the domain with an
error of at most :math:`1.2 \cdot 10^{-2}`; when it has left, small waves
from the boundary closures remain, which leave in turn and decay.

``findiff`` warns about the unstable time steps of the first version; the
example suppresses the warning to show what happens.

The complete program, including the plot, is :download:`sbp_advection.py
<sbp_advection.py>`. The :doc:`guide <../guides/summation-by-parts>`
explains how to use SBP operators and their penalties, and the
:doc:`theory page <../theory/summation-by-parts>` why they are stable.
:doc:`boundary_stability` shows the same problem for the heat equation,
where ``boundary="centered"`` is a simpler cure.
