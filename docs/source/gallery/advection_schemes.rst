=========================
Schemes for Advection
=========================

.. image:: ../images/gallery/advection_schemes.png
    :width: 760
    :align: center
    :alt: A square pulse and a bump after one trip around, with four schemes

The advection equation :math:`u_t + u_x = 0` moves its initial values to the
right without changing their shape. Here the initial values are a square
pulse and a smooth bump on a periodic domain of length one, and after the
time :math:`t = 1` they are back where they started. The black lines show
the exact solution, the colored ones the solution with four schemes for
:math:`u_x`, 200 grid points and RK4 time steps:

.. literalinclude:: advection_schemes.py
    :language: python
    :end-before: def plot(

Each scheme fails in its own way, and the failures are typical.

- **Centered differences** (fourth order) move short waves too slowly (see
  :doc:`dispersion`). The jumps of the square pulse consist of waves of all
  lengths, so they fall apart into wiggles, which run behind the pulse and
  around the domain. The bump is too steep for 200 points, too.
- **First order upwind** stencils, :math:`(u_i - u_{i-1})/h` for a flow from
  the left, damp short waves strongly. Nothing oscillates, but the square
  pulse is smeared into a hill and the bump has lost half its height.
- **Third order upwind** stencils damp much less. The bump is accurate, and
  the square pulse keeps its shape, with small over- and undershoots at the
  jumps. No linear scheme of an order higher than one can avoid them: this
  is Godunov's theorem.
- **WENO5** is nonlinear: near a jump it uses only the stencils that do not
  cross it. The square pulse stays sharp and between 0 and 1, and the bump
  is as accurate as with the third order stencils.

The upwind stencils are linear operators, ``Diff(..., upwind=velocity)``,
with matrices like any other. ``WENO`` is not linear and has no matrix, but
the explicit methods of ``TimeDependentPDE`` take it all the same. Its
advantage shows where solutions have jumps; for smooth solutions, the
linear schemes are as good and faster.

The complete program, including the plot, is :download:`advection_schemes.py
<advection_schemes.py>`. :doc:`../guides/upwind-and-weno` explains the
operators, :doc:`../theory/upwind-schemes` why they behave as they do, and
:doc:`flux_limiters` compares TVD schemes with ENO and WENO, and
:doc:`burgers` applies WENO to a shock wave.
