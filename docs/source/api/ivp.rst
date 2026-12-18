==============================
Time-Dependent PDEs
==============================

.. automodule:: findiff.ivp
    :members:


Runge-Kutta Methods
-------------------

.. autoclass:: findiff.ButcherTableau
    :members: order, stages, stability_function


Summation-by-Parts Operators
----------------------------

.. autoclass:: findiff.SBP
    :members: diff, integrate, inflow, dirichlet, neumann, norm

.. autoclass:: findiff.sbp.Penalty
    :members: source
