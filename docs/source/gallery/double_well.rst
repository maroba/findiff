==============================
Energy Levels in a Double Well
==============================

.. image:: ../images/gallery/double_well.png
    :width: 640
    :align: center
    :alt: A double well potential with its four lowest energy levels and wave functions

The stationary Schrödinger equation
:math:`-\tfrac{1}{2}\psi'' + V\psi = E\psi` is an eigenvalue problem for
the Hamilton operator. Written with *findiff*, the operator is one line, and
``eigsh`` returns the lowest energy levels with their wave functions.

In a double well the levels come in pairs. The lower state of a pair is
symmetric, the upper one antisymmetric, and both are concentrated in the two
wells. A particle that starts in one well is a superposition of the two; it
tunnels through the barrier to the other well and back at a rate given by
the energy gap of the pair. For the lowest pair the gap is 0.005, about a
thousand times smaller than the distance to the next pair; for the second pair,
closer to the top of the barrier, it is 0.29.

.. literalinclude:: double_well.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`double_well.py <double_well.py>`. :doc:`../guides/solving-pdes` explains eigenvalue problems.
