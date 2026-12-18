======================
Differential Operators
======================

.. autoclass:: findiff.Diff
    :members:
    :undoc-members:
    :inherited-members:

.. autoclass:: findiff.Interpolation
    :members: output_shape, matrix

.. autoclass:: findiff.WENO

.. autoclass:: findiff.ENO

.. autoclass:: findiff.TVD

.. autoclass:: findiff.Filter
    :members: transfer_function, matrix

.. autoclass:: findiff.Dissipation
    :members: matrix

.. autoclass:: findiff.FractionalDiff
    :members: matrix

.. autofunction:: findiff.fractional.fractional_weights

.. autoclass:: findiff.Identity
    :members:
    :undoc-members:


Error Estimates
---------------

.. py:class:: findiff.ErrorEstimate(derivative, error, extrapolated)

    Named tuple returned by :meth:`findiff.Diff.estimate_error`, which is
    available for every operator expression.

    - **derivative** -- the result at the base accuracy order *p*
    - **error** -- the estimated pointwise absolute truncation error of that result
    - **extrapolated** -- the result at accuracy order *p + 2*

    See :doc:`../guides/error-estimation`.

.. autofunction:: findiff.richardson


Exceptions
----------

.. autoexception:: findiff.GridSizeError
