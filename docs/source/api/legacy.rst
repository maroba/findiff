==========
Legacy API
==========

These names exist for backward compatibility with versions before 0.11.
New code should use :class:`findiff.Diff`, see :doc:`../migration`.

.. autofunction:: findiff.FinDiff

.. py:class:: findiff.Coefficient(value)

    Wraps a number or an array as the coefficient of an operator. This is no
    longer necessary: multiply operators by numbers or arrays directly.
    ``findiff.Coef`` is an alias of this class.

.. py:data:: findiff.Id

    Alias of :class:`findiff.Identity`.
