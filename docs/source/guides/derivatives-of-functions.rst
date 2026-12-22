========================
Derivatives of Functions
========================

The operators of *findiff* differentiate values on a grid. When you have a
Python function instead, which can be evaluated anywhere,
:func:`~findiff.derivative` chooses the points itself: a finite difference
stencil around the point, with a step that balances the truncation error of
the stencil against the round-off error of the function values. Each result
comes with an estimate of its error.

.. code:: python

    import numpy as np
    from findiff import derivative
    from findiff.functions import gradient, hessian, jacobian

.. versionadded:: 0.17.0


One Variable
------------

``derivative(f, x)`` returns the value, an estimate of its absolute error,
and the step it used:

.. code:: python

    result = derivative(np.sin, 1.0)
    result.value        # 0.54030230586       exact: cos(1) = 0.54030230586814
    result.error        # 5.5e-11             the actual error is 2.0e-12
    value, error, step = result

The default step is :math:`h = \epsilon^{1/(p+n)} \max(|x|, 1)` for the
derivative of order :math:`n`, a stencil of order :math:`p` and the machine
precision :math:`\epsilon`, here :math:`6 \cdot 10^{-6}`. Smaller steps
would make the round-off error larger, larger steps the truncation error
(see :doc:`../theory/derivatives-of-functions`). A higher accuracy order
allows a larger step and gives more digits:

.. code:: python

    derivative(np.sin, 1.0, acc=4).value         # error 5.5e-14
    derivative(np.sin, 1.0, n=2, acc=4).value    # -sin(1), error 4.2e-12

The function is called with arrays of points if it accepts them, and with
single numbers otherwise; ``x`` may be an array of points, which are
differentiated at once:

.. code:: python

    x = np.linspace(0, np.pi, 5)
    derivative(np.sin, x).value   # cos(x): 1, 0.707, 0, -0.707, -1

For functions that are not defined on one side of the point,
``method="forward"`` and ``method="backward"`` use one-sided stencils.
``step=`` sets the step by hand.


Ten Digits and More
-------------------

``richardson=True`` takes the derivative for a sequence of decreasing
steps and extrapolates the results to the step zero, by Ridders' method. It
needs more evaluations of the function (up to 12 stencils) and gains
several digits:

.. code:: python

    derivative(np.sin, 1.0, richardson=True).value   # error 4.9e-15

The default steps are relative to :math:`\max(|x|, 1)`: they presume that
the function varies on the scale of the distance to the origin, or of 1
near it. Far from the origin, a sine does not, and the plain step is too
large for it. ``richardson=True`` checks its result against a plain
difference (2 more stencils); where the two contradict each other, it finds
the scale of the function from plain differences with smaller steps and
starts again from steps that fit:

.. code:: python

    derivative(np.sin, 1000.0).value                    # error 3.4e-06
    derivative(np.sin, 1000.0, richardson=True).value   # error 4.0e-15

The same holds for a narrow peak, for a kink next to the point and for a
fast oscillation near the origin. The error estimate grows with
:math:`|x|` there, since a function may round its argument before it uses
it. :doc:`../theory/derivatives-of-functions` explains the check and its
limits.

For a function that is analytic and accepts complex numbers, the *complex
step* gives the first derivative from a single evaluation, without the
cancellation of a difference: :math:`f'(x) \approx \operatorname{Im} f(x +
ih)/h`, with a step as small as :math:`10^{-20}`:

.. code:: python

    derivative(np.sin, 1.0, method="complex").value  # exact to round-off

The function must not use ``abs``, comparisons or other operations that are
not analytic, nor conjugate its argument.


Several Variables
-----------------

For a function of a vector, :func:`~findiff.functions.gradient`,
:func:`~findiff.functions.jacobian` and :func:`~findiff.functions.hessian`
compute the first and second partial derivatives, each with a step relative
to its own variable, and the same options:

.. code:: python

    def rosenbrock(v):
        return (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2

    gradient(rosenbrock, [-1.2, 1.0]).value  # [-215.6, -88.0]
    hessian(rosenbrock, [-1.2, 1.0]).value   # [[1330, 480], [480, 200]]

    def polar(v):
        return np.array([v[0] * np.cos(v[1]), v[0] * np.sin(v[1])])

    jacobian(polar, [2.0, np.pi / 4]).value  # [[0.71, -1.41], [0.71, 1.41]]

The Hessian takes the second derivatives on the diagonal and products of
first-derivative stencils for the mixed ones; it is symmetric, and
``hessian(f, x, richardson=True)`` extrapolates it as a whole.


When to Use What
----------------

- Values on a grid: :class:`~findiff.Diff` and the operators.
- A function, and a few digits are enough: ``derivative(f, x)``.
- A function, and you want close to machine precision: ``richardson=True``,
  or ``method="complex"`` if the function is analytic.
- A function that varies on a scale far below :math:`|x|`:
  ``richardson=True``, or a ``step`` below that scale.
- A function with noise, the result of an iteration or of a numerical
  integration: a ``step`` far above the default, with or without
  ``richardson=True``.
- A function written in *JAX* or *PyTorch*: automatic differentiation, which
  is exact and much cheaper for gradients of many variables.

The gallery example :doc:`../gallery/step_size` shows how the error depends
on the step.
