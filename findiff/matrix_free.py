"""Linear operators without matrices: adjoints and LinearOperator wrappers.

:meth:`Expression.adjoint <findiff.operators.Expression.adjoint>` gives the
adjoint (conjugate transpose) of a linear operator, applied like the
operator itself: sums and products are taken apart, pointwise coefficients
conjugated, and each derivative applies the transpose of its matrix along its
axis, which has the size of that axis only. The matrix of the whole operator
on the grid is never formed.
"""

from __future__ import annotations

import itertools
import numbers

import numpy as np
from scipy import sparse

from findiff.operators import Add, Diff, Expression, FieldOperator, Mul, _as_shape


def _check_linear(operator, purpose):
    from findiff.nonlinear import _is_linear_operator

    if not _is_linear_operator(operator):
        raise ValueError(
            "%s needs a linear operator, but %s is not one." % (purpose, operator)
        )


def _input_shape(operator, shape):
    """The shape of the arrays that the operator maps to arrays of `shape`
    (staggered operators change the length of their axis by one)."""
    shape = _as_shape(shape)
    if operator.output_shape(shape) == shape:
        return shape
    for delta in itertools.product((0, 1, -1), repeat=len(shape)):
        candidate = tuple(n + d for n, d in zip(shape, delta))
        if min(candidate) < 1:
            continue
        try:
            if operator.output_shape(candidate) == shape:
                return candidate
        except ValueError:
            continue
    raise ValueError(
        "No grid is mapped by %s to arrays of shape %r." % (operator, shape)
    )


class _Adjoint(Expression):
    """The adjoint of a linear operator with respect to the Euclidean inner
    product of the grid values, :math:`\\langle L u, v \\rangle = \\langle
    u, L^* v \\rangle`."""

    def __init__(self, operator: Expression) -> None:
        super().__init__()
        self.operator = operator
        self.children = [operator]
        self._cache: dict = {}

    def __str__(self):
        return "(%s)*" % (self.operator,)

    def __call__(self, f, *args, **kwargs):
        return _apply_adjoint(self.operator, np.asarray(f), self._cache)

    def matrix(self, shape):
        inner = _input_shape(self.operator, shape)
        return sparse.csr_matrix(self.operator.matrix(inner).conj().T)

    def output_shape(self, shape):
        return _input_shape(self.operator, shape)

    def _output_shift(self, shape):
        inner = _input_shape(self.operator, shape)
        return tuple(-s for s in self.operator._output_shift(inner))

    def adjoint(self) -> Expression:
        return self.operator


def _apply_adjoint(operator, v, cache):
    """L^* v, taken apart along the expression tree of L."""
    if isinstance(operator, _Adjoint):
        return operator.operator(v)
    if isinstance(operator, Add):
        return _apply_adjoint(operator.left, v, cache) + _apply_adjoint(
            operator.right, v, cache
        )
    if isinstance(operator, Mul):
        # (A B)^* = B^* A^*
        return _apply_adjoint(
            operator.right, _apply_adjoint(operator.left, v, cache), cache
        )
    if isinstance(operator, FieldOperator):
        value = operator.value
        return np.conj(value) * v if np.iscomplexobj(value) else value * v
    if isinstance(operator, Diff) and _separable(operator):
        return _apply_diff_adjoint(operator, v, cache)
    inner = getattr(operator, "_expression", None)
    if isinstance(inner, Expression):  # wrappers such as DivGrad
        return _apply_adjoint(inner, v, cache)
    parts = getattr(operator, "_parts", None)
    if (
        isinstance(parts, list)
        and parts
        and all(isinstance(part, Expression) for part in parts)
    ):  # sums such as Laplacian
        return sum(_apply_adjoint(part, v, cache) for part in parts)
    # any other operator: the transpose of its own matrix

    def build():
        shape = _input_shape(operator, v.shape)
        return sparse.csr_matrix(operator.matrix(shape)).conj().T, shape

    matrix, shape = _cached(cache, operator, v.shape, build)
    return (matrix @ v.reshape(-1)).reshape(shape)


def _cached(cache, operator, shape, build):
    """The result of `build()` for the operator and arrays of the given
    shape, kept until the accuracy order, the grid or the scheme of the
    operator changes.

    The entry holds the operator, its grid and its scheme themselves and
    compares them by identity. Their ids alone would not do: once a grid is
    replaced by `set_grid` and gone, a later one can get its id, and the
    matrix of the old grid would be taken for it."""
    acc = getattr(operator, "acc", None)
    parts = (
        operator,
        getattr(operator, "_axis", None),
        getattr(operator, "_grid", None),
        getattr(operator, "scheme", None),
    )
    key = (id(operator), shape)
    entry = cache.get(key)
    if (
        entry is None
        or entry[0] != acc
        or any(old is not new for old, new in zip(entry[1], parts))
    ):
        entry = cache[key] = (acc, parts, build())
    return entry[2]


def _separable(diff):
    """Whether the derivative acts the same on all lines along its axis."""
    upwind = diff.upwind
    return upwind is None or isinstance(upwind, numbers.Number)


def _apply_diff_adjoint(diff, v, cache):
    ndim = v.ndim
    axis = diff.dim + ndim if diff.dim < 0 else diff.dim

    def build():
        inner = _input_shape(diff, v.shape)
        line = [1] * ndim
        line[axis] = inner[axis]
        return sparse.csr_matrix(diff.matrix(tuple(line))).conj().T

    transpose = _cached(cache, diff, v.shape, build)
    moved = np.moveaxis(v, axis, 0)
    result = transpose @ moved.reshape(moved.shape[0], -1)
    result = result.reshape((transpose.shape[0],) + moved.shape[1:])
    return np.moveaxis(result, 0, axis)


def aslinearoperator(operator, shape):
    """The operator as a ``scipy.sparse.linalg.LinearOperator`` on the
    flattened grid values (see :meth:`Expression.aslinearoperator`)."""
    from scipy.sparse.linalg import LinearOperator

    _check_linear(operator, "aslinearoperator")
    shape = _as_shape(shape)
    out = operator.output_shape(shape)
    adjoint = _Adjoint(operator)
    probe = np.asarray(operator(np.zeros(shape)))
    dtype = np.result_type(probe.dtype, float)

    def matvec(v):
        return np.asarray(operator(np.reshape(v, shape))).reshape(-1)

    def rmatvec(w):
        return np.asarray(adjoint(np.reshape(w, out))).reshape(-1)

    return LinearOperator(
        (int(np.prod(out)), int(np.prod(shape))),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=dtype,
    )
