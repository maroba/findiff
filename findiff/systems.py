r"""Systems of linear differential equations for several fields.

A :class:`BlockOperator` is a matrix of operators: the entry in row *i* and
column *j* acts on field *j* and contributes to equation *i*. For two fields
:math:`u` and :math:`v`, the system

.. math::

    u'' - v = f, \qquad v'' + u = g

is ``BlockOperator([[d2, -1], [1, d2]])`` with ``d2 = Diff(0, h) ** 2``.

.. versionadded:: 0.17.0
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from scipy import sparse

from .operators import Expression

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .pde import BoundaryConditions

__all__ = ["BlockOperator"]

Block = Union[Expression, complex, None]


def _check_block(entry, i, j):
    if entry is None or isinstance(entry, Expression):
        return entry
    if isinstance(entry, numbers.Number) and not isinstance(entry, bool):
        return entry
    raise TypeError(
        "The block in row %d and column %d must be an operator, a number or "
        "None, got %r." % (i, j, entry)
    )


def _as_shape(shape):
    if isinstance(shape, numbers.Integral):
        return (int(shape),)
    return tuple(int(n) for n in shape)


class BlockOperator:
    r"""A matrix of linear operators for a system of equations in several
    fields.

    Each block is an operator (any *findiff* expression, such as ``Diff``,
    ``Laplacian`` or a combination), a number, which multiplies the field, or
    ``None`` for a block of zeros. The fields are given by their position,
    as a tuple of arrays; their shapes may differ, as long as each block maps
    the shape of its field to the shape of its equation.

    A block operator applies to a tuple of fields, has a sparse matrix of
    the whole system, and can be the left hand side of a
    :class:`~findiff.PDE` with one right hand side and one set of boundary
    conditions per field. Block operators of the same layout can be added
    and subtracted, and multiplied by numbers.

    .. versionadded:: 0.17.0

    Parameters
    ----------
    blocks : list of lists
        The blocks, one list per equation (row), with one entry per field
        (column).

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import BlockOperator, Diff
    >>> x = np.linspace(0, 1, 11)
    >>> d2 = Diff(0, x[1] - x[0]) ** 2
    >>> system = BlockOperator([[d2, -1], [1, d2]])
    >>> f, g = system((x**2, x**3))
    >>> bool(np.allclose(f, 2 - x**3)) and bool(np.allclose(g[1:-1], (x**2 + 6 * x)[1:-1]))
    True
    """

    def __init__(self, blocks: Sequence[Sequence[Block]]) -> None:
        if isinstance(blocks, BlockOperator):
            blocks = blocks.blocks
        if not isinstance(blocks, (list, tuple)) or not blocks:
            raise ValueError("A block operator needs a non-empty list of rows.")
        rows = []
        for i, row in enumerate(blocks):
            if not isinstance(row, (list, tuple)):
                raise ValueError(
                    "Each row of a block operator must be a list of blocks, "
                    "got %r in row %d." % (row, i)
                )
            rows.append([_check_block(entry, i, j) for j, entry in enumerate(row)])
        width = len(rows[0])
        if width == 0 or any(len(row) != width for row in rows):
            raise ValueError(
                "All rows of a block operator need the same number of blocks."
            )
        for i, row in enumerate(rows):
            if all(entry is None for entry in row):
                raise ValueError(
                    "Row %d of the block operator has only zero blocks." % i
                )
        self.blocks: list[list[Any]] = rows

    @property
    def shape(self) -> tuple[int, int]:
        """The number of equations (rows) and fields (columns)."""
        return len(self.blocks), len(self.blocks[0])

    def __repr__(self):
        return "BlockOperator(%s)" % [
            [None if b is None else str(b) for b in row] for row in self.blocks
        ]

    # arithmetic

    def _combine(self, other, op):
        if not isinstance(other, BlockOperator):
            return NotImplemented
        if other.shape != self.shape:
            raise ValueError(
                "Cannot combine block operators with %d x %d and %d x %d blocks."
                % (self.shape + other.shape)
            )
        rows = []
        for row_a, row_b in zip(self.blocks, other.blocks):
            row = []
            for a, b in zip(row_a, row_b):
                if b is None:
                    row.append(a)
                elif a is None:
                    row.append(op(0, b) if op is _subtract else b)
                else:
                    row.append(op(a, b))
            rows.append(row)
        return BlockOperator(rows)

    def __add__(self, other: BlockOperator) -> BlockOperator:
        return self._combine(other, _add)

    def __sub__(self, other: BlockOperator) -> BlockOperator:
        return self._combine(other, _subtract)

    def __mul__(self, factor: complex) -> BlockOperator:
        if not isinstance(factor, numbers.Number) or isinstance(factor, bool):
            return NotImplemented
        return BlockOperator(
            [[None if b is None else factor * b for b in row] for row in self.blocks]
        )

    __rmul__ = __mul__

    def __neg__(self) -> BlockOperator:
        return self * -1

    # application

    def _equation_shapes(self, shapes):
        """The shape of each equation for fields of the given shapes."""
        result = []
        for i, row in enumerate(self.blocks):
            found = None
            for j, entry in enumerate(row):
                if entry is None:
                    continue
                if isinstance(entry, Expression):
                    out = tuple(entry.output_shape(shapes[j]))
                else:
                    out = shapes[j]
                if found is None:
                    found = out
                elif out != found:
                    raise ValueError(
                        "The blocks of equation %d give results of different "
                        "shapes, %r and %r. Each block must map the shape of its "
                        "field to the shape of the equation." % (i, found, out)
                    )
            result.append(found)
        return result

    def _check_fields(self, count):
        if count != self.shape[1]:
            raise ValueError(
                "The block operator acts on %d fields, but %d were given."
                % (self.shape[1], count)
            )

    def __call__(self, fields: Sequence[ArrayLike]) -> tuple[np.ndarray, ...]:
        """Applies the operator to a tuple of fields; returns one array per
        equation."""
        if np.ndim(fields) == 0:
            raise TypeError("Apply a block operator to a tuple of arrays.")
        fields = [np.asarray(f) for f in fields]
        self._check_fields(len(fields))
        shapes = [f.shape for f in fields]
        eq_shapes = self._equation_shapes(shapes)
        results = []
        for row, eq_shape in zip(self.blocks, eq_shapes):
            total: Any = None
            for entry, f in zip(row, fields):
                if entry is None:
                    continue
                part = entry(f) if isinstance(entry, Expression) else entry * f
                total = part if total is None else total + part
            results.append(np.broadcast_to(total, eq_shape).copy())
        return tuple(results)

    def matrix(self, shapes: Sequence[Any]) -> sparse.csr_matrix:
        """The sparse matrix of the system for fields of the given shapes, one
        shape per field. It acts on the fields flattened and concatenated in
        their order, and gives the equations in the same way."""
        if isinstance(shapes, numbers.Integral) or (
            isinstance(shapes, tuple)
            and shapes
            and all(isinstance(n, numbers.Integral) for n in shapes)
            and self.shape[1] != len(shapes)
        ):
            raise ValueError(
                "Give one shape per field (%d), e.g. [(50,), (50,)]." % self.shape[1]
            )
        shapes = [_as_shape(s) for s in shapes]
        self._check_fields(len(shapes))
        eq_shapes = self._equation_shapes(shapes)
        grid = []
        for row, eq_shape in zip(self.blocks, eq_shapes):
            n_eq = int(np.prod(eq_shape))
            line = []
            for entry, shape in zip(row, shapes):
                n = int(np.prod(shape))
                if entry is None:
                    line.append(sparse.csr_matrix((n_eq, n)))
                elif isinstance(entry, Expression):
                    line.append(sparse.csr_matrix(entry.matrix(shape)))
                else:
                    line.append(entry * sparse.identity(n, format="csr"))
            grid.append(line)
        return sparse.csr_matrix(sparse.bmat(grid))

    def _square(self, shapes, purpose):
        shapes = [_as_shape(s) for s in shapes]
        if self.shape[0] != self.shape[1]:
            raise ValueError(
                "%s needs as many equations as fields, but the block operator "
                "has %d equations for %d fields." % (purpose, *self.shape)
            )
        eq_shapes = self._equation_shapes(shapes)
        for i, (eq, field) in enumerate(zip(eq_shapes, shapes)):
            if eq != field:
                raise ValueError(
                    "%s needs equation %d on the points of field %d, but it has "
                    "the shape %r and the field %r." % (purpose, i, i, eq, field)
                )
        return shapes

    # eigenvalue problems

    def _eigen_setup(self, shapes, bcs, M):
        shapes = self._square(shapes, "An eigenvalue problem")
        A = self.matrix(shapes)
        B = None
        if M is not None:
            if not isinstance(M, BlockOperator):
                raise TypeError("M must be a BlockOperator of the same layout.")
            B = M.matrix(shapes)
        offsets = np.cumsum([0] + [int(np.prod(s)) for s in shapes])
        keep = np.ones(offsets[-1], dtype=bool)
        if bcs is not None:
            bcs = _per_field(bcs, len(shapes), "bcs")
            for bc, shape, start in zip(bcs, shapes, offsets):
                if bc is None:
                    continue
                if tuple(bc.shape) != shape:
                    raise ValueError(
                        "The boundary conditions have the shape %r, but their "
                        "field has %r." % (tuple(bc.shape), shape)
                    )
                rows = np.asarray(bc.row_inds(), dtype=int)
                keep[start + rows] = False
        inner = np.flatnonzero(keep)
        A = sparse.csr_matrix(A[inner][:, inner])
        if B is not None:
            B = sparse.csr_matrix(B[inner][:, inner])
        return shapes, offsets, inner, A, B

    @staticmethod
    def _split(vectors, shapes, offsets, inner, k):
        full = np.zeros((offsets[-1], k), dtype=vectors.dtype)
        full[inner] = vectors
        return tuple(
            full[start:stop].reshape(*shape, k)
            for shape, start, stop in zip(shapes, offsets[:-1], offsets[1:])
        )

    def eigs(
        self,
        shapes: Sequence[Any],
        k: int = 6,
        which: str | None = None,
        sigma: complex | None = None,
        bcs: Sequence[BoundaryConditions | None] | None = None,
        M: BlockOperator | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        r"""Computes *k* eigenvalues and eigenvectors of the system,
        :math:`A \mathbf{u} = \lambda \mathbf{u}` or, with *M*,
        :math:`A \mathbf{u} = \lambda M \mathbf{u}`.

        Like :meth:`~findiff.Diff.eigs`: the boundary points of each field
        with boundary conditions in *bcs* are eliminated (homogeneous
        Dirichlet conditions). Returns the eigenvalues, sorted by their real
        part, and one array per field of shape ``(*shape, k)``.
        """
        from scipy.sparse.linalg import eigs as _eigs

        from .operators import _default_which

        shapes, offsets, inner, A, B = self._eigen_setup(shapes, bcs, M)
        options = dict(k=k, which=_default_which(which, sigma, "SR"), **kwargs)
        if sigma is not None:
            options["sigma"] = sigma
        if B is not None:
            options["M"] = B
        values, vectors = _eigs(A, **options)
        order = np.argsort(values.real)
        return values[order], self._split(vectors[:, order], shapes, offsets, inner, k)

    def eigsh(
        self,
        shapes: Sequence[Any],
        k: int = 6,
        which: str | None = None,
        sigma: float | None = None,
        bcs: Sequence[BoundaryConditions | None] | None = None,
        M: BlockOperator | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        """Like :meth:`eigs` for a symmetric system, whose matrix (after the
        boundary points are eliminated) must be symmetric; the eigenvalues
        are real and sorted."""
        from scipy.sparse.linalg import eigsh as _eigsh

        from .operators import _default_which, _require_hermitian

        shapes, offsets, inner, A, B = self._eigen_setup(shapes, bcs, M)
        _require_hermitian(A, "The matrix of the block operator")
        if B is not None:
            _require_hermitian(B, "The matrix of M")
        options = dict(k=k, which=_default_which(which, sigma, "SM"), **kwargs)
        if sigma is not None:
            options["sigma"] = sigma
        if B is not None:
            options["M"] = B
        values, vectors = _eigsh(A, **options)
        order = np.argsort(values)
        return values[order], self._split(vectors[:, order], shapes, offsets, inner, k)


def _add(a, b):
    return a + b


def _subtract(a, b):
    return a - b


def _per_field(values, count, name):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(
            "A system of %d fields needs `%s` as a list or tuple with one entry "
            "per field." % (count, name)
        )
    return list(values)


def _system_parts(lhs, rhs, bcs):
    """The matrix with the rows of the boundary conditions, the right hand
    side, the shapes of the fields and the offsets of the fields in the
    vector of unknowns, for PDE with a block operator."""
    from .pde import _check_linear, _with_boundary_rows

    count = lhs.shape[1]
    bcs = _per_field(bcs, count, "bcs")
    rhs = _per_field(rhs, count, "rhs")
    shapes = []
    for i, (bc, f) in enumerate(zip(bcs, rhs)):
        if bc is not None:
            if getattr(bc, "is_time_dependent", False):
                raise ValueError(
                    "Time-dependent boundary conditions are only supported by "
                    "TimeDependentPDE."
                )
            shapes.append(tuple(bc.shape))
        elif np.ndim(f) > 0:
            shapes.append(np.shape(f))
        else:
            raise ValueError(
                "Field %d has neither boundary conditions nor a right hand side "
                "array, so its shape is unknown." % i
            )
    for row in lhs.blocks:
        for entry in row:
            if isinstance(entry, Expression):
                _check_linear(entry)
    shapes = lhs._square(shapes, "A system of PDEs")

    offsets = np.cumsum([0] + [int(np.prod(s)) for s in shapes])
    values = []
    for i, (f, shape) in enumerate(zip(rhs, shapes)):
        f = np.asarray(f)
        if f.ndim == 0:
            f = np.full(shape, f)
        elif f.shape != shape:
            raise ValueError(
                "The right hand side of equation %d has shape %r, but its field "
                "has shape %r." % (i, f.shape, shape)
            )
        values.append(f)
    dtype = np.result_type(
        float,
        *[v.dtype for v in values],
        *[bc.rhs.dtype for bc in bcs if bc is not None],
    )
    f_flat = np.concatenate([v.reshape(-1).astype(dtype) for v in values])

    L = lhs.matrix(shapes)
    blocks = []
    all_rows = []
    for bc, shape, start in zip(bcs, shapes, offsets):
        n = int(np.prod(shape))
        if bc is None:
            blocks.append(sparse.csr_matrix((n, n)))
            continue
        blocks.append(sparse.csr_matrix(bc.lhs))
        rows = np.asarray(bc.row_inds(), dtype=int)
        if len(rows):
            f_flat[start + rows] = np.asarray(bc.rhs.tocsr()[rows].toarray()).reshape(
                -1
            )
        all_rows.append(start + rows)
    rows = np.concatenate(all_rows) if all_rows else np.zeros(0, dtype=int)
    bc_lhs = sparse.block_diag(blocks, format="csr")
    return _with_boundary_rows(L, bc_lhs, rows), f_flat, shapes, offsets, rows
