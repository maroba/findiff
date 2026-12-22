from __future__ import annotations

import functools
import numbers
from abc import ABC, abstractmethod
from collections import namedtuple
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from scipy import sparse

from findiff.backend import get_namespace, is_array
from findiff.compact import CompactScheme
from findiff.findiff import build_differentiator
from findiff.grids import EquidistantAxis, GridAxis, NonEquidistantAxis, make_grid
from findiff.labeled import is_labeled
from findiff.staggered import StaggeredDifferentiator, check_location
from findiff.stencils import StencilSet
from findiff.upwind import UpwindDifferentiator, check_velocity

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from scipy.sparse.linalg import LinearOperator

    from findiff.pde import BoundaryConditions

    Shape = Union[int, Sequence[int]]


ErrorEstimate = namedtuple("ErrorEstimate", ["derivative", "error", "extrapolated"])


def _keep_precision(result, f):
    """The result of an operator in the precision of the data `f`: like
    NumPy, operators keep single precision data in single precision."""
    dtype = getattr(f, "dtype", None)
    if (
        type(result) is np.ndarray
        and isinstance(dtype, np.dtype)
        and dtype.kind in "fc"
        and result.dtype.kind == dtype.kind
        and result.dtype.itemsize > dtype.itemsize
    ):
        result = result.astype(dtype)
    return result


def _accept_labeled(call):
    """Wraps the __call__ of an operator so that it also accepts xarray
    DataArrays and dask arrays (see findiff.labeled)."""

    @functools.wraps(call)
    def wrapper(self, f, *args, **kwargs):
        if is_labeled(f):
            from findiff.labeled import apply

            return apply(self, f, args, kwargs)
        return call(self, f, *args, **kwargs)

    return wrapper


class Expression(ABC):
    """Represents a differential operator expression."""

    __array_priority__ = 100  # Makes sure custom multiplication is called over numpy's

    def __init__(self, *args, **kwargs):
        self.children = []

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        call = cls.__dict__.get("__call__")
        if call is not None and not getattr(call, "__isabstractmethod__", False):
            cls.__call__ = _accept_labeled(call)

    def __repr__(self):
        return str(self)

    @abstractmethod
    def __call__(self, f: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        """Applies the differential operator expression L to array f.

        Parameters
        ----------
        f : numpy.ndarray
            The arrow to differentiate.

        Returns
        -------
        numpy.ndarray
            Array of the same shape as f containing the derivative values.
        """
        pass

    @abstractmethod
    def matrix(self, shape: Shape) -> sparse.spmatrix:
        """Returns a matrix representation of the differential operator for a given grid shape."""
        pass

    def adjoint(self) -> Expression:
        r"""The adjoint operator :math:`L^*`, applied without a matrix.

        It satisfies :math:`\langle L u, v \rangle = \langle u, L^* v
        \rangle` for the Euclidean inner product of the grid values,
        :math:`\langle u, v \rangle = \sum_j \overline{u_j} v_j`; its
        matrix is the conjugate transpose of that of :math:`L`, including the
        stencils at the boundary. Sums and products are taken apart,
        coefficients conjugated, and each derivative applies the transpose of
        its matrix along its own axis, so that no matrix of the size of the
        grid is formed.

        Returns
        -------
        Expression
            An operator that maps arrays of the output shape of :math:`L` to
            arrays of its input shape.

        Raises
        ------
        ValueError
            If the operator is not linear (e.g. TVD, ENO or WENO schemes).

        Examples
        --------
        >>> import numpy as np
        >>> from findiff import Diff
        >>> x = np.linspace(0, 1, 11)
        >>> L = (1 + x) * Diff(0, x[1] - x[0])
        >>> u, v = np.sin(x), np.cos(3 * x)
        >>> bool(np.isclose(np.dot(L(u), v), np.dot(u, L.adjoint()(v))))
        True

        .. versionadded:: 0.17.0
        """
        from findiff.matrix_free import _Adjoint, _check_linear

        _check_linear(self, "The adjoint")
        return _Adjoint(self)

    def aslinearoperator(self, shape: Shape) -> LinearOperator:
        """The operator as a ``scipy.sparse.linalg.LinearOperator``.

        It acts on the flattened grid values by applying the operator itself
        (``matvec``), and its adjoint by :meth:`adjoint` (``rmatvec``), so
        that SciPy's iterative solvers, eigenvalue solvers and least-squares
        solvers work without the matrix being assembled.

        Parameters
        ----------
        shape : int or tuple of ints
            The shape of the grid.

        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Of shape ``(prod(output_shape), prod(shape))``; complex if the
            operator has complex coefficients.

        Examples
        --------
        >>> import numpy as np
        >>> from scipy.sparse.linalg import eigs
        >>> from findiff import Diff
        >>> x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        >>> L = Diff(0, x[1] - x[0], periodic=True) ** 2
        >>> values = eigs(L.aslinearoperator(x.shape), k=1, which="SM",
        ...               return_eigenvectors=False)
        >>> bool(abs(values[0]) < 1e-8)  # the constant
        True

        .. versionadded:: 0.17.0
        """
        from findiff.matrix_free import aslinearoperator

        return aslinearoperator(self, shape)

    def output_shape(self, shape: Shape) -> tuple[int, ...]:
        """Returns the shape of the result when the operator is applied to an
        array of the given shape.

        It is the same shape, except for operators on staggered grids (see
        the `to` argument of :class:`Diff`), which change the number of
        points along their axis.
        """
        return _as_shape(shape)

    def _square_matrix(self, shape: Shape, purpose: str) -> sparse.spmatrix:
        """The matrix of the operator; raises a ValueError if the operator
        changes the shape of the array, as some staggered operators do."""
        shape = _as_shape(shape)
        out = self.output_shape(shape)
        if out != shape:
            raise ValueError(
                "%s needs an operator that returns an array of the same shape "
                "as its input, but this operator maps arrays of shape %r to "
                "shape %r. On a staggered grid, combine operators to the "
                "midpoints and back to the nodes." % (purpose, shape, out)
            )
        return self.matrix(shape)

    def stencil(self, shape: Shape) -> StencilSet:
        """Returns a stencil representation of the differential operator for a given grid shape.

        On a staggered grid (operators with ``to``), the offsets are counted
        from the point of the result and are half-integers along the
        staggered axis. Compact schemes have no stencils of their own, as
        every derivative couples all points along the axis; use
        :meth:`matrix` for them.
        """
        if self._has_compact_scheme():
            raise NotImplementedError(
                "Stencils are not available for compact schemes, whose "
                "derivatives couple all points along the axis; use matrix() "
                "instead."
            )
        return StencilSet(self, shape)

    def _output_shift(self, shape: Shape) -> tuple[float, ...]:
        """Where the points of the result lie relative to the points of the
        input, per axis and in units of the grid index: 1/2 for the midpoints
        of a staggered grid, -1/2 for the nodes computed from midpoints, 0
        otherwise."""
        shape = _as_shape(shape)
        if self.output_shape(shape) != shape:
            raise NotImplementedError(
                "Stencils are not available for %s; use matrix() instead."
                % type(self).__name__
            )
        return (0,) * len(shape)

    def __add__(self, other: Any) -> Expression:
        """Allows to add differential operator expressions."""
        return Add(self, other)

    def __radd__(self, other: Any) -> Expression:
        """Allows to add differential operator expressions."""
        return Add(self, other)

    def __sub__(self, other: Any) -> Expression:
        """Allows to subtract differential operator expressions."""
        return Add(ScalarOperator(-1) * other, self)

    def __rsub__(self, other: Any) -> Expression:
        """Allows to subtract differential operator expressions."""
        return Add(other, ScalarOperator(-1) * self)

    def __mul__(self, other: Any) -> Expression:
        """Allows to multiply differential operator expressions."""
        return Mul(self, other)

    def __rmul__(self, other: Any) -> Expression:
        """Allows to multiply differential operator expressions."""
        return Mul(other, self)

    def __neg__(self) -> Expression:
        """Allows to negate differential operator expressions."""
        return Mul(ScalarOperator(-1), self)

    def __pos__(self) -> Expression:
        return self

    def __truediv__(self, other: Any) -> Expression:
        """Allows to divide differential operator expressions by numbers or arrays."""
        if isinstance(other, numbers.Number) or is_array(other):
            return Mul(FieldOperator(1 / other), self)
        return NotImplemented

    def __pow__(self, power: int) -> Expression:
        """Applies the differential operator expression repeatedly."""
        power = _validate_power(power)
        if power == 0:
            return Identity()
        result = self
        for _ in range(power - 1):
            result = Mul(self, result)
        return result

    @property
    def grid(self):
        """Returns the grid used."""
        return getattr(self, "_grid", None)

    def set_grid(self, grid: Any) -> None:
        """Sets the grid for the given differential operator expression.

        Parameters
        ----------
        grid: dict | Grid
            Specifies the grid to use. If a dict is given, an equidistant grid
            is assumed and the dict specifies the spacings along the required axes.
        """
        self._grid = make_grid(grid)
        for child in self.children:
            child.set_grid(self._grid)

    def set_accuracy(self, acc: int) -> None:
        """Sets the requested accuracy for the given differential operator expression.

        Parameters
        ----------
        acc: int
            The accuracy order. Must be a positive, even number.
        """
        self.acc = acc
        for child in self.children:
            child.set_accuracy(acc)

    def estimate_error(self, f: ArrayLike, acc: int | None = None) -> ErrorEstimate:
        r"""Estimate truncation error by comparing results at two accuracy orders.

        Computes the derivative at accuracy order *p* and at *p + 2*, then
        uses the pointwise difference as an error estimate for the order-\ *p*
        result.  The higher-order result is also returned as an improved
        ("extrapolated") derivative.

        Parameters
        ----------
        f : numpy.ndarray
            The array to differentiate.
        acc : int or None
            Base accuracy order.  If ``None``, every derivative in the
            expression is evaluated at its current accuracy order (default 2),
            which is left unchanged.  If given, the accuracy order of the
            operator is set to this value.

        Returns
        -------
        ErrorEstimate
            Named tuple with fields:

            - **derivative** – result at the base accuracy order *p*.
            - **error** – estimated pointwise absolute truncation error.
            - **extrapolated** – result at accuracy order *p + 2*.

        Notes
        -----
        A derivative with a compact scheme (``compact=`` or ``scheme=``) is
        compared with the compact scheme of maximal order with the same
        left-hand side width and an accuracy order higher by two; its
        accuracy order is the one of its scheme, so `acc` does not change it.

        Examples
        --------
        >>> import numpy as np
        >>> from findiff import Diff
        >>> x = np.linspace(0, 2 * np.pi, 200)
        >>> d_dx = Diff(0, x[1] - x[0])
        >>> result = d_dx.estimate_error(np.sin(x))
        >>> result.derivative.shape
        (200,)
        """
        if acc is not None:
            # An explicitly requested accuracy becomes the accuracy of the operator.
            self.set_accuracy(acc)

        # Each derivative in the expression is evaluated at its own accuracy
        # order and at the next higher one; a compact derivative with the
        # compact scheme of the next higher order and the same LHS width.
        leaves = self._diff_leaves()
        if not leaves:
            raise ValueError(
                "The error of %s cannot be estimated: it has no derivative "
                "whose accuracy order could be raised." % type(self).__name__
            )
        state = [(leaf, leaf.acc, leaf.scheme, leaf._differentiator) for leaf in leaves]
        higher = [
            None if leaf.scheme is None else leaf._more_accurate_scheme()
            for leaf in leaves
        ]

        result_low = self(f)
        try:
            for (leaf, leaf_acc, _, _), scheme in zip(state, higher):
                if scheme is None:
                    leaf.set_accuracy(leaf_acc + 2)
                else:
                    leaf.set_scheme(scheme)
            result_high = self(f)
        finally:
            # Restore the operator to its original accuracy
            for leaf, leaf_acc, scheme, differentiator in state:
                leaf.set_accuracy(leaf_acc)
                if leaf.scheme is not scheme:
                    leaf.set_scheme(scheme)
                leaf._differentiator = differentiator

        xp = get_namespace(result_low)
        error = xp.abs(result_low - result_high)
        return ErrorEstimate(result_low, error, result_high)

    def _diff_leaves(self):
        """Returns the distinct partial derivatives in the expression tree."""
        leaves = []

        def collect(node):
            if isinstance(node, Diff):
                if not any(node is leaf for leaf in leaves):
                    leaves.append(node)
            for child in node.children:
                collect(child)

        collect(self)
        return leaves

    def _is_linear(self):
        """Whether the operator is linear (all operators but some WENO
        derivatives are)."""
        return all(child._is_linear() for child in self.children)

    def _has_compact_scheme(self):
        """Check whether any node in the expression tree uses a compact scheme."""
        if getattr(self, "scheme", None) is not None:
            return True
        return any(child._has_compact_scheme() for child in self.children)

    def _eliminate_boundary_dofs(self, mat, bc, operator=None):
        """Extract the interior submatrix by removing boundary DOFs.

        Parameters
        ----------
        mat : scipy.sparse matrix of shape (N, N)
        bc : BoundaryConditions or CellBoundaryConditions
        operator : Expression, optional
            With CellBoundaryConditions, the operator whose ghost cells are
            eliminated (with homogeneous conditions); all cells stay.

        Returns
        -------
        interior_mat : scipy.sparse.csr_matrix
        interior_inds : ndarray of int
        """
        from findiff.cells import CellBoundaryConditions

        if isinstance(bc, CellBoundaryConditions):
            if operator is not None:
                mat = bc.matrix(operator)[0]
            return sparse.csr_matrix(mat), np.arange(mat.shape[0])
        N = mat.shape[0]
        boundary_inds = np.unique(list(bc.row_inds()))
        interior_mask = np.ones(N, dtype=bool)
        interior_mask[boundary_inds] = False
        interior_inds = np.where(interior_mask)[0]
        return sparse.csr_matrix(
            mat[np.ix_(interior_inds, interior_inds)]
        ), interior_inds

    def _reconstruct_eigenvectors(self, vecs, interior_inds, N, shape, k):
        """Pad interior eigenvectors with zeros at boundary DOFs and reshape."""
        full = np.zeros((N, k), dtype=vecs.dtype)
        full[interior_inds, :] = vecs
        return full.reshape(*shape, k)

    def eigs(
        self,
        shape: Shape,
        k: int = 6,
        which: str | None = None,
        sigma: complex | None = None,
        bc: BoundaryConditions | None = None,
        M: Any = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Compute k eigenvalues and eigenvectors of this operator.

        Solves :math:`L u = \lambda u` (standard) or
        :math:`L u = \lambda M u` (generalized) using
        ``scipy.sparse.linalg.eigs`` for general (non-symmetric) matrices.

        Parameters
        ----------
        shape : tuple of ints
            Grid shape.
        k : int
            Number of eigenvalues to compute.
        which : str or None
            Which eigenvalues: 'SR' (smallest real), 'LR', 'SM', 'LM'.
            Default: 'SR', or with *sigma* 'LM', which selects the
            eigenvalues closest to *sigma*.
        sigma : float or None
            Shift for shift-invert mode: finds the eigenvalues closest to
            *sigma*.
        bc : BoundaryConditions, CellBoundaryConditions or None
            Boundary DOFs are eliminated (homogeneous Dirichlet). With
            CellBoundaryConditions, the conditions on the faces are
            homogeneous (their values are ignored) and every cell stays.
        M : Expression or None
            RHS operator for generalized problem.
        kwargs
            Passed to ``scipy.sparse.linalg.eigs``.

        Returns
        -------
        eigenvalues : ndarray of shape (k,)
            Sorted by real part ascending.
        eigenvectors : ndarray
            Shape ``(\\*shape, k)``.  ``eigenvectors[..., i]`` is the
            *i*-th eigenvector on the grid.
        """
        from scipy.sparse.linalg import eigs as _eigs

        shape = _as_shape(shape)
        A = self._square_matrix(shape, "An eigenvalue problem")
        B = M._square_matrix(shape, "An eigenvalue problem") if M is not None else None

        if bc is not None:
            A, interior_inds = self._eliminate_boundary_dofs(A, bc, self)
            if B is not None:
                B = self._eliminate_boundary_dofs(B, bc)[0]

        eig_kwargs = dict(k=k, which=_default_which(which, sigma, "SR"), **kwargs)
        if sigma is not None:
            eig_kwargs["sigma"] = sigma
        if B is not None:
            eig_kwargs["M"] = B

        eigenvalues, eigenvectors = _eigs(A, **eig_kwargs)

        idx = np.argsort(eigenvalues.real)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        N = np.prod(shape)
        if bc is not None:
            eigenvectors = self._reconstruct_eigenvectors(
                eigenvectors, interior_inds, N, shape, k
            )
        else:
            eigenvectors = eigenvectors.reshape(*shape, k)

        return eigenvalues, eigenvectors

    def eigsh(
        self,
        shape: Shape,
        k: int = 6,
        which: str | None = None,
        sigma: float | None = None,
        bc: BoundaryConditions | None = None,
        M: Any = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Compute k eigenvalues and eigenvectors of this symmetric operator.

        Like :meth:`eigs`, but uses ``scipy.sparse.linalg.eigsh`` which is
        more efficient for symmetric/Hermitian operators (e.g. Laplacian).
        Eigenvalues are guaranteed real.

        The matrix of the operator must be symmetric (after the boundary
        points have been eliminated).  This is the case for symmetric
        operators on periodic grids and for second order accuracy with
        Dirichlet boundary conditions.  One-sided stencils near a
        non-periodic boundary (``acc > 2``) and non-uniform grids give
        non-symmetric matrices; a ``ValueError`` is raised then, use
        :meth:`eigs` instead.

        Parameters
        ----------
        shape : tuple of ints
            Grid shape.
        k : int
            Number of eigenvalues to compute.
        which : str or None
            Which eigenvalues: 'SM' (smallest magnitude), 'LM', 'SA'
            (smallest algebraic), 'LA', 'BE'. Default: 'SM', or with
            *sigma* 'LM', which selects the eigenvalues closest to *sigma*.
        sigma : float or None
            Shift for shift-invert mode: finds the eigenvalues closest to
            *sigma*.
        bc : BoundaryConditions, CellBoundaryConditions or None
            Boundary DOFs are eliminated (homogeneous Dirichlet). With
            CellBoundaryConditions, the conditions on the faces are
            homogeneous (their values are ignored) and every cell stays.
        M : Expression or None
            RHS operator for generalized problem.
        kwargs
            Passed to ``scipy.sparse.linalg.eigsh``.

        Returns
        -------
        eigenvalues : ndarray of shape (k,)
            Real eigenvalues sorted ascending.
        eigenvectors : ndarray
            Shape ``(\\*shape, k)``.  ``eigenvectors[..., i]`` is the
            *i*-th eigenvector on the grid.
        """
        from scipy.sparse.linalg import eigsh as _eigsh

        shape = _as_shape(shape)
        A = self._square_matrix(shape, "An eigenvalue problem")
        B = M._square_matrix(shape, "An eigenvalue problem") if M is not None else None

        if bc is not None:
            A, interior_inds = self._eliminate_boundary_dofs(A, bc, self)
            if B is not None:
                B = self._eliminate_boundary_dofs(B, bc)[0]

        _require_hermitian(A, "The matrix of the operator")
        if B is not None:
            _require_hermitian(B, "The matrix of M")

        eig_kwargs = dict(k=k, which=_default_which(which, sigma, "SM"), **kwargs)
        if sigma is not None:
            eig_kwargs["sigma"] = sigma
        if B is not None:
            eig_kwargs["M"] = B

        eigenvalues, eigenvectors = _eigsh(A, **eig_kwargs)

        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        N = np.prod(shape)
        if bc is not None:
            eigenvectors = self._reconstruct_eigenvectors(
                eigenvectors, interior_inds, N, shape, k
            )
        else:
            eigenvectors = eigenvectors.reshape(*shape, k)

        return eigenvalues, eigenvectors


def _default_which(which, sigma, default):
    """The eigenvalues to look for: in shift-invert mode, ARPACK finds the
    eigenvalues closest to sigma with which='LM'. Other choices refer to the
    transformed eigenvalues 1 / (lambda - sigma) and give surprising results
    (eigs) or do not converge (eigsh)."""
    if which is not None:
        return which
    return "LM" if sigma is not None else default


class FieldOperator(Expression):
    """An operator that multiplies an array pointwise."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def __str__(self):
        if is_array(self.value) and np.ndim(self.value) > 0:
            return "f(x)"
        return str(self.value)

    def __call__(self, f, *args, **kwargs):
        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        if isinstance(f, (list, tuple)):
            # a number times a list would repeat the list
            f = np.asarray(f)
        return self.value * f

    def matrix(self, shape: Shape) -> sparse.spmatrix:
        shape = _as_shape(shape)
        try:
            diag_values = np.broadcast_to(np.asarray(self.value), shape)
        except ValueError:
            raise ValueError(
                "A coefficient array of shape %r does not fit the grid shape %r."
                % (np.shape(self.value), shape)
            ) from None
        dtype = np.result_type(diag_values.dtype, float)
        return sparse.diags(diag_values.reshape(-1).astype(dtype))


class ScalarOperator(FieldOperator):
    """A multiple of the identity operator."""

    def __init__(self, value):
        if not isinstance(value, numbers.Number):
            raise ValueError("Expected number, got " + str(type(value)))
        super().__init__(value)

    def __str__(self):
        return str(self.value)

    def matrix(self, shape: Shape) -> sparse.spmatrix:
        siz = int(np.prod(shape))
        dtype = np.result_type(self.value, float)
        return sparse.diags(np.full(siz, self.value, dtype=dtype), format="csr")


class Identity(ScalarOperator):
    """The identity operator."""

    def __init__(self) -> None:
        super().__init__(1)

    def __str__(self):
        return "I"


class BinaryOperation(Expression):
    @property
    def left(self):
        return self.children[0]

    @property
    def right(self):
        return self.children[1]


class Add(BinaryOperation):
    def __init__(self, left, right):
        if isinstance(left, numbers.Number) or is_array(left):
            left = FieldOperator(left)
        if isinstance(right, numbers.Number) or is_array(right):
            right = FieldOperator(right)
        super().__init__()
        self.children = [left, right]

    def __call__(self, f, *args, **kwargs):
        return self.left(f, *args, **kwargs) + self.right(f, *args, **kwargs)

    def __str__(self):
        return f"{self.left} + {self.right}"

    def matrix(self, shape: Shape) -> sparse.spmatrix:
        self.output_shape(shape)
        return self.left.matrix(shape) + self.right.matrix(shape)

    def output_shape(self, shape: Shape) -> tuple[int, ...]:
        left = self.left.output_shape(shape)
        right = self.right.output_shape(shape)
        if left != right:
            raise ValueError(
                "Cannot add operators that return arrays of different shapes "
                "(%r and %r for input of shape %r)." % (left, right, _as_shape(shape))
            )
        return left

    def _output_shift(self, shape: Shape) -> tuple[float, ...]:
        left = self.left._output_shift(shape)
        right = self.right._output_shift(shape)
        if left != right:
            raise ValueError(
                "Cannot add operators that return values at different points "
                "of a staggered grid."
            )
        return left


class Mul(BinaryOperation):
    def __init__(self, left, right):
        if isinstance(left, numbers.Number) or is_array(left):
            left = FieldOperator(left)
        if isinstance(right, numbers.Number) or is_array(right):
            right = FieldOperator(right)
        super().__init__()
        self.children = [left, right]

    def __call__(self, f, *args, **kwargs):
        return self.left(self.right(f, *args, **kwargs), *args, **kwargs)

    def __str__(self):
        left_str = str(self.left)
        right_str = str(self.right)
        if isinstance(self.left, Add):
            left_str = f"({left_str})"
        if isinstance(self.right, Add):
            right_str = f"({right_str})"
        return f"{left_str} * {right_str}"

    def matrix(self, shape: Shape) -> sparse.spmatrix:
        inner = self.right.output_shape(shape)
        return self.left.matrix(inner) @ self.right.matrix(shape)

    def output_shape(self, shape: Shape) -> tuple[int, ...]:
        return self.left.output_shape(self.right.output_shape(shape))

    def _output_shift(self, shape: Shape) -> tuple[float, ...]:
        inner = self.right.output_shape(shape)
        return tuple(
            a + b
            for a, b in zip(
                self.left._output_shift(inner), self.right._output_shift(shape)
            )
        )


class Diff(Expression):
    DEFAULT_ACC = 2

    def __init__(
        self,
        dim: int,
        axis: GridAxis | None = None,
        acc: int = DEFAULT_ACC,
        scheme: CompactScheme | None = None,
        boundary: str = "one-sided",
        to: str | None = None,
        upwind: Any = None,
        optimized: int | None = None,
    ) -> None:
        """Initializes a Diff instance.

        Parameters
        ----------
        dim: int
            The 0-based index of the axis along which to take the derivative.
        axis: GridAxis
            The grid axis.
        acc: (optional) int
            The accuracy order to use. Must be a positive even number.
        scheme: CompactScheme or None
            Allows to activate the compact (implicit) finite difference scheme (see documentation
            for CompactScheme). If None, standard explicit finite differences will be used.
        boundary: str
            How points near a non-periodic boundary are treated: ``"one-sided"``
            (default) uses one-sided stencils of accuracy order `acc`;
            ``"centered"`` uses the widest centered stencil that fits (on
            non-uniform grids, the one with as many points on either side),
            which is less accurate near the boundary but keeps time-dependent
            problems stable for high `acc`.
        to: str or None
            On a staggered grid: ``"midpoints"`` takes values on the grid
            points (nodes) and returns the derivative at the midpoints between
            them, ``"nodes"`` the other way around. None (default) returns
            the derivative on the same points.
        upwind: number, array or None
            The velocity (or just its sign) for upwind stencils of the first
            derivative, which take more points from the side the flow comes
            from (one more for odd `acc`, two more for even `acc`). An array
            chooses the side point by point. With
            `upwind`, `acc` can be any positive integer.
        optimized: int or None
            The number of points of a dispersion-optimized stencil in the
            interior (Tam and Webb), which keeps the accuracy order `acc` and
            uses the remaining weights to resolve short waves. None
            (default) uses the standard stencil.
        """
        super().__init__()

        _check_scheme(scheme)
        if boundary not in ("one-sided", "centered"):
            raise ValueError(
                "Unknown boundary closure %r; use 'one-sided' or 'centered'."
                % (boundary,)
            )
        check_location(to)
        if to is not None and boundary != "one-sided":
            raise ValueError(
                "boundary='centered' is not supported on staggered grids (`to`)."
            )
        check_velocity(upwind)
        if upwind is not None and (scheme is not None or to is not None):
            raise ValueError(
                "Upwind stencils (`upwind`) cannot be combined with compact "
                "schemes or staggered grids."
            )
        if upwind is not None and boundary != "one-sided":
            raise ValueError("boundary='centered' is not supported with `upwind`.")
        _check_optimized(optimized)
        if optimized is not None and (
            scheme is not None
            or to is not None
            or upwind is not None
            or boundary != "one-sided"
        ):
            raise ValueError(
                "Optimized stencils (`optimized`) cannot be combined with compact "
                "schemes, staggered grids, upwind stencils or boundary='centered'."
            )
        self.optimized = optimized
        self.to = to
        self.upwind = upwind
        self.set_axis(axis)
        self.dim = dim
        self.acc = acc
        self._order = 1
        self._differentiator = None
        self.scheme = scheme
        self.boundary = boundary

    def set_grid(self, grid: Any) -> None:
        super().set_grid(grid)
        self.set_axis(self.grid.get_axis(self.dim))

    def set_axis(self, axis: GridAxis):
        self._axis = axis
        self._differentiator = None
        self.__dict__.pop("_other_differentiators", None)

    def __str__(self):
        if self._order == 0:
            text = f"I_{self._axis_label}"
        elif self._order == 1:
            text = f"d/d{self._axis_label}"
        else:
            text = f"d{self._order}/d{self._axis_label}{self._order}"
        if self.to is not None:
            text += f"[->{self.to}]"
        if self.upwind is not None:
            text += "[upwind]"
        return text

    @property
    def _axis_label(self):
        if isinstance(self.dim, str):
            return self.dim
        labels = "xyzwvuts"
        if 0 <= self.dim < len(labels):
            return labels[self.dim]
        if self.dim < 0:
            return f"x[{self.dim}]"
        return f"x{self.dim}"

    def set_accuracy(self, acc: int) -> None:
        """Sets the requested accuracy order.

        Parameters
        ----------
        acc: int
            The accuracy order. Must be a positive, even number.
        """
        if acc != self.acc:
            self._differentiator = None
        super().set_accuracy(acc)

    def set_scheme(self, scheme: CompactScheme | None = None) -> None:
        """Allows to activate using compact (implicit) finite differences."""
        _check_scheme(scheme)
        self.scheme = scheme
        self._differentiator = None
        # The cached differentiators are looked up by the id of the scheme,
        # which a new scheme can reuse once the old one is gone.
        self.__dict__.pop("_other_differentiators", None)

    def _effective_scheme(self):
        """The compact scheme this derivative is computed with."""
        if self.to is not None:
            return self.scheme.staggered(self.order)
        return self.scheme.for_deriv(self.order)

    def _more_accurate_scheme(self):
        """A compact scheme like the one of this derivative, but with an
        accuracy order higher by two (for estimate_error)."""
        from findiff.compact import CompactScheme

        scheme = self._effective_scheme()
        acc = scheme.get_accuracy(self.order)
        return CompactScheme.from_accuracy(
            acc + 2, self.order, len(scheme.left), staggered=scheme._staggered
        )

    @property
    def axis(self):
        return self._axis

    @property
    def location(self) -> str:
        """Where the values live: ``"nodes"`` or ``"cells"`` (the centers of
        cells, see :class:`~findiff.CellBoundaryConditions`)."""
        return getattr(self._axis, "location", "nodes")

    @property
    def order(self):
        """Returns the order of the derivative."""
        return self._order

    def __call__(self, f: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        """Applies the differential operator.

        Parameters
        ----------
        f : array-like
            The values of the function on the grid.
        acc : int, optional
            Accuracy order for this call only; the operator keeps its own
            accuracy order (see :meth:`set_accuracy`).

        Returns
        -------
        numpy.ndarray
            The derivative, with the shape of `f`. Single precision input
            gives a single precision result.
        """

        if isinstance(f, Expression):
            f = f(*args, **kwargs)
        if isinstance(f, (list, tuple)):
            f = np.asarray(f)

        # An accuracy order passed with the call applies to this call only
        # and leaves the operator unchanged.
        acc = kwargs.get("acc")
        differentiator = self._differentiator_for(
            self.acc if acc is None else acc, np.ndim(f)
        )
        return _keep_precision(differentiator(f), f)

    def _differentiator_for(self, acc, ndim):
        """The differentiator for arrays of *ndim* dimensions.

        Resolves a negative axis, which counts from the last axis of the
        array, and an accuracy order other than the one of the operator.
        """
        if isinstance(self.dim, str):
            raise TypeError(
                "Diff(%r) refers to a dimension by its name; apply it to an "
                "xarray.DataArray, or use the index of the axis." % (self.dim,)
            )
        if self.dim >= 0 and acc == self.acc:
            return self.differentiator
        axis = self.axis
        dim = self.dim
        if dim < 0:
            dim += ndim
            if dim < 0:
                raise ValueError(
                    "Cannot differentiate along axis %d of an array with %d "
                    "dimension%s." % (self.dim, ndim, "" if ndim == 1 else "s")
                )
            if axis is not None:
                axis = axis.with_dim(dim)
        cache = self.__dict__.setdefault("_other_differentiators", {})
        key = (
            acc,
            dim,
            self.order,
            id(self.axis),
            id(self.scheme),
            self.boundary,
            self.to,
            id(self.upwind),
            self.optimized,
        )
        if key not in cache:
            if len(cache) >= 8:
                cache.clear()
            cache[key] = self._build(self.order, axis, acc)
        return cache[key]

    def _build(self, order, axis, acc):
        if self.upwind is not None:
            if order != 1:
                raise NotImplementedError(
                    "Upwind stencils are only available for first derivatives."
                )
            dim = axis.dim if axis is not None else self.dim
            return UpwindDifferentiator(dim, axis, acc, self.upwind)
        if self.to is not None:
            dim = axis.dim if axis is not None else self.dim
            if self.scheme is not None:
                from findiff.compact import _CompactDiffRows

                if axis is None:
                    raise TypeError(
                        "No grid has been set for this derivative. Pass the grid "
                        "spacing or the coordinates when creating the Diff object, "
                        "or call set_grid."
                    )
                return _CompactDiffRows(
                    dim, order, axis, self.scheme.staggered(order), self.to
                )
            return StaggeredDifferentiator(dim, order, axis, acc, self.to)
        return build_differentiator(
            order, axis, acc, self.scheme, self.boundary, self.optimized
        )

    @property
    def differentiator(self):
        if self._differentiator is None:
            self._differentiator = self._build(self.order, self.axis, self.acc)
        return self._differentiator

    def matrix(self, shape: Shape) -> sparse.spmatrix:
        ndim = 1 if isinstance(shape, numbers.Integral) else len(shape)
        return self._differentiator_for(self.acc, ndim).matrix(shape)

    def output_shape(self, shape: Shape) -> tuple[int, ...]:
        shape = _as_shape(shape)
        if self.to is None:
            return shape
        return self._differentiator_for(self.acc, len(shape)).output_shape(shape)

    def _output_shift(self, shape: Shape) -> tuple[float, ...]:
        shape = _as_shape(shape)
        shift: list[float] = [0] * len(shape)
        if self.to is not None:
            dim = self.dim + len(shape) if self.dim < 0 else self.dim
            shift[dim] = 0.5 if self.to == "midpoints" else -0.5
        return tuple(shift)

    def __pow__(self, power: int) -> Expression:
        """Returns a Diff instance for a higher order derivative.

        On a staggered grid, the power 0 is the interpolation to the same
        points as the derivative.
        """
        power = _validate_power(power)
        if self.order == 0 or self.upwind is not None:
            # an interpolation or an upwind derivative, applied repeatedly
            return super().__pow__(power)
        if power == 0:
            if self.to is not None:
                return self._with_order(0)
            return Identity()
        return self._with_order(self.order * power)

    def __mul__(self, other: Any) -> Expression:
        """Multiplies with another operator.

        Derivatives along the same axis with the same settings are merged into
        one higher derivative. Otherwise the operators are applied one after
        the other, each with its own settings.
        """
        if isinstance(other, Diff) and self._has_same_settings(other):
            return self._with_order(self.order + other.order)
        return super().__mul__(other)

    def _with_order(self, order):
        """Returns a Diff instance like this one for another derivative order."""
        if not self.scheme:
            scheme = None
        elif self.to is not None:
            scheme = self.scheme.staggered(order)
        else:
            scheme = self.scheme.for_deriv(order)
        new_diff = Diff(
            self.dim,
            self.axis,
            acc=self.acc,
            scheme=scheme,
            boundary=self.boundary,
            to=self.to,
            optimized=self.optimized,
        )
        new_diff._order = order
        if hasattr(self, "_named"):
            new_diff._named = self._named
        return new_diff

    def _has_same_settings(self, other):
        """Checks if `other` differs from this instance at most in the derivative order."""
        if (self.dim, self.acc, self.boundary, self.to, self.optimized) != (
            other.dim,
            other.acc,
            other.boundary,
            other.to,
            other.optimized,
        ):
            return False
        if self.upwind is not None or other.upwind is not None:
            # upwind stencils exist for first derivatives only
            return False
        if 0 in (self.order, other.order):
            # an interpolation is not a derivative
            return False
        if not _is_same_axis(self.axis, other.axis):
            return False
        if not _is_same_named(
            getattr(self, "_named", None), getattr(other, "_named", None)
        ):
            return False
        if self.scheme is None or other.scheme is None:
            return self.scheme is other.scheme
        return self.scheme._family() == other.scheme._family()


def _check_optimized(optimized):
    if optimized is not None and (
        isinstance(optimized, bool)
        or not isinstance(optimized, numbers.Integral)
        or optimized < 3
        or optimized % 2 == 0
    ):
        raise ValueError(
            "`optimized` must be an odd integer >= 3 (the number of points of "
            "the stencil), got %r" % (optimized,)
        )


def _check_scheme(scheme):
    if scheme is not None and not isinstance(scheme, CompactScheme):
        raise TypeError(
            "scheme must be a CompactScheme or None, got %r. One-sided "
            "(forward or backward) differences are not selected here; see "
            "findiff.coefficients and findiff.Stencil for custom stencils." % (scheme,)
        )


def _validate_power(power):
    if isinstance(power, numbers.Real) and not isinstance(power, numbers.Integral):
        if float(power).is_integer():
            power = int(power)
    if isinstance(power, bool) or not isinstance(power, numbers.Integral) or power < 0:
        raise ValueError(
            "Operators can only be raised to non-negative integer powers, got %r."
            % (power,)
        )
    return int(power)


def _as_shape(shape):
    if isinstance(shape, numbers.Integral):
        return (int(shape),)
    return tuple(int(n) for n in shape)


def _require_hermitian(mat, name):
    mat = sparse.csr_matrix(mat)
    asymmetry = abs(mat - mat.getH())
    if asymmetry.nnz and asymmetry.max() > 1.0e-10 * abs(mat).max():
        raise ValueError(
            name + " is not symmetric, so eigsh cannot be used. One-sided "
            "stencils near a non-periodic boundary (acc > 2), missing boundary "
            "conditions or non-uniform grids lead to non-symmetric matrices. "
            "Use eigs instead."
        )


def _is_same_named(named, other):
    """Whether two derivatives along a dimension given by its name, which
    get their axes from the array, have the same settings."""
    if named is None or other is None:
        return named is other
    for key, value in named.items():
        if value is other[key]:
            continue
        if is_array(value) or is_array(other[key]):
            if not np.array_equal(value, other[key]):
                return False
        elif value != other[key]:
            return False
    return True


def _is_same_axis(axis, other):
    if axis is other:
        return True
    if type(axis) is not type(other) or (axis.dim, axis.periodic) != (
        other.dim,
        other.periodic,
    ):
        return False
    if isinstance(axis, EquidistantAxis):
        return axis.spacing == other.spacing
    if isinstance(axis, NonEquidistantAxis):
        return axis.period == other.period and np.array_equal(axis.coords, other.coords)
    return False
