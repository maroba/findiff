"""Fast solvers for operators with constant coefficients.

On a periodic grid, the matrix of an operator with constant coefficients is
diagonalized by the discrete Fourier transform; with Dirichlet conditions on
whole faces and a stencil of width 3 (``acc=2``), by the discrete sine
transform. The system is then solved with :math:`O(N \\log N)` operations.

:class:`FastPoisson` solves the Poisson equation this way.
:meth:`PDE.solve(solver="fft") <findiff.PDE.solve>` does the same for any
operator with constant coefficients, and ``preconditioner="fft"``
preconditions iterative solvers with the operator of averaged coefficients.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from scipy.sparse.linalg import LinearOperator

__all__ = ["FastPoisson"]

_KINDS = ("dirichlet", "periodic")


class _Spectral:
    """Solves A u = f on the interior grid `shape` for the matrix A of a
    constant-coefficient stencil, periodic or truncated (Dirichlet) along
    each axis, by the discrete Fourier and sine transforms."""

    def __init__(self, shape, kinds, stencil):
        self.shape = tuple(shape)
        self.kinds = tuple(kinds)
        self.stencil = stencil
        eigenvalues = np.zeros(self.shape, dtype=complex)
        angles = []
        for n, kind in zip(self.shape, self.kinds):
            if kind == "dirichlet":
                angles.append(np.pi * np.arange(1, n + 1) / (n + 1))
            else:
                angles.append(2 * np.pi * np.arange(n) / n)
        for offset, value in stencil.items():
            term = np.array(value, dtype=complex)
            for axis, (d, theta, kind) in enumerate(zip(offset, angles, self.kinds)):
                factor = (
                    np.cos(d * theta) if kind == "dirichlet" else np.exp(1j * d * theta)
                )
                index = [None] * len(self.shape)
                index[axis] = slice(None)
                term = term * factor[tuple(index)]
            eigenvalues = eigenvalues + term
        if np.all(
            np.abs(eigenvalues.imag) <= 1e-12 * max(np.abs(eigenvalues).max(), 1e-300)
        ):
            eigenvalues = eigenvalues.real
        self.eigenvalues = eigenvalues
        scale = np.abs(eigenvalues).max() if eigenvalues.size else 0.0
        self.zero = np.abs(eigenvalues) <= 1e-12 * scale
        with np.errstate(divide="ignore", invalid="ignore"):
            self._inverse = np.where(
                self.zero, 0, 1 / np.where(self.zero, 1, eigenvalues)
            )

    @property
    def singular(self):
        return bool(self.zero.any())

    def _transform(self, u, inverse):
        from scipy import fft

        def real_to_real(v, axis):
            transform = fft.idst if inverse else fft.dst
            if np.iscomplexobj(v):
                return transform(v.real, type=1, axis=axis) + 1j * transform(
                    v.imag, type=1, axis=axis
                )
            return transform(v, type=1, axis=axis)

        dirichlet = [k for k, kind in enumerate(self.kinds) if kind == "dirichlet"]
        periodic = [k for k, kind in enumerate(self.kinds) if kind == "periodic"]
        if not inverse:
            for axis in dirichlet:
                u = real_to_real(u, axis)
            if periodic:
                u = fft.fftn(u, axes=periodic)
        else:
            if periodic:
                u = fft.ifftn(u, axes=periodic)
            for axis in dirichlet:
                u = real_to_real(u, axis)
        return u

    def _finish(self, result, real):
        return result.real if real and np.iscomplexobj(result) else result

    def solve(self, f):
        """The solution of A u = f, without the modes of eigenvalue 0."""
        f = np.asarray(f).reshape(self.shape)
        real = not np.iscomplexobj(f) and self._hermitian()
        return self._finish(
            self._transform(self._transform(f, False) * self._inverse, True), real
        )

    def apply(self, u):
        """A u."""
        u = np.asarray(u).reshape(self.shape)
        real = not np.iscomplexobj(u) and self._hermitian()
        return self._finish(
            self._transform(self._transform(u, False) * self.eigenvalues, True), real
        )

    def _hermitian(self):
        # a real stencil maps real arrays to real arrays
        return all(np.isrealobj(np.asarray(value)) for value in self.stencil.values())

    def residual_of_zero_modes(self, f):
        """The part of f in the modes of eigenvalue 0, relative to f."""
        coefficients = self._transform(np.asarray(f).reshape(self.shape), False)
        norm = np.linalg.norm(coefficients)
        return float(np.linalg.norm(coefficients[self.zero]) / norm) if norm else 0.0


# ---------------------------------------------------------------------------
# From the matrix of a PDE
# ---------------------------------------------------------------------------


_NOT_SUITED = (
    "solver='fft' needs a linear operator with constant coefficients on an "
    "equidistant grid that is periodic or has Dirichlet conditions on whole "
    "faces, with a stencil of width 3 along the axes with Dirichlet "
    "conditions (acc=2). {reason} For other operators, use an iterative "
    "solver with preconditioner='fft', e.g. solve(solver='gmres', "
    "preconditioner='fft')."
)


class _MatrixSolver:
    """Solves A x = b for the matrix A of a PDE whose boundary rows `rows`
    are Dirichlet conditions on whole faces and whose interior rows have a
    constant stencil. With `exact=False`, the stencil is the average of the
    interior rows, which gives a preconditioner."""

    def __init__(self, A, shape, rows, exact=True):
        A = sparse.csr_matrix(A)
        shape = tuple(int(n) for n in shape)
        size = int(np.prod(shape))
        if A.shape != (size, size):
            raise ValueError(
                _NOT_SUITED.format(reason="The system is not a single grid function.")
            )
        rows = np.unique(np.asarray(rows, dtype=int))
        is_bc = np.zeros(size, dtype=bool)
        is_bc[rows] = True
        is_bc = is_bc.reshape(shape)
        kinds = []
        for axis, n in enumerate(shape):
            faces = (is_bc.take(0, axis=axis).all(), is_bc.take(n - 1, axis=axis).all())
            kinds.append("dirichlet" if all(faces) and n > 2 else "periodic")
        expected = np.zeros(shape, dtype=bool)
        for axis, kind in enumerate(kinds):
            if kind == "dirichlet":
                index = [slice(None)] * len(shape)
                for side in (0, -1):
                    index[axis] = side
                    expected[tuple(index)] = True
        if not np.array_equal(expected, is_bc):
            if not exact:
                raise ValueError(
                    "preconditioner='fft' needs boundary conditions on whole "
                    "faces of the grid, or a periodic grid. Use another "
                    "preconditioner, for example 'ilu' or 'multigrid'."
                )
            raise ValueError(
                _NOT_SUITED.format(
                    reason="The boundary conditions do not cover whole faces of "
                    "the grid."
                )
            )
        # the rows of the boundary conditions must fix the values; the
        # preconditioner takes the diagonal of other conditions (Neumann,
        # Robin) for them
        bc_rows = A[rows]
        diagonal = np.asarray(A.diagonal())[rows]
        if np.any(diagonal == 0) and not exact:
            raise ValueError(
                "preconditioner='fft' needs boundary conditions that contain "
                "the value at their own point, as Dirichlet conditions and "
                "one-sided derivatives do. Use another preconditioner, for "
                "example 'ilu' or 'multigrid'."
            )
        if (
            exact
            and bc_rows.nnz
            and (
                np.any(diagonal == 0)
                or bc_rows.count_nonzero() != np.count_nonzero(diagonal)
            )
        ):
            raise ValueError(
                _NOT_SUITED.format(
                    reason="The boundary conditions are not all of Dirichlet type."
                )
            )
        self.size = size
        self.dtype = A.dtype
        self.rows = rows
        self.diagonal = diagonal
        inner_mask = ~is_bc.reshape(-1)
        self.inner = np.nonzero(inner_mask)[0]
        inner_shape = tuple(
            n - 2 if kind == "dirichlet" else n for n, kind in zip(shape, kinds)
        )
        interior = A[self.inner]
        self.coupling = interior[:, rows]
        A_II = interior[:, self.inner]
        stencil = _stencil(A_II, inner_shape, kinds, exact)
        self.spectral = _Spectral(inner_shape, kinds, stencil)
        self.kinds = tuple(kinds)
        if exact:
            _verify(A_II, self.spectral)

    def solve(self, b):
        b = np.asarray(b).reshape(-1)
        dtype = np.result_type(b.dtype, self.dtype, float)
        x = np.zeros(self.size, dtype=dtype)
        if len(self.rows):
            x[self.rows] = b[self.rows] / self.diagonal
        rhs = b[self.inner]
        if len(self.rows):
            rhs = rhs - self.coupling @ x[self.rows]
        x[self.inner] = self.spectral.solve(rhs).reshape(-1)
        return x

    def zero_mode_residual(self, b):
        b = np.asarray(b).reshape(-1)
        rhs = b[self.inner]
        if len(self.rows):
            rhs = rhs - self.coupling @ (b[self.rows] / self.diagonal)
        return self.spectral.residual_of_zero_modes(rhs)

    def aslinearoperator(self):
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator(
            (self.size, self.size),
            matvec=self.solve,
            dtype=np.result_type(self.dtype, float),
        )


def _stencil(A_II, shape, kinds, exact):
    """The stencil of the interior matrix: offsets (along the periodic axes
    modulo the length) and coefficients, from the middle row (`exact`) or
    averaged over all rows."""
    ndim = len(shape)
    coo = A_II.tocoo()
    if exact:
        middle = np.ravel_multi_index(tuple(n // 2 for n in shape), shape)
        keep = coo.row == middle
        row, col, values = coo.row[keep], coo.col[keep], coo.data[keep]
        weight = 1.0
    else:
        # the mean over the rows away from the Dirichlet faces, whose
        # stencils are neither truncated nor one-sided
        row, col, values = coo.row, coo.col, coo.data
        rows = np.array(np.unravel_index(row, shape))
        middle = np.ravel_multi_index(tuple(n // 2 for n in shape), shape)
        cols = np.array(np.unravel_index(col[row == middle], shape))
        far = np.ones(len(row), dtype=bool)
        count = 1
        for axis, (n, kind) in enumerate(zip(shape, kinds)):
            if kind == "dirichlet":
                width = int(np.abs(cols[axis] - n // 2).max(initial=0))
                inside = (rows[axis] >= width) & (rows[axis] <= n - 1 - width)
                if inside.any():
                    far &= inside
                    count *= n - 2 * width
            else:
                count *= n
        row, col, values = row[far], col[far], values[far]
        weight = 1.0 / count
    rows = np.array(np.unravel_index(row, shape))
    cols = np.array(np.unravel_index(col, shape))
    offsets = cols - rows
    for axis, (n, kind) in enumerate(zip(shape, kinds)):
        if kind == "periodic":
            offsets[axis] = (offsets[axis] + n // 2) % n - n // 2
    stencil: dict = {}
    for offset, value in zip(map(tuple, offsets.T), values):
        stencil[offset] = stencil.get(offset, 0) + weight * value
    dirichlet = [k for k in range(ndim) if kinds[k] == "dirichlet"]
    if exact:
        for axis in dirichlet:
            if shape[axis] == 2:
                # the row has one neighbor only; the other half of the
                # stencil follows from the symmetry, which `_verify` checks
                # on the whole matrix
                for offset, value in list(stencil.items()):
                    mirrored = list(offset)
                    mirrored[axis] = -offset[axis]
                    stencil.setdefault(tuple(mirrored), value)
        for offset, value in stencil.items():
            for axis in dirichlet:
                mirrored = list(offset)
                mirrored[axis] = -offset[axis]
                if abs(offset[axis]) > 1 or not np.isclose(
                    stencil.get(tuple(mirrored), 0), value, rtol=1e-10, atol=0
                ):
                    raise ValueError(
                        _NOT_SUITED.format(
                            reason="The stencil along axis %d, which has Dirichlet "
                            "conditions, is wider than 3 points or not symmetric."
                            % axis
                        )
                    )
        return stencil
    # the preconditioner: what the sine transform diagonalizes. Wider
    # stencils along the Dirichlet axes are moved to the offsets -1, 0 and 1
    # with the weights of quadratic interpolation, which keeps the sum, the
    # first and the second moment (a wide second derivative becomes the one
    # of width 3).
    result = stencil
    for axis in dirichlet:
        narrow: dict = {}
        for offset, value in result.items():
            d = offset[axis]
            if abs(d) <= 1:
                parts = [(d, 1.0)]
            else:
                parts = [(1, (d * d + d) / 2), (-1, (d * d - d) / 2), (0, 1.0 - d * d)]
            for new, weight in parts:
                key = list(offset)
                key[axis] = new
                key_t = tuple(key)
                narrow[key_t] = narrow.get(key_t, 0) + weight * value
        result = narrow
    for axis in dirichlet:
        symmetric: dict = {}
        for offset, value in result.items():
            mirrored = list(offset)
            mirrored[axis] = -offset[axis]
            symmetric[offset] = 0.5 * (value + result.get(tuple(mirrored), 0))
        result = symmetric
    return result


def _verify(A_II, spectral):
    """Raises a ValueError if the transforms do not reproduce the matrix,
    e.g. for variable coefficients."""
    rng = np.random.default_rng(0)
    scale = float(abs(A_II).sum(axis=1).max()) or 1.0
    for _ in range(2):
        v = rng.standard_normal(A_II.shape[0])
        difference = A_II @ v - spectral.apply(v).reshape(-1)
        if np.linalg.norm(difference) > 1e-10 * scale * np.linalg.norm(v):
            raise ValueError(
                _NOT_SUITED.format(
                    reason="The coefficients of this operator vary over the grid, "
                    "or the grid is not equidistant."
                )
            )


def _fft_solve(A, b, shape, rows, singular_message=None, stacklevel=4):
    """Solves A x = b exactly with the transforms (solver='fft')."""
    solver = _MatrixSolver(A, shape, rows, exact=True)
    if solver.spectral.singular:
        residual = solver.zero_mode_residual(b)
        if residual > 1e-8:
            warnings.warn(
                "The system is singular and the right hand side is not compatible "
                "with it (its part in the null space is %.2g of the whole), so it "
                "has no solution; the solution of the system without that part is "
                "returned. %s"
                % (
                    residual,
                    "For a periodic Poisson equation, the right hand side "
                    "must have a vanishing mean.",
                ),
                RuntimeWarning,
                stacklevel=stacklevel,
            )
    return solver, solver.solve(b)


def _fft_preconditioner(A, shape, rows):
    return _MatrixSolver(A, shape, rows, exact=False).aslinearoperator()


# ---------------------------------------------------------------------------
# The public solver for the Poisson equation
# ---------------------------------------------------------------------------


class FastPoisson:
    r"""A fast solver for the Poisson equation :math:`\nabla^2 u = f`.

    The finite difference Laplacian on an equidistant grid is diagonalized by
    the discrete Fourier transform along periodic axes and by the discrete
    sine transform along axes with Dirichlet conditions, so that the
    equation is solved with :math:`O(N \log N)` operations instead of a
    sparse factorization. The result agrees with that of :class:`~findiff.PDE`
    with the same operator and boundary conditions up to rounding errors.

    Parameters
    ----------
    shape : int or tuple of ints
        The shape of the grid, including the boundary points of the axes
        with Dirichlet conditions. Periodic axes have no boundary points
        (as for ``Diff(..., periodic=True)``, without the repeated endpoint).
    h : float or sequence of floats
        The grid spacing, or one spacing per axis.
    bc : str or sequence of str
        ``"dirichlet"`` or ``"periodic"``, for all axes or one per axis.
    acc : int
        The accuracy order of the second derivatives. Axes with Dirichlet
        conditions need ``acc=2``: the wider stencils of higher orders have
        one-sided stencils near the boundary, which the sine transform does
        not diagonalize.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import FastPoisson
    >>> x = np.linspace(0, 1, 101)
    >>> X, Y = np.meshgrid(x, x, indexing="ij")
    >>> solver = FastPoisson(X.shape, x[1] - x[0])
    >>> f = -2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    >>> u = solver.solve(f)  # u = 0 on the boundary
    >>> bool(np.abs(u - np.sin(np.pi * X) * np.sin(np.pi * Y)).max() < 1e-3)
    True

    .. versionadded:: 0.17.0
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        h: float | Sequence[float],
        bc: str | Sequence[str] = "dirichlet",
        acc: int = 2,
    ) -> None:
        from findiff.coefs import coefficients

        if isinstance(shape, numbers.Integral):
            shape = (int(shape),)
        shape = tuple(int(n) for n in shape)
        ndim = len(shape)
        if ndim == 0:
            raise ValueError("The grid needs at least one axis.")
        spacings = [h] * ndim if np.ndim(h) == 0 else list(h)  # type: ignore[arg-type,list-item]
        if len(spacings) != ndim:
            raise ValueError(
                "h has %d values, but the grid has %d axes." % (len(spacings), ndim)
            )
        if not all(np.isfinite(s) and s > 0 for s in spacings):
            raise ValueError("The grid spacings must be positive, got %r." % (h,))
        kinds = [bc] * ndim if isinstance(bc, str) else list(bc)
        if len(kinds) != ndim:
            raise ValueError(
                "bc has %d entries, but the grid has %d axes." % (len(kinds), ndim)
            )
        for kind in kinds:
            if kind not in _KINDS:
                raise ValueError(
                    "Unknown boundary condition %r; use 'dirichlet' or 'periodic'. "
                    "For Neumann or Robin conditions, solve a PDE with an "
                    "iterative solver and preconditioner='fft'." % (kind,)
                )
        if (
            isinstance(acc, bool)
            or not isinstance(acc, numbers.Integral)
            or acc < 2
            or acc % 2
        ):
            raise ValueError("acc must be a positive even integer, got %r." % (acc,))
        if acc != 2 and "dirichlet" in kinds:
            raise ValueError(
                "Axes with Dirichlet conditions need acc=2: the wider stencils of "
                "higher orders have one-sided stencils near the boundary, which "
                "the sine transform does not diagonalize. Solve a PDE with "
                "solver='gmres' and preconditioner='fft' instead."
            )
        for n, kind in zip(shape, kinds):
            if n < (3 if kind == "dirichlet" else acc + 1):
                raise ValueError(
                    "The grid of shape %r is too small for the stencils." % (shape,)
                )
        central = coefficients(2, acc)["center"]
        stencil: dict = {}
        for axis, spacing in enumerate(spacings):
            for offset, coefficient in zip(central["offsets"], central["coefficients"]):
                key = [0] * ndim
                key[axis] = int(offset)
                key_t = tuple(key)
                stencil[key_t] = stencil.get(key_t, 0) + float(coefficient) / spacing**2
        self.shape = shape
        self.h = tuple(float(s) for s in spacings)
        self.bc = tuple(kinds)
        self.acc = int(acc)
        self._stencil = stencil
        inner_shape = tuple(
            n - 2 if kind == "dirichlet" else n for n, kind in zip(shape, kinds)
        )
        self._spectral = _Spectral(inner_shape, kinds, stencil)

    @property
    def eigenvalues(self) -> np.ndarray:
        """The eigenvalues of the discrete Laplacian on the interior grid, in
        the order of the transforms (sine modes 1, 2, ... along Dirichlet
        axes, Fourier modes 0, 1, ..., -1 along periodic axes)."""
        return np.asarray(self._spectral.eigenvalues)

    def _interior(self):
        return tuple(
            slice(1, -1) if kind == "dirichlet" else slice(None) for kind in self.bc
        )

    def solve(self, f: ArrayLike, boundary: ArrayLike = 0.0) -> np.ndarray:
        """Solves :math:`\\nabla^2 u = f`.

        Parameters
        ----------
        f : array_like
            The right hand side on the grid; its values on the boundary are
            not used.
        boundary : number or array_like
            The values of the solution on the faces with Dirichlet
            conditions: a number, or an array of the shape of the grid, of
            which only the boundary values are used.

        Returns
        -------
        ndarray
            The solution on the whole grid. If all axes are periodic, the
            solution is determined up to a constant only; the one of mean
            zero is returned, and a ``RuntimeWarning`` is issued if the mean
            of `f` does not vanish, so that there is no solution.
        """
        f = np.asarray(f)
        if f.shape != self.shape:
            raise ValueError(
                "f has shape %r, but the grid has shape %r." % (f.shape, self.shape)
            )
        dtype = np.result_type(f.dtype, np.asarray(boundary).dtype, float)
        u = np.zeros(self.shape, dtype=dtype)
        u[...] = boundary
        interior = self._interior()
        rhs = f[interior].astype(dtype)
        if "dirichlet" in self.bc:
            values = u.copy()
            values[interior] = 0
            rhs = rhs - self._apply_to_boundary(values)
        if (
            self._spectral.singular
            and self._spectral.residual_of_zero_modes(rhs) > 1e-8
        ):
            warnings.warn(
                "The right hand side of the periodic Poisson equation must have a "
                "vanishing mean; it was removed, so that the result solves the "
                "equation for f - mean(f).",
                RuntimeWarning,
                stacklevel=2,
            )
        u[interior] = self._spectral.solve(rhs)
        return u

    def aslinearoperator(self) -> LinearOperator:
        """The solver as a ``scipy.sparse.linalg.LinearOperator``, which maps
        a right hand side to the solution, with the values of the right hand
        side on the faces with Dirichlet conditions as the boundary values.

        This is the inverse of the matrix of :class:`~findiff.PDE` for the
        Laplacian with Dirichlet conditions, and a preconditioner for similar
        problems, also in matrix-free solves (``PDE.solve(...,
        matrix_free=True, preconditioner=...)``).
        """
        from scipy.sparse.linalg import LinearOperator

        def apply(b):
            b = np.reshape(b, self.shape)
            return self.solve(b, boundary=b).reshape(-1)

        size = int(np.prod(self.shape))
        return LinearOperator((size, size), matvec=apply, dtype=float)

    def _apply_to_boundary(self, values):
        """The stencil applied to the boundary values, at the interior points."""
        result = 0
        interior_shape = self._spectral.shape
        for offset, coefficient in self._stencil.items():
            index = []
            shifted = values
            for axis, (d, kind) in enumerate(zip(offset, self.bc)):
                if kind == "periodic":
                    shifted = np.roll(shifted, -d, axis=axis)
                    index.append(slice(None))
                else:
                    index.append(slice(1 + d, 1 + d + interior_shape[axis]))
            result = result + coefficient * shifted[tuple(index)]
        return result

    def __repr__(self) -> str:
        return "FastPoisson(shape=%r, h=%r, bc=%r, acc=%d)" % (
            self.shape,
            self.h if len(set(self.h)) > 1 else self.h[0],
            self.bc if len(set(self.bc)) > 1 else self.bc[0],
            self.acc,
        )
