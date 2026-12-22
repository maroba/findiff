"""Geometric multigrid for the linear systems of finite difference problems."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import LinearOperator, splu

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _coarse_indices(n):
    """Every second index of an axis with n points, always with the last."""
    indices = np.arange(0, n, 2)
    if indices[-1] != n - 1:
        indices = np.append(indices, n - 1)
    return indices


def _interpolation_1d(n, coarse):
    """Linear interpolation from the points `coarse` of an axis with n
    points to all of them, by their index."""
    rows, cols, values = [], [], []
    for j, (left, right) in enumerate(zip(coarse[:-1], coarse[1:])):
        for i in range(left, right):
            weight = (i - left) / (right - left)
            rows.append(i)
            cols.append(j)
            values.append(1 - weight)
            if weight:
                rows.append(i)
                cols.append(j + 1)
                values.append(weight)
    rows.append(n - 1)
    cols.append(len(coarse) - 1)
    values.append(1.0)
    return sparse.csr_matrix((values, (rows, cols)), shape=(n, len(coarse)))


def _kron_all(matrices):
    result = matrices[0]
    for m in matrices[1:]:
        result = sparse.kron(result, m, format="csr")
    return sparse.csr_matrix(result)


# The largest growth of the error per sweep of the smoother on a coarse grid.
_GROWTH = 1.1

# The restart length of GMRES, where the cycles precondition a system that
# they are not built from.
_RESTART = 30


class _UnsmoothableRows(ValueError):
    """Raised for matrices with diagonal entries of both signs, which the
    smoothers do not smooth."""


_ZERO_DIAGONAL = (
    "The matrix has zeros on its diagonal, so the smoother of multigrid "
    "cannot be used. Multigrid needs a matrix like that of a Laplacian, with "
    "boundary conditions in the rows of the boundary points."
)


def _row_scale(A, size, rows):
    """Factors that scale the rows of boundary conditions to the size and
    sign of the other rows: the rows of boundary conditions are of order
    one, those of a second derivative of order 1/h^2 and negative on the
    diagonal."""
    diagonal = A.diagonal()
    magnitude = np.abs(diagonal)
    if rows is None:
        typical = np.median(magnitude[magnitude > 0]) if np.any(magnitude) else 1.0
        selected = (magnitude > 0) & (
            (magnitude < 0.1 * typical) | (magnitude > 10 * typical)
        )
    else:
        selected = np.zeros(size, dtype=bool)
        selected[np.asarray(rows, dtype=int)] = True
        selected &= magnitude > 0
    others = diagonal[~selected & (magnitude > 0)].real
    typical = np.median(others) if len(others) else 1.0
    if typical == 0:
        typical = 1.0
    scale = np.ones(size, dtype=np.result_type(diagonal.dtype, float))
    scale[selected] = typical / diagonal[selected]
    return scale


def _sparse_inverse(B, largest=200):
    """The inverse of the sparse matrix B, by inverting each block of
    coupled unknowns on its own (all blocks of one size at once); None if a
    block is larger than `largest` or singular."""
    from scipy.sparse.csgraph import connected_components

    B = sparse.csr_matrix(B)
    pattern = sparse.csr_matrix((np.ones(B.nnz), B.indices, B.indptr), shape=B.shape)
    count, labels = connected_components(pattern, directed=True, connection="weak")
    sizes = np.bincount(labels, minlength=count)
    if sizes.max() > largest:
        return None
    order = np.argsort(labels, kind="stable")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    position = np.empty(len(labels), dtype=int)
    position[order] = np.arange(len(labels)) - starts[labels[order]]
    entries = B.tocoo()
    rows, cols, values = [], [], []
    for size in np.unique(sizes):
        members = np.nonzero(sizes == size)[0]
        group = np.full(count, -1)
        group[members] = np.arange(len(members))
        selected = sizes[labels[entries.row]] == size
        r, c = entries.row[selected], entries.col[selected]
        blocks = np.zeros((len(members), size, size), dtype=B.dtype)
        blocks[group[labels[r]], position[r], position[c]] = entries.data[selected]
        try:
            inverse = np.linalg.inv(blocks)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(inverse)):
            return None
        points = order[starts[members][:, None] + np.arange(size)]
        rows.append(np.broadcast_to(points[:, :, None], inverse.shape).reshape(-1))
        cols.append(np.broadcast_to(points[:, None, :], inverse.shape).reshape(-1))
        values.append(inverse.reshape(-1))
    return sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=B.shape,
    )


# Ratios of couplings before and after the elimination outside of
# [_SMALLEST_RATIO, 1 / _SMALLEST_RATIO] are not used for the row factors.
_SMALLEST_RATIO = 1e-3


def _balancing_factors(A, S, changed):
    """Positive factors for the rows of the Schur complement S that the
    elimination changed (`changed`, sorted), or None if no row needs one.

    A is the block of the inner points before the elimination. Eliminating a
    condition on a derivative leaves the rows next to it multiplied by a
    factor: with the one-sided stencil of order 2 for a Neumann condition,
    the row of the Laplacian next to the boundary becomes 2/3 of the row of
    the symmetric matrix. The Galerkin product R S P with R = P^T adds up
    rows of both kinds, and the coarse grids then correct less and less as
    the grid gets finer, down to divergence.

    The factors d undo this: for neighbors i and j the ratio of the
    couplings, (d_i S_ij) / (d_j S_ji), is brought back to A_ij / A_ji, that
    of the operator itself, so that a symmetric operator has a symmetric
    Schur complement again. The rows that did not change keep the factor 1.
    Where the rows that changed couple to each other, as along a face or at
    an edge between two faces, the conditions are fitted by least squares in
    log d, which is a small sparse system on these rows only."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    count = len(changed)
    if count == 0:
        return None
    size = A.shape[0]
    A = sparse.csr_matrix(A)
    A_rows, S_rows = A[changed], S[changed]
    # entry (k, j) of these is the entry (j, changed[k]) of the matrix
    A_cols = sparse.csr_matrix(sparse.csc_matrix(A)[:, changed].T)
    S_cols = sparse.csr_matrix(sparse.csc_matrix(S)[:, changed].T)
    # for each pair of neighbors, d_i / d_j = (A_ij S_ji) / (A_ji S_ij)
    numerator = sparse.coo_matrix(A_rows.multiply(S_cols))
    denominator = sparse.csr_matrix(A_cols.multiply(S_rows))
    k, j = numerator.row, numerator.col
    below = np.asarray(denominator[k, j]).reshape(-1)
    with np.errstate(all="ignore"):
        ratio = numerator.data / below
    # Only pairs whose couplings kept their signs have such a factor. A
    # coupling that the elimination all but cancelled would ask for a huge
    # one, which says nothing about the size of the row.
    usable = (
        (j != changed[k])
        & np.isfinite(ratio)
        & (ratio.real > _SMALLEST_RATIO)
        & (ratio.real < 1 / _SMALLEST_RATIO)
        & (np.abs(ratio.imag) <= 1e-8 * np.abs(ratio.real))
    )
    k, j = k[usable], j[usable]
    target = np.log(ratio.real[usable])
    if not len(k) or not np.any(np.abs(target) > 1e-12):
        return None

    # least squares for x = log d: sum over the pairs of (x_i - x_j - t_ij)^2
    # with x = 0 in the rows that did not change
    position = np.full(size, -1)
    position[changed] = np.arange(count)
    partner = position[j]
    degree = np.bincount(k, minlength=count).astype(float)
    rhs = np.bincount(k, weights=target, minlength=count)
    both = partner >= 0
    coupling = sparse.csr_matrix(
        (np.ones(int(both.sum())), (k[both], partner[both])), shape=(count, count)
    )
    # a group of rows without a neighbor that did not change has its factors
    # up to a common one only: keep the factor 1 in its first row
    anchored = np.bincount(k[~both], minlength=count) > 0
    groups, labels = connected_components(coupling, directed=False)
    free = np.ones(groups, dtype=bool)
    free[labels[anchored]] = False
    first = np.full(groups, count)
    np.minimum.at(first, labels, np.arange(count))
    degree[first[free]] += 1
    try:
        x = splu(sparse.csc_matrix(sparse.diags(degree) - coupling)).solve(rhs)
    except RuntimeError:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return np.exp(x)


class _Elimination:
    """The elimination of the rows of boundary conditions from a system
    whose other points form a box in the grid."""

    def __init__(self, inner, box, shape, inverse, B_bi, A_ib, S, rows, scale=None):
        self.inner = inner
        self.rows = rows
        self.shape = shape
        self.box = box
        self.inverse = inverse
        self.B_bi = B_bi
        self.A_ib = A_ib
        self.S = S
        # the factors of the rows of the inner system, or None for ones
        self.scale = scale

    @classmethod
    def build(cls, A, shape, rows):
        size = A.shape[0]
        rows = np.unique(np.asarray(rows, dtype=int).reshape(-1))
        mask = np.ones(size, dtype=bool)
        mask[rows] = False
        grid = mask.reshape(shape)
        if not grid.any():
            return None
        box = []
        for axis in range(len(shape)):
            other = tuple(a for a in range(len(shape)) if a != axis)
            present = np.nonzero(grid.any(axis=other))[0]
            box.append(slice(present[0], present[-1] + 1))
        box = tuple(box)
        if int(mask.sum()) != grid[box].size or not grid[box].all():
            return None
        inverse = _sparse_inverse(A[rows][:, rows])
        if inverse is None:
            return None
        inner = np.nonzero(mask)[0]
        B_bi = sparse.csr_matrix(A[rows][:, inner])
        A_ib = sparse.csr_matrix(A[inner][:, rows])
        A_ii = sparse.csr_matrix(A[inner][:, inner])
        change = sparse.csr_matrix(A_ib @ (inverse @ B_bi))
        change.eliminate_zeros()
        S = sparse.csr_matrix(A_ii - change)
        S.eliminate_zeros()
        # Dirichlet conditions change no row, since their B_bi is zero
        changed = np.nonzero(np.diff(change.indptr))[0]
        scale = None
        factors = _balancing_factors(A_ii, S, changed)
        if factors is not None:
            scale = np.ones(len(inner))
            scale[changed] = factors
            S = sparse.csr_matrix(sparse.diags(scale) @ S)
        inner_shape = tuple(int(s.stop - s.start) for s in box)
        return cls(inner, box, inner_shape, inverse, B_bi, A_ib, S, rows, scale)

    def reduce(self, b):
        """The right hand side of the inner system for the full one, b."""
        reduced = b[self.inner] - self.A_ib @ (self.inverse @ b[self.rows])
        return reduced if self.scale is None else self.scale * reduced

    def expand(self, x_inner, b):
        """The full solution from that of the inner system."""
        x = np.empty(len(b), dtype=np.result_type(x_inner.dtype, b.dtype))
        x[self.inner] = x_inner
        x[self.rows] = self.inverse @ (b[self.rows] - self.B_bi @ x_inner)
        return x


class _Level:
    def __init__(self, A, shape, omega):
        self.A = sparse.csr_matrix(A)
        self.shape = shape
        diagonal = self.A.diagonal()
        if np.any(diagonal == 0):
            raise ValueError(_ZERO_DIAGONAL)
        self.inverse_diagonal = 1.0 / diagonal
        self.omega = omega
        self.P = None
        self.R = None
        self._lower = None
        self._upper = None

    def jacobi_growth(self, steps=20):
        """An estimate of the spectral radius of the iteration matrix of
        weighted Jacobi, by the growth of a random vector."""
        x = np.random.default_rng(0).standard_normal(self.A.shape[0])
        norm = np.linalg.norm(x)
        start = norm
        for _ in range(steps):
            x = x - self.omega * self.inverse_diagonal * (self.A @ x)
            norm = np.linalg.norm(x)
            if not np.isfinite(norm) or norm == 0:
                break
        return float((norm / start) ** (1 / steps)) if np.isfinite(norm) else np.inf

    def jacobi(self, x, b, sweeps):
        for _ in range(sweeps):
            x = x + self.omega * self.inverse_diagonal * (b - self.A @ x)
        return x

    def gauss_seidel(self, x, b, sweeps, backward=False):
        from scipy.sparse.linalg import spsolve_triangular

        if self._lower is None:
            self._lower = sparse.csr_matrix(sparse.tril(self.A))
            self._upper = sparse.csr_matrix(sparse.triu(self.A))
        triangle, lower = (self._upper, False) if backward else (self._lower, True)
        for _ in range(sweeps):
            residual = b - self.A @ x
            if np.iscomplexobj(residual) and not np.iscomplexobj(triangle.data):
                step = spsolve_triangular(
                    triangle, residual.real, lower=lower
                ) + 1j * spsolve_triangular(triangle, residual.imag, lower=lower)
            else:
                step = spsolve_triangular(triangle, residual, lower=lower)
            x = x + step
        return x


class Multigrid:
    r"""Geometric multigrid for the linear system :math:`A x = b` of a
    finite difference problem on a grid of shape `shape`.

    The grids are coarsened by taking every second point along each axis
    (and always the last one), down to a few points per axis. The operator
    on each coarser grid is the Galerkin product :math:`A_c = R A P` with
    linear interpolation :math:`P` and restriction :math:`R = P^T`, so that
    any finite difference matrix of accuracy order 2 works, including
    variable coefficients, first derivatives and non-uniform grids.

    The rows of the boundary conditions (`rows`) are eliminated first if
    the other points form a box: the boundary values are expressed by the
    inner ones, :math:`u_b = B_{bb}^{-1}(b_b - B_{bi} u_i)`, and multigrid
    works on the inner points alone, where Dirichlet, Neumann and Robin
    conditions just change the stencils next to the boundary. The rows that
    a condition on a derivative changes are then multiplied by factors that
    restore the symmetry of the couplings between neighbors (3/2 next to a
    Neumann condition with its one-sided stencil of order 2), which the
    restriction :math:`R = P^T` relies on; the solution stays the same.
    Otherwise, the rows of the boundary conditions are scaled to the size
    and sign of the others. Conditions on derivatives that stay as rows, as
    with a further condition at a point inside the grid, or whose stencils
    have an accuracy order above 2, slow the cycles down or make them
    diverge on fine grids; use multigrid as a preconditioner then.

    One cycle smooths the error on the fine grid with a few sweeps of
    weighted Jacobi or Gauss-Seidel, corrects it with the solution of the
    residual equation on the coarser grid (solved by the same method,
    recursively), and smooths again. On the coarsest grid the system is
    solved directly. For elliptic problems such as the Poisson equation,
    each cycle reduces the error by a factor that does not depend on the
    grid, at a cost proportional to the number of grid points.

    Point smoothers need a matrix like that of a Laplacian. Multigrid
    converges slowly or not at all for strongly anisotropic coefficients,
    strong convection and indefinite problems such as the Helmholtz
    equation; there it still makes a useful preconditioner for GMRES. Where
    weighted Jacobi would amplify the error on a coarser grid, as for
    convection or waves that the grid does not resolve, the coarsening
    stops, and the system on the last grid is solved directly.

    The one-sided stencils of accuracy orders above 2 next to a boundary
    have diagonal entries of the wrong sign, which the smoothers do not
    smooth. For such a matrix, pass the matrix of the same problem with
    accuracy order 2 as `approximation`: the grids and cycles are built from
    it, and :meth:`solve` solves the system of `A` with GMRES, preconditioned
    by one cycle. The number of iterations does not depend on the grid
    either. :meth:`PDE.solve <findiff.PDE.solve>` and the implicit methods
    of :class:`~findiff.TimeDependentPDE` do this by themselves. Operators
    with the centered boundary stencils of ``Diff(..., boundary="centered")``
    need no approximation, at any accuracy order.

    Use it as a solver, :meth:`solve`, or as a preconditioner of a Krylov
    method, :meth:`aslinearoperator`. :meth:`PDE.solve <findiff.PDE.solve>`
    does both with ``solver="multigrid"`` and ``preconditioner="multigrid"``.

    Parameters
    ----------
    A : sparse matrix
        The matrix of the linear system, of size ``prod(shape)``, with the
        unknowns ordered like ``u.reshape(-1)``.
    shape : tuple of int
        The shape of the grid.
    smoother : {'jacobi', 'gauss-seidel'}
        Weighted Jacobi (default) or Gauss-Seidel, which sweeps forward
        before and backward after the coarse grid correction (symmetric).
    presmooth, postsmooth : int
        The number of smoothing sweeps before and after the coarse grid
        correction.
    omega : float or None
        The weight of Jacobi; by default 2/3 in 1D, 4/5 in 2D and 6/7 in 3D
        or more, the best values for the Laplacian.
    cycle : {'V', 'W'}
        A V-cycle visits each coarser grid once, a W-cycle twice.
    coarsest : int
        Grids with at most this many points are solved directly.
    rows : array of int or None
        The rows of the boundary conditions, with the flat indices of their
        grid points. If None, no rows are eliminated, and the rows whose
        diagonal entry differs by more than a factor of ten from the median
        are scaled.
    approximation : sparse matrix or None
        A matrix of the same problem that multigrid can smooth, typically
        with operators of accuracy order 2, for a matrix `A` of a higher
        order. The grids and cycles are built from it, with the same `rows`;
        :meth:`solve` then uses GMRES on `A`.

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import BoundaryConditions, Laplacian, PDE
    >>> x = np.linspace(0, 1, 129)
    >>> X, Y = np.meshgrid(x, x, indexing="ij")
    >>> bc = BoundaryConditions(X.shape)
    >>> bc[0, :], bc[-1, :], bc[:, 0], bc[:, -1] = 0, 0, 0, 0
    >>> pde = PDE(Laplacian(h=[x[1] - x[0]] * 2), np.ones_like(X), bc)
    >>> u = pde.solve(solver="multigrid", rtol=1e-10)
    """

    def __init__(
        self,
        A: Any,
        shape: tuple[int, ...],
        smoother: str = "jacobi",
        presmooth: int = 2,
        postsmooth: int = 2,
        omega: float | None = None,
        cycle: str = "V",
        coarsest: int = 100,
        rows: ArrayLike | None = None,
        approximation: Any = None,
    ) -> None:
        shape = tuple(int(n) for n in shape)
        A = sparse.csr_matrix(A)
        size = int(np.prod(shape))
        if A.shape != (size, size):
            raise ValueError(
                "The matrix has shape %r, but a grid of shape %r needs one of "
                "shape %r." % (A.shape, shape, (size, size))
            )
        # the matrix of the system to solve, if the cycles are built from
        # another one
        self._matrix = None
        if approximation is not None:
            self._matrix = A
            A = sparse.csr_matrix(approximation)
            if A.shape != (size, size):
                raise ValueError(
                    "The approximation has shape %r, but it must have the "
                    "shape of the matrix, %r." % (A.shape, (size, size))
                )
        if smoother not in ("jacobi", "gauss-seidel"):
            raise ValueError(
                "Unknown smoother %r; use 'jacobi' or 'gauss-seidel'." % (smoother,)
            )
        if cycle not in ("V", "W"):
            raise ValueError("Unknown cycle %r; use 'V' or 'W'." % (cycle,))
        if presmooth < 0 or postsmooth < 0 or presmooth + postsmooth == 0:
            raise ValueError("Multigrid needs at least one smoothing sweep.")
        if omega is None:
            omega = {1: 2 / 3, 2: 4 / 5}.get(len(shape), 6 / 7)
        self.shape = shape
        self.smoother = smoother
        self.presmooth = presmooth
        self.postsmooth = postsmooth
        self.cycle_type = cycle
        self.residual_norms: list[float] = []

        # Eliminate the rows of the boundary conditions, if the other points
        # form a box: the values at the boundary points follow from those at
        # the inner points, u_b = B_bb^{-1} (b_b - B_bi u_i), which leaves the
        # system S u_i = b_i - A_ib B_bb^{-1} b_b with the Schur complement
        # S = A_ii - A_ib B_bb^{-1} B_bi on the inner box.
        self._elimination = None
        self._scale = np.ones(size)
        if rows is not None and len(np.atleast_1d(rows)):
            self._elimination = _Elimination.build(A, shape, rows)
        if self._elimination is not None:
            A = self._elimination.S
            shape = self._elimination.shape
        else:
            self._scale = _row_scale(A, size, rows)
            A = sparse.csr_matrix(sparse.diags(self._scale) @ A)

        diagonal = A.diagonal()
        if np.any(diagonal == 0):
            raise ValueError(_ZERO_DIAGONAL)
        typical = np.sign(np.median(diagonal.real))
        opposite = np.nonzero(np.sign(diagonal.real) == -typical)[0]
        if len(opposite):
            first = opposite[0]
            if self._elimination is not None:
                first = self._elimination.inner[first]
            point = tuple(int(i) for i in np.unravel_index(first, self.shape))
            raise _UnsmoothableRows(
                "The row of the grid point %r (and %d more) has a diagonal "
                "entry of the opposite sign of the others, as the one-sided "
                "stencils of accuracy orders above 2 next to a boundary have. "
                "Jacobi and Gauss-Seidel do not smooth such rows, so multigrid "
                "does not converge. Pass the matrix of the problem with "
                "operators of accuracy order 2 as `approximation`, use "
                "boundary='centered' in the operators, or another solver."
                % (point, len(opposite) - 1)
            )
        self.levels = [_Level(A, shape, omega)]
        growth = self.levels[0].jacobi_growth()
        if growth > _GROWTH:
            raise ValueError(
                "Weighted Jacobi amplifies the error on this grid, by a factor "
                "of about %.3g per sweep, so multigrid cannot be used. This "
                "happens for convection that the grid does not resolve (mesh "
                "Peclet numbers |c| h / D above 2) or a weight `omega` that "
                "is too large." % growth
            )
        while int(np.prod(self.levels[-1].shape)) > coarsest and any(
            n > 3 for n in self.levels[-1].shape
        ):
            level = self.levels[-1]
            coarse_shape, factors = [], []
            for n in level.shape:
                if n > 3:
                    indices = _coarse_indices(n)
                    factors.append(_interpolation_1d(n, indices))
                    coarse_shape.append(len(indices))
                else:
                    factors.append(sparse.identity(n, format="csr"))
                    coarse_shape.append(n)
            P = _kron_all(factors)
            level.P = P
            level.R = sparse.csr_matrix(P.T)
            coarse = _Level(
                sparse.csr_matrix(level.R @ level.A @ P), tuple(coarse_shape), omega
            )
            if coarse.jacobi_growth() > _GROWTH:
                # The smoother would amplify the error on the coarser grid,
                # as for convection on grids too coarse to resolve it, so
                # this grid is the coarsest one.
                level.P = level.R = None
                break
            self.levels.append(coarse)
        try:
            self._coarse_lu = splu(sparse.csc_matrix(self.levels[-1].A))
        except RuntimeError:
            raise ValueError(
                "The matrix on the coarsest grid is singular. Multigrid needs "
                "a problem with a unique solution."
            ) from None

    @property
    def grids(self) -> list[tuple[int, ...]]:
        """The shapes of the grids, from the finest to the coarsest."""
        return [level.shape for level in self.levels]

    def _smooth(self, level, x, b, sweeps, backward):
        if self.smoother == "jacobi":
            return level.jacobi(x, b, sweeps)
        return level.gauss_seidel(x, b, sweeps, backward)

    def _coarse_solve(self, b):
        if np.iscomplexobj(b) and self._coarse_lu.L.dtype.kind != "c":
            return self._coarse_lu.solve(b.real.copy()) + 1j * self._coarse_lu.solve(
                b.imag.copy()
            )
        return self._coarse_lu.solve(b)

    def _cycle(self, k, x, b):
        level = self.levels[k]
        if k == len(self.levels) - 1:
            return self._coarse_solve(b)
        x = self._smooth(level, x, b, self.presmooth, backward=False)
        residual = level.R @ (b - level.A @ x)
        correction = np.zeros_like(residual)
        for _ in range(1 if self.cycle_type == "V" or k == len(self.levels) - 2 else 2):
            correction = self._cycle(k + 1, correction, residual)
        x = x + level.P @ correction
        return self._smooth(level, x, b, self.postsmooth, backward=True)

    def _system(self, b, x):
        """The right hand side and start of the system on the finest grid
        for those of the full one (flat)."""
        dtype = np.result_type(b.dtype, float if x is None else x.dtype, float)
        b = b.astype(dtype)
        if self._elimination is not None:
            rhs = self._elimination.reduce(b)
            start = None if x is None else x[self._elimination.inner]
        else:
            rhs = self._scale * b
            start = x
        start = np.zeros_like(rhs) if start is None else start.astype(rhs.dtype)
        return b, rhs, start

    def _full(self, x, b):
        if self._elimination is not None:
            return self._elimination.expand(x, b)
        return x

    def cycle(self, b: ArrayLike, x: ArrayLike | None = None) -> np.ndarray:
        """One multigrid cycle for :math:`A x = b`, starting from `x`
        (zero by default); flat arrays."""
        b = np.asarray(b).reshape(-1)
        x = None if x is None else np.asarray(x).reshape(-1)
        b, rhs, start = self._system(b, x)
        return self._full(self._cycle(0, start, rhs), b)

    def solve(
        self,
        b: ArrayLike,
        x0: ArrayLike | None = None,
        rtol: float = 1e-8,
        maxiter: int | None = None,
    ) -> np.ndarray:
        """Solves :math:`A x = b` with multigrid cycles until the norm of
        the residual has fallen below `rtol` times that of `b` (of the
        system on the finest grid). `b` and `x0` are
        flat or have the shape of the grid; the result has the shape of
        `b`. The norms of the residuals are kept in
        ``residual_norms``.

        With an `approximation`, it solves :math:`A x = b` with GMRES,
        preconditioned by one cycle, until the norm of the residual of the
        full system has fallen below `rtol` times that of `b`;
        ``residual_norms`` holds the norms before and after. `maxiter` is
        the largest number of cycles, 100 by default, or of GMRES
        iterations, 300 by default."""
        b = np.asarray(b)
        out_shape = b.shape
        x0 = None if x0 is None else np.asarray(x0).reshape(-1)
        if self._matrix is not None:
            iterations = 300 if maxiter is None else maxiter
            return self._solve_krylov(b.reshape(-1), x0, rtol, iterations).reshape(
                out_shape
            )
        if maxiter is None:
            maxiter = 100
        b, rhs, x = self._system(b.reshape(-1), x0)
        A = self.levels[0].A
        residual = np.linalg.norm(rhs - A @ x)
        self.residual_norms = [float(residual)]
        target = rtol * (np.linalg.norm(rhs) or residual)
        for _ in range(maxiter):
            if residual <= target:
                break
            x = self._cycle(0, x, rhs)
            residual = np.linalg.norm(rhs - A @ x)
            self.residual_norms.append(float(residual))
            if not np.isfinite(residual):
                break
        else:
            if residual > target:
                raise RuntimeError(
                    "Multigrid did not converge in %d cycles: the residual fell "
                    "from %.3g to %.3g. Use it as a preconditioner of 'gmres' "
                    "or 'bicgstab' instead (preconditioner='multigrid')."
                    % (maxiter, self.residual_norms[0], residual)
                )
        if not np.isfinite(residual):
            raise RuntimeError(
                "Multigrid diverged. Use it as a preconditioner of 'gmres' or "
                "'bicgstab' instead (preconditioner='multigrid')."
            )
        return self._full(x, b).reshape(out_shape)

    def _solve_krylov(self, b, x0, rtol, maxiter):
        """GMRES for the system of the matrix that the cycles approximate."""
        from scipy.sparse.linalg import gmres

        from findiff.pde import _translate_tolerance

        A = self._matrix
        dtype = np.result_type(A.dtype, b.dtype, float)
        b = b.astype(dtype)
        x = np.zeros_like(b) if x0 is None else x0.astype(dtype)
        residual = np.linalg.norm(b - A @ x)
        self.residual_norms = [float(residual)]
        target = rtol * (np.linalg.norm(b) or residual)
        count = [0]

        def callback(_):
            count[0] += 1

        if residual > target and maxiter > 0:
            # one call, so that GMRES adapts the tolerance of its restarts
            # to the true residual
            restart = min(_RESTART, maxiter)
            options = _translate_tolerance(
                gmres,
                {
                    "rtol": 0.0,
                    "atol": target,
                    "restart": restart,
                    "maxiter": -(-maxiter // restart),
                    "M": self.aslinearoperator(),
                    "x0": x,
                    "callback": callback,
                    "callback_type": "pr_norm",
                },
            )
            x, _ = gmres(A, b, **options)
            residual = np.linalg.norm(b - A @ x)
            self.residual_norms.append(float(residual))
        if not residual <= target:
            raise RuntimeError(
                "GMRES preconditioned by multigrid did not converge in %d "
                "iterations: the residual fell from %.3g to %.3g. The one-sided "
                "stencils of accuracy orders 6 and above next to a boundary "
                "make the system too different from that of order 2; use "
                "boundary='centered' in the operators, or the direct solver."
                % (count[0], self.residual_norms[0], residual)
            )
        return x

    def aslinearoperator(self) -> LinearOperator:
        """One cycle as a preconditioner :math:`M \\approx A^{-1}`, for the
        argument ``M`` of the Krylov solvers of SciPy."""
        size = int(np.prod(self.shape))
        dtype = np.result_type(self.levels[0].A.dtype, float)

        def apply(v):
            return self.cycle(v)

        return LinearOperator((size, size), matvec=apply, dtype=dtype)

    def __repr__(self) -> str:
        return "Multigrid(%d grids from %r to %r, %s, %s-cycle%s)" % (
            len(self.levels),
            self.levels[0].shape,
            self.levels[-1].shape,
            self.smoother,
            self.cycle_type,
            "" if self._matrix is None else ", GMRES",
        )


def _build(A, shape, rows, options, approximation):
    """Multigrid for the matrix A; with the matrix `approximation(A)` if A
    has rows that cannot be smoothed and `approximation` is given."""
    try:
        return Multigrid(A, shape, rows=rows, **options)
    except _UnsmoothableRows:
        low = None if approximation is None else approximation(A)
        if low is None:
            raise
        return Multigrid(A, shape, rows=rows, approximation=low, **options)


def _multigrid_solver(shape, rows, options, approximation=None):
    """A function (A, b) -> x that solves with multigrid cycles, for the
    implicit time steps and the Newton steps. A matrix that is used again
    keeps its grids. `approximation(A)` gives a matrix of order 2 for a
    matrix A of a higher order, or None."""
    options = dict(options)
    options.pop("x0", None)
    if "tol" in options:
        if "rtol" in options:
            raise ValueError("Pass only one of `rtol` and `tol`.")
        options["rtol"] = options.pop("tol")
    rtol = options.pop("rtol", 1e-8)
    maxiter = options.pop("maxiter", None)
    cache = {}

    def solve(A, b):
        if cache.get("A") is not A:
            cache["A"] = A
            cache["multigrid"] = _build(A, shape, rows, options, approximation)
        return cache["multigrid"].solve(b, rtol=rtol, maxiter=maxiter)

    return solve
