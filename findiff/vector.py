"""A module for the common differential operators of vector calculus"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .backend import get_namespace, is_array
from .compatible import FinDiff  # noqa: F401  (kept importable from here)
from .interface import Diff as _Diff
from .operators import Expression

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class VectorOperator:
    """Base class for all vector differential operators.
    Shall not be instantiated directly, but through the child classes.
    """

    def __init__(self, **kwargs: Any) -> None:
        # Keyword arguments: "h" (list with the grid spacings of a uniform
        # grid) or "coords" (list of 1D coordinate arrays of a non-uniform
        # grid), "acc" and anything Diff accepts. They are documented in the
        # child classes.

        if "acc" in kwargs:
            self.acc = kwargs.pop("acc")
        else:
            self.acc = 2

        # "spac" is necessary for backward compatibility 0.5.2 => 0.6
        given = [kw for kw in ("spac", "h", "coords") if kwargs.get(kw) is not None]
        if len(given) != 1:
            raise ValueError(
                "Specify exactly one of 'h' (grid spacings of a uniform grid) and "
                "'coords' (coordinates of a non-uniform grid)."
            )
        grid = kwargs.pop(given[0])
        for kw in ("spac", "h", "coords"):
            kwargs.pop(kw, None)
        if not hasattr(grid, "__len__"):
            raise ValueError(
                "'%s' must be a list with one entry for each axis, got %r."
                % (given[0], grid)
            )

        if given[0] == "coords":
            self.ndims = self.__get_dimension(grid)
        else:
            self.h = grid
            self.ndims = len(grid)
        self.components = [_Diff(k, grid[k], **kwargs) for k in range(self.ndims)]

    def __get_dimension(self, coords):
        return len(coords)

    def __repr__(self):
        return "%s(%s)" % (
            type(self).__name__,
            ", ".join(str(component) for component in self.components),
        )


class Gradient(VectorOperator):
    r"""
    The N-dimensional gradient.

    .. math::
        \nabla = \left(\frac{\partial}{\partial x_0}, \frac{\partial}{\partial x_1}, ... , \frac{\partial}{\partial x_{N-1}}\right)

    :param kwargs:  exactly one of *h* and *coords* must be specified

             *h*
                     list with the grid spacings of an N-dimensional uniform grid
             *coords*
                     list of 1D arrays with the coordinate values along the N axes.
                     This is used for non-uniform grids.

             *acc*
                     accuracy order, must be positive integer, default is 2

             *further keyword arguments*
                     are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def __call__(self, f: ArrayLike) -> np.ndarray:
        """
        Applies the N-dimensional gradient to the array f.

        :param f:  ``numpy.ndarray``

                Array to apply the gradient to. It represents a scalar function,
                so it must have N axes for the N independent variables.

        :returns: ``numpy.ndarray``

                The gradient of f, which has N+1 axes, i.e. it is
                an array of N arrays of N axes each.

        """

        if not is_array(f):
            raise TypeError("Function to differentiate must be an array")

        if len(f.shape) != self.ndims:
            raise ValueError("Gradients can only be applied to scalar functions")

        xp = get_namespace(f)
        result = []
        for k in range(self.ndims):
            d_dxk = self.components[k]
            result.append(d_dxk(f, acc=self.acc))

        return xp.stack(result)


class Divergence(VectorOperator):
    r"""
    The N-dimensional divergence.

    .. math::

       {\rm \bf div} = \nabla \cdot

    :param kwargs:  exactly one of *h* and *coords* must be specified

         *h*
                 list with the grid spacings of an N-dimensional uniform grid
         *coords*
                 list of 1D arrays with the coordinate values along the N axes.
                 This is used for non-uniform grids.

         *acc*
                 accuracy order, must be positive integer, default is 2

         *further keyword arguments*
                 are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``

    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def __call__(self, f: ArrayLike) -> np.ndarray:
        r"""
        Applies the divergence to the array f.

        :param f: ``numpy.ndarray``

               a vector function of N variables, so its array has N+1 axes,
               or a tensor field :math:`T_{ij}` of shape (M, N, ...).

        :returns: ``numpy.ndarray``

               the divergence, which is a scalar function of N variables, so it's array dimension has N axes.
               For a tensor field, the vector field :math:`\sum_j \partial_j T_{ij}` of shape (M, ...),
               as for the divergence of a stress tensor.

               .. versionadded:: 0.17.0 tensor fields
        """
        f = _as_vector_field(f)

        if len(f.shape) == self.ndims + 2 and f.shape[1] == self.ndims:
            # a tensor field T[i, j]: the vector sum_j d T[i, j] / dx_j
            xp = get_namespace(f)
            return xp.stack([self(f[i]) for i in range(f.shape[0])])

        if len(f.shape) != self.ndims + 1 or f.shape[0] != self.ndims:
            raise ValueError(
                "Divergence can only be applied to vector functions of the same "
                "dimension, with shape (N, ...), or to tensor fields with shape "
                "(M, N, ...), for N axes."
            )

        xp = get_namespace(f)
        result = xp.zeros(f.shape[1:])

        for k in range(self.ndims):
            result = result + self.components[k](f[k], acc=self.acc)

        return result


class Curl(VectorOperator):
    r"""
    The curl operator.

    .. math::

        {\rm \bf rot} = \nabla \times

    In 3D, maps a vector field to a vector field.
    In 2D, maps a vector field to a scalar (the z-component of the curl).

    :param kwargs:  exactly one of *h* and *coords* must be specified

     *h*
             list with the grid spacings of a 2- or 3-dimensional uniform grid
     *coords*
             list of 1D arrays with the coordinate values along the 2 or 3 axes.
             This is used for non-uniform grids.

     *acc*
             accuracy order, must be positive integer, default is 2

     *further keyword arguments*
             are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``


    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        if self.ndims not in (2, 3):
            raise ValueError(
                f"Curl operation is only defined in 2 or 3 dimensions. {self.ndims} were given."
            )

    def __call__(self, f: ArrayLike) -> np.ndarray:
        """
        Applies the curl to the array f.

        :param f: ``numpy.ndarray``

               In 3D: a vector function with 3 components, so f has shape (3, ...) with 3 spatial axes.
               In 2D: a vector function with 2 components, so f has shape (2, ...) with 2 spatial axes.

        :returns: ``numpy.ndarray``

               In 3D: the curl vector, shape (3, ...) with 3 spatial axes.
               In 2D: the scalar curl (z-component), shape (...) with 2 spatial axes.

        """

        f = _as_vector_field(f)

        if self.ndims == 2:
            return self._curl_2d(f)
        else:
            return self._curl_3d(f)

    def _curl_2d(self, f):
        """Compute the 2D scalar curl: dF_y/dx - dF_x/dy."""

        if len(f.shape) != 3 or f.shape[0] != 2:
            raise ValueError(
                "In 2D, curl expects a vector function with shape (2, nx, ny)"
            )

        return self.components[0](f[1], acc=self.acc) - self.components[1](
            f[0], acc=self.acc
        )

    def _curl_3d(self, f):
        """Compute the 3D vector curl."""

        if len(f.shape) != 4 or f.shape[0] != 3:
            raise ValueError(
                "In 3D, curl expects a vector function with shape (3, nx, ny, nz)"
            )

        xp = get_namespace(f)
        comp0 = self.components[1](f[2], acc=self.acc) - self.components[2](
            f[1], acc=self.acc
        )
        comp1 = self.components[2](f[0], acc=self.acc) - self.components[0](
            f[2], acc=self.acc
        )
        comp2 = self.components[0](f[1], acc=self.acc) - self.components[1](
            f[0], acc=self.acc
        )

        return xp.stack([comp0, comp1, comp2])


class Laplacian(Expression):
    r"""
    The N-dimensional Laplace operator.

    .. math::

       {\rm \bf \nabla^2} = \sum_{k=0}^{N-1} \frac{\partial^2}{\partial x_k^2}

    :param h: list of grid spacings for a uniform grid
    :param coords: list of 1D coordinate arrays for a non-uniform grid
    :param acc: accuracy order, must be positive integer, default is 2
    :param kwargs: further keyword arguments, e.g. ``periodic=True``, are
        passed on to :class:`~findiff.Diff` for each axis

    Exactly one of *h* and *coords* must be specified, with one entry for
    each axis of the arrays the Laplacian is applied to: ``Laplacian(h=[dx,
    dy])`` for arrays with two axes. A single number, ``Laplacian(h=dx)``,
    stands for one axis. Applying the Laplacian to an array with another
    number of axes raises a ``ValueError``.

    The Laplacian is an operator expression like :class:`~findiff.Diff`: it
    can be combined with other operators and numbers, has a matrix
    representation and can be used as the left hand side of a
    :class:`~findiff.PDE`.
    """

    def __init__(
        self,
        h: ArrayLike | None = None,
        acc: int = 2,
        coords: Sequence[ArrayLike] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if h is not None and coords is not None:
            raise ValueError("Specify either 'h' or 'coords', not both.")

        if coords is not None:
            grids = list(coords)
        else:
            if h is None:
                h = [1.0]
            grids = list(wrap_in_ndarray(h))

        self._parts = [_Diff(k, grid, **kwargs) ** 2 for k, grid in enumerate(grids)]
        self.children = list(self._parts)
        self.set_accuracy(acc)

    def __str__(self):
        return " + ".join(str(part) for part in self._parts)

    def __call__(self, f: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        """
        Applies the Laplacian to the array f.

        :param f: ``numpy.ndarray``

               a scalar function of N variables, so its array has N axes.

        :returns: ``numpy.ndarray``

               the Laplacian of f, which is a scalar function of N variables, so it's array dimension has N axes

        """
        _check_num_axes("Laplacian", len(self._parts), _num_axes(f))
        xp = get_namespace(f)
        laplace_f = xp.zeros_like(f)

        for part in self._parts:
            laplace_f = laplace_f + part(f, *args, **kwargs)

        return laplace_f

    def matrix(self, shape):
        """Returns the matrix representation of the Laplacian for a grid shape."""
        _check_num_axes("Laplacian", len(self._parts), _num_axes_of_shape(shape))
        result = self._parts[0].matrix(shape)
        for part in self._parts[1:]:
            result = result + part.matrix(shape)
        return result


class Hessian(VectorOperator):
    r"""
    The Hessian matrix of second derivatives,
    :math:`H_{ij} = \partial^2 f / \partial x_i \partial x_j`.

    The diagonal uses the second derivative of accuracy order *acc*, the
    other entries the product of two first derivatives. The result is
    symmetric.

    .. versionadded:: 0.17.0

    :param kwargs:  exactly one of *h* and *coords* must be specified

             *h*
                     list with the grid spacings of an N-dimensional uniform grid
             *coords*
                     list of 1D arrays with the coordinate values along the N axes.
                     This is used for non-uniform grids.

             *acc*
                     accuracy order, must be positive integer, default is 2

             *further keyword arguments*
                     are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Hessian
    >>> x = y = np.linspace(0, 1, 11)
    >>> X, Y = np.meshgrid(x, y, indexing="ij")
    >>> H = Hessian(h=[0.1, 0.1])(X**2 * Y)
    >>> H.shape
    (2, 2, 11, 11)
    >>> bool(np.allclose(H[0, 1], 2 * X))
    True
    """

    def __call__(self, f: ArrayLike) -> np.ndarray:
        """
        Applies the Hessian to the array f.

        :param f:  ``numpy.ndarray``

                A scalar function with N axes.

        :returns: ``numpy.ndarray``

                The Hessian of f, with shape (N, N, ...).
        """
        if not is_array(f):
            raise TypeError("Function to differentiate must be an array")
        if len(f.shape) != self.ndims:
            raise ValueError("The Hessian can only be applied to scalar functions")

        xp = get_namespace(f)
        first = [d(f, acc=self.acc) for d in self.components]
        rows: list[list[Any]] = [[None] * self.ndims for _ in range(self.ndims)]
        for i, d_i in enumerate(self.components):
            rows[i][i] = (d_i**2)(f, acc=self.acc)
            for j in range(i + 1, self.ndims):
                rows[i][j] = rows[j][i] = self.components[j](first[i], acc=self.acc)
        return xp.stack([xp.stack(row) for row in rows])


class Jacobian(VectorOperator):
    r"""
    The Jacobian matrix of a vector field,
    :math:`J_{ij} = \partial v_i / \partial x_j`.

    The field may have any number M of components; the result has the
    shape (M, N, ...) for N axes. The gradient of a vector field is its
    Jacobian.

    .. versionadded:: 0.17.0

    :param kwargs:  exactly one of *h* and *coords* must be specified

             *h*
                     list with the grid spacings of an N-dimensional uniform grid
             *coords*
                     list of 1D arrays with the coordinate values along the N axes.
                     This is used for non-uniform grids.

             *acc*
                     accuracy order, must be positive integer, default is 2

             *further keyword arguments*
                     are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Jacobian
    >>> x = y = np.linspace(0, 1, 11)
    >>> X, Y = np.meshgrid(x, y, indexing="ij")
    >>> J = Jacobian(h=[0.1, 0.1])([X * Y, X + Y, X**2])
    >>> J.shape
    (3, 2, 11, 11)
    >>> bool(np.allclose(J[0, 1], X))
    True
    """

    def __call__(self, f: ArrayLike | Sequence[ArrayLike]) -> np.ndarray:
        """
        Applies the Jacobian to the vector field f.

        :param f:  ``numpy.ndarray`` or list of arrays

                A vector field with M components, each with N axes.

        :returns: ``numpy.ndarray``

                The Jacobian, with shape (M, N, ...).
        """
        f = _as_vector_field(f)
        if len(f.shape) != self.ndims + 1:
            raise ValueError(
                "The Jacobian can only be applied to vector fields with shape "
                "(M, ...) and %d spatial axes." % self.ndims
            )
        xp = get_namespace(f)
        return xp.stack(
            [
                xp.stack([d(component, acc=self.acc) for d in self.components])
                for component in f
            ]
        )


class VectorLaplacian(VectorOperator):
    r"""
    The Laplacian of a vector field in Cartesian coordinates,
    :math:`(\nabla^2 \mathbf{v})_i = \nabla^2 v_i`, which equals
    :math:`\nabla (\nabla \cdot \mathbf{v}) - \nabla \times \nabla \times
    \mathbf{v}`.

    .. versionadded:: 0.17.0

    :param kwargs:  exactly one of *h* and *coords* must be specified

             *h*
                     list with the grid spacings of an N-dimensional uniform grid
             *coords*
                     list of 1D arrays with the coordinate values along the N axes.
                     This is used for non-uniform grids.

             *acc*
                     accuracy order, must be positive integer, default is 2

             *further keyword arguments*
                     are passed on to :class:`~findiff.Diff` for each axis, e.g. ``periodic=True``
    """

    def __call__(self, f: ArrayLike | Sequence[ArrayLike]) -> np.ndarray:
        """
        Applies the vector Laplacian to the vector field f.

        :param f:  ``numpy.ndarray`` or list of arrays

                A vector field with M components, each with N axes.

        :returns: ``numpy.ndarray``

                The Laplacian of each component, with the shape of f.
        """
        f = _as_vector_field(f)
        if len(f.shape) != self.ndims + 1:
            raise ValueError(
                "The vector Laplacian can only be applied to vector fields with "
                "shape (M, ...) and %d spatial axes." % self.ndims
            )
        xp = get_namespace(f)
        laplace = self._laplacian()
        return xp.stack([laplace(component, acc=self.acc) for component in f])

    def _laplacian(self):
        result = self.components[0] ** 2
        for d in self.components[1:]:
            result = result + d**2
        return result

    def matrix(self, shape: Any, components: int | None = None) -> Any:
        """The matrix for a vector field on a grid of the given shape: a block
        diagonal matrix with one Laplacian per component, acting on the
        flattened field of shape ``(components, *shape)``. The number of
        components is N by default."""
        from scipy import sparse

        laplace = self._laplacian()
        laplace.set_accuracy(self.acc)
        block = laplace.matrix(shape)
        count = self.ndims if components is None else int(components)
        return sparse.block_diag([block] * count, format="csr")


class _Sum(Expression):
    """An operator defined as an expression of derivatives."""

    def __init__(self, expression: Expression, acc: int, ndim: int) -> None:
        super().__init__()
        self._expression = expression
        self._ndim = ndim
        self.children = [expression]
        self.set_accuracy(acc)

    def __call__(self, f: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_num_axes(type(self).__name__, self._ndim, _num_axes(f))
        return self._expression(f, *args, **kwargs)

    def matrix(self, shape: Any) -> Any:
        _check_num_axes(type(self).__name__, self._ndim, _num_axes_of_shape(shape))
        return self._expression.matrix(shape)


def _grids(h, coords):
    if h is not None and coords is not None:
        raise ValueError("Specify either 'h' or 'coords', not both.")
    if coords is not None:
        return list(coords)
    if h is None:
        raise ValueError(
            "Specify one of 'h' (grid spacings of a uniform grid) and 'coords' "
            "(coordinates of a non-uniform grid)."
        )
    return list(wrap_in_ndarray(h))


class DirectionalDerivative(_Sum):
    r"""
    The derivative along a direction,
    :math:`\mathbf{n} \cdot \nabla = \sum_k n_k\, \partial_k`.

    The direction is a constant vector or a field, with one component per
    axis (a number or an array of the grid shape). It is normalized to unit
    length, unless ``normalize=False``.

    Like :class:`~findiff.Laplacian`, it is an operator expression: it has a
    matrix, combines with other operators and can be used in a
    :class:`~findiff.PDE`.

    .. versionadded:: 0.17.0

    :param direction: the direction, one component per axis
    :param h: list of grid spacings for a uniform grid
    :param coords: list of 1D coordinate arrays for a non-uniform grid
    :param acc: accuracy order, must be positive integer, default is 2
    :param normalize: whether to scale the direction to unit length,
        default True
    :param kwargs: further keyword arguments, e.g. ``periodic=True``, are
        passed on to :class:`~findiff.Diff` for each axis

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import DirectionalDerivative
    >>> x = y = np.linspace(0, 1, 11)
    >>> X, Y = np.meshgrid(x, y, indexing="ij")
    >>> d = DirectionalDerivative([1, 1], h=[0.1, 0.1])
    >>> bool(np.allclose(d(X + 2 * Y), 3 / np.sqrt(2)))
    True
    """

    def __init__(
        self,
        direction: Sequence[float | ArrayLike],
        h: ArrayLike | None = None,
        coords: Sequence[ArrayLike] | None = None,
        acc: int = 2,
        normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        from .operators import FieldOperator

        grids = _grids(h, coords)
        if isinstance(direction, np.ndarray) and direction.ndim == 1:
            direction = list(direction)
        if not isinstance(direction, (list, tuple)) or len(direction) != len(grids):
            raise ValueError(
                "The direction must have one component per axis (%d)." % len(grids)
            )
        components = [np.asarray(c, dtype=float) for c in direction]
        if normalize:
            length = np.sqrt(sum(c**2 for c in components))
            if np.any(length == 0):
                raise ValueError("The direction must not be zero.")
            components = [c / length for c in components]
        self.direction = components
        expression: Expression | None = None
        for k, (grid, c) in enumerate(zip(grids, components)):
            term = FieldOperator(c.item() if c.ndim == 0 else c) * _Diff(
                k, grid, **kwargs
            )
            expression = term if expression is None else expression + term
        assert expression is not None
        super().__init__(expression, acc, len(grids))

    def __str__(self):
        return "DirectionalDerivative(%s)" % self._expression


class Biharmonic(_Sum):
    r"""
    The biharmonic operator
    :math:`\nabla^4 = \nabla^2 \nabla^2 = \sum_k \partial_k^4 + 2 \sum_{i<j}
    \partial_i^2 \partial_j^2`.

    The fourth derivatives along the axes use stencils of their own, which
    are more compact than the Laplacian applied twice. Like
    :class:`~findiff.Laplacian`, it is an operator expression with a matrix,
    which can be used in a :class:`~findiff.PDE`; the plate equation
    :math:`\nabla^4 w = q / D` needs two boundary conditions on each side,
    see the guide.

    .. versionadded:: 0.17.0

    :param h: list of grid spacings for a uniform grid
    :param coords: list of 1D coordinate arrays for a non-uniform grid
    :param acc: accuracy order, must be positive integer, default is 2
    :param kwargs: further keyword arguments, e.g. ``periodic=True``, are
        passed on to :class:`~findiff.Diff` for each axis

    Examples
    --------
    >>> import numpy as np
    >>> from findiff import Biharmonic
    >>> x = y = np.linspace(0, 1, 11)
    >>> X, Y = np.meshgrid(x, y, indexing="ij")
    >>> bool(np.allclose(Biharmonic(h=[0.1, 0.1])(X**2 * Y**2), 8))
    True
    """

    def __init__(
        self,
        h: ArrayLike | None = None,
        coords: Sequence[ArrayLike] | None = None,
        acc: int = 2,
        **kwargs: Any,
    ) -> None:
        grids = _grids(h, coords)
        diffs = [_Diff(k, grid, **kwargs) for k, grid in enumerate(grids)]
        expression: Expression = diffs[0] ** 4
        for d in diffs[1:]:
            expression = expression + d**4
        for i in range(len(diffs)):
            for j in range(i + 1, len(diffs)):
                expression = expression + 2 * (diffs[i] ** 2 * diffs[j] ** 2)
        super().__init__(expression, acc, len(grids))

    def __str__(self):
        return "Biharmonic(%s)" % self._expression


def _num_axes(f):
    """The number of axes of an array or a nested sequence."""
    ndim = getattr(f, "ndim", None)
    return np.ndim(f) if ndim is None else ndim


def _num_axes_of_shape(shape):
    """The number of axes of a grid shape; a number stands for a 1D grid."""
    return len(shape) if hasattr(shape, "__len__") else 1


def _check_num_axes(name, expected, got):
    """An operator that sums over the axes of its grid would silently leave
    out the other axes of an array with more axes."""
    if got != expected:
        raise ValueError(
            "The %s was created for %d ax%s (`h` or `coords` has one entry for "
            "each axis; a single number stands for one axis), but it is applied "
            "to a grid with %d ax%s. Create it with one spacing or one "
            "coordinate array per axis, e.g. h=[dx, dy]."
            % (
                name,
                expected,
                "is" if expected == 1 else "es",
                got,
                "is" if got == 1 else "es",
            )
        )


def _as_vector_field(f):
    """Returns a vector field given as array or as list of arrays as one array."""
    if isinstance(f, (list, tuple)):
        if len(f) == 0 or not all(is_array(component) for component in f):
            raise TypeError(
                "Function to differentiate must be an array or list of arrays"
            )
        return get_namespace(*f).stack(list(f))
    if not is_array(f):
        raise TypeError("Function to differentiate must be an array or list of arrays")
    return f


def wrap_in_ndarray(value):
    """Wraps the argument in a numpy.ndarray.

    If value is a scalar, it is converted in a list first.
    If value is array-like, the shape is conserved.

    """

    if hasattr(value, "__len__"):
        return np.array(value)
    else:
        return np.array([value])
