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
        """
        Applies the divergence to the array f.

        :param f: ``numpy.ndarray``

               a vector function of N variables, so its array has N+1 axes.

        :returns: ``numpy.ndarray``

               the divergence, which is a scalar function of N variables, so it's array dimension has N axes

        """
        f = _as_vector_field(f)

        if len(f.shape) != self.ndims + 1 or f.shape[0] != self.ndims:
            raise ValueError(
                "Divergence can only be applied to vector functions of the same dimension"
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

    Exactly one of *h* and *coords* must be specified.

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
        xp = get_namespace(f)
        laplace_f = xp.zeros_like(f)

        for part in self._parts:
            laplace_f = laplace_f + part(f, *args, **kwargs)

        return laplace_f

    def matrix(self, shape):
        """Returns the matrix representation of the Laplacian for a grid shape."""
        result = self._parts[0].matrix(shape)
        for part in self._parts[1:]:
            result = result + part.matrix(shape)
        return result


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
