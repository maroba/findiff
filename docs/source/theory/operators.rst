===============================
Operators in Several Dimensions
===============================

A *findiff* operator is built from first derivatives along single axes with
``+``, ``*`` and ``**``. This page explains what these combinations mean for
the stencils and for the matrices of the operators.

.. code:: python

    import numpy as np
    from scipy import sparse
    from findiff import Diff, Laplacian


Partial Derivatives
-------------------

A partial derivative along one axis of a multi-dimensional array is a
one-dimensional derivative applied to every line of the array along that
axis. Its stencil extends only along the axis, and the weights are the same
as in one dimension. *findiff* applies it without building a matrix: the
result is a weighted sum of shifted views of the array, one per point of the
stencil, so the cost is proportional to the number of grid points times the
size of the stencil.


Higher and Mixed Derivatives
----------------------------

A power of a derivative along one axis, ``Diff(0, h) ** 2``, is a derivative
of higher order with its own stencil from :doc:`finite-differences`, not the
first derivative applied twice. The difference matters: applying the
three-point first derivative twice gives the stencil
:math:`(f_{k-2} - 2 f_k + f_{k+2}) / (4h^2)`, which is twice as wide and four
times less accurate than the three-point second derivative:

.. code:: python

    x = np.linspace(0, 1, 101)
    h = x[1] - x[0]
    f = np.sin(3 * x)
    d_dx = Diff(0, h)

    inner = slice(10, -10)
    np.abs(d_dx(d_dx(f)) + 9 * f)[inner].max()     # 2.7e-03
    np.abs((d_dx**2)(f) + 9 * f)[inner].max()      # 6.7e-04

The same holds for products: ``Diff(0, h) * Diff(0, h)`` is merged into the
second derivative.

Derivatives along different axes are applied one after the other. Their
product is a *tensor product* stencil: the mixed derivative
:math:`\partial^2 / \partial x \partial y` with second order uses the four
diagonal neighbors with the weights :math:`\pm 1 / (4 h_x h_y)`:

.. code:: python

    d2_dxdy = Diff(0, 0.1) * Diff(1, 0.2)
    d2_dxdy.stencil((10, 10)).data[("C", "C")]
    # {(1, 1): 12.5, (1, -1): -12.5, (-1, 1): -12.5, (-1, -1): 12.5}

The accuracy order of a product is that of its factors, because the error
terms of the factors add up.


Linear Combinations and Variable Coefficients
---------------------------------------------

A sum of operators is applied term by term, and a number or an array as a
factor multiplies pointwise. With arrays as coefficients the order of the
factors matters, as for the operators they stand for: ``x * Diff(0, h)`` is
:math:`x\, \partial_x f`, while ``Diff(0, h) * x`` differentiates the product,
:math:`\partial_x (x f) = f + x\, \partial_x f`. *findiff* applies a product
from right to left, like a composition of functions.

.. code:: python

    np.abs((x * d_dx)(f) - 3 * x * np.cos(3 * x)).max()                       # 8.9e-04
    np.abs((d_dx * x)(f) - (np.sin(3 * x) + 3 * x * np.cos(3 * x))).max()     # 7.3e-04


Matrices of Operators
---------------------

On a grid, a linear operator is a linear map of the grid values, so it is a
matrix acting on the values in a fixed order. *findiff* orders them like
NumPy's ``reshape(-1)``: the last axis runs fastest. On a grid with
:math:`N` points, the matrix has :math:`N \times N` entries, but each row has
only as many nonzero entries as the stencil has points, so it is stored as a
sparse matrix. The two-dimensional Laplacian on :math:`50 \times 50` points
has about 5 nonzero entries per row (the five-point stencil), and 9 with
``acc=4``:

.. code:: python

    matrix = Laplacian(h=[0.1, 0.1]).matrix((50, 50))
    matrix.shape                    # (2500, 2500)
    matrix.nnz / matrix.shape[0]    # 5.0

The matrix of a derivative along one axis of a multi-dimensional grid is the
*Kronecker product* of the one-dimensional matrix :math:`D` with identity
matrices for the other axes. On a two-dimensional grid,

.. math::

    D_x = D \otimes I, \qquad D_y = I \otimes D.

.. code:: python

    shape = (4, 3)
    D_x = Diff(0, 0.1).matrix(shape)
    D_1 = Diff(0, 0.1).matrix((4,))
    abs(D_x - sparse.kron(D_1, sparse.identity(3))).max()    # 0.0

Sums of operators are sums of matrices, products are matrix products, and a
coefficient array :math:`a` is the diagonal matrix with the values of
:math:`a`. The matrix of ``Diff(0, h) * x`` is therefore :math:`D\,
\mathrm{diag}(x)`. *findiff* builds the matrices exactly this way.

The matrices are the link to linear algebra: they turn differential equations
into linear systems (:doc:`boundary-value-problems`), their eigenvalues
decide about stability (:doc:`boundaries`, :doc:`time-dependent`), and their
sparsity pattern decides about the cost of solving
(:doc:`../gallery/fill_in`). :doc:`../gallery/matrices` shows the patterns
of a few operators.


Arrays in Chunks
----------------

An array that does not fit into memory, or that is processed in parallel,
is split into chunks, for example by *dask*. A derivative couples each
point only with its neighbors within the reach of the stencil, so it can be
computed chunk by chunk, if each chunk is first extended by a *halo*: the
points of the neighboring chunks that the stencils of its own points reach.
*findiff* differentiates each extended chunk as an array of its own and
cuts the halo off again. A point inside the chunk then gets exactly the
centered stencil it gets in the whole array, with the same values: the
result is the same, also at the borders between chunks. The points near
the edge of an extended chunk get one-sided stencils, but they lie in the
halo and are cut off. At the real boundary of the array, a chunk gets no
halo, and the one-sided stencils there are those of the whole array.
Along a periodic axis, the halos at the two ends wrap around.

The halo along an axis is the reach of the interior stencil: for the
derivative of order :math:`n` with accuracy order :math:`p` on
:math:`\lfloor (n+1)/2 \rfloor \cdot 2 - 1 + p` points, half of them, e.g.
1 point for the first and second derivatives of order 2, 2 for order 4. A
product of operators along the same axis applies one stencil to the result
of the other, so their reaches add; a sum needs the larger of the two. On a
non-uniform grid, each chunk gets the coordinates of its extended points,
so that its weights are those of the whole grid. Compact schemes, in
contrast, couple all points of an axis through a linear system and cannot
be computed in chunks.

This is the method of *dask*'s ``map_overlap`` (Rocklin, 2015), which
*findiff* uses: nothing is computed until the result is requested, and the
chunks can be processed in parallel. :doc:`../guides/xarray-and-dask` shows
how to use it.
