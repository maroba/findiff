===============
xarray and dask
===============

*findiff* operators also accept ``xarray.DataArray`` objects and dask
arrays. With a DataArray, a derivative can refer to a dimension by its
name and takes its grid from the coordinate. With dask, the derivative is
computed chunk by chunk, lazily, and is the same as for the whole array.
Neither package is a dependency of *findiff*; install them with

.. code-block:: text

    pip install findiff[xarray,dask]

.. versionadded:: 0.17.0


Dimensions by Name
------------------

``Diff("x")`` differentiates along the dimension ``"x"`` of a DataArray.
The grid comes from the coordinate of that dimension: its spacing if the
coordinate is uniform, else the coordinates themselves. The result is a
DataArray with the same dimensions and coordinates:

.. code:: python

    import numpy as np
    import xarray as xr
    from findiff import Diff

    x = np.linspace(0, 1, 101)
    t = np.linspace(0, 0.2, 41)
    X, T = np.meshgrid(x, t, indexing="ij")
    u = xr.DataArray(
        np.sin(np.pi * X) * np.exp(-np.pi**2 * T),
        dims=("x", "time"),
        coords={"x": x, "time": t},
    )

    du_dx = Diff("x")(u)
    du_dx.dims                          # ('x', 'time')
    float(du_dx.sel(x=0, time=0))       # 3.1426, exact: pi

Operators combine as usual. Here the residual of the heat equation
:math:`u_t = u_{xx}`, which ``u`` solves:

.. code:: python

    heat = Diff("x", acc=4) ** 2 - Diff("time", acc=4)
    float(abs(heat(u)).max())           # 1.1e-05

The order of the dimensions in the DataArray does not matter, since the
operator finds them by name. All options of :class:`~findiff.Diff` work
with names: ``acc``, ``periodic`` and ``period``, ``boundary``,
``upwind``, ``optimized``, and ``location="cells"`` (the coordinate then
holds the cell centers). A grid given with the name,
``Diff("x", 0.01)``, is used instead of the coordinate; a dimension
without a coordinate needs one. Derivatives on staggered grids (``to``)
change the shape and are not available with names.

With ``period``, a uniform coordinate that fills the period, such as a
longitude from 0 to 358 in steps of 2 with ``period=360``, is the periodic
uniform grid, and the result is that of ``periodic=True``. If the step
across the end of the period differs from the others, the grid is taken as
a non-uniform one, as for any other coordinate that is not uniform.

A coefficient in a DataArray stands to the right of the operator, where it
is differentiated with the data (``Diff("x") * c`` is the derivative of
``c * u``). A DataArray to the left of an operator, ``c * Diff("x")``, is
evaluated by xarray, which does not know operators and raises a
``ValueError`` about dimensions; multiply the result instead,
``c * Diff("x")(u)``, or use the array of the coefficient,
``c.values * Diff("x")``, whose axes must be those of the data.

Operators with axis indices, such as ``Diff(0, h)``, ``SmoothDiff`` or
``Filter``, work on DataArrays too: they act on the axes of the
underlying array, and the result is again a DataArray.


Arrays in Chunks
----------------

A dask array, or a DataArray backed by one, is differentiated chunk by
chunk. Each chunk is extended by the few points its stencils reach into
its neighbors, differentiated, and trimmed again (dask's
``map_overlap``), so the result is the same as for the whole array, also
at the borders between chunks; one-sided stencils are used only at the
real boundaries. Nothing is computed until you ask for it:

.. code:: python

    chunked = u.chunk({"x": 25})
    lazy = (Diff("x", acc=4) ** 2)(chunked)    # a dask array, not computed
    result = lazy.compute()
    float(abs(result - (Diff("x", acc=4) ** 2)(u)).max())    # 0.0

Plain dask arrays work the same way, with axis indices:

.. code:: python

    import dask.array as da

    f = da.from_array(np.sin(np.pi * X), chunks=(20, 41))
    d2_dx2 = Diff(0, x[1] - x[0]) ** 2
    d2_dx2(f).compute()                 # the same as d2_dx2(np.sin(np.pi * X))

Chunks smaller than the stencils need are merged with their neighbors.
Operators that couple all points of an axis cannot be split into chunks:
compact schemes, filters, :class:`~findiff.SmoothDiff` and operators on
staggered grids raise ``NotImplementedError`` with a dask array, as do
array coefficients, which would have to be split as well; multiply by them
after differentiating. :doc:`../theory/operators` explains why the result
is exact, and the gallery example :doc:`../gallery/ocean_fronts` computes
the gradient of a temperature field on the sphere from 16 chunks.
