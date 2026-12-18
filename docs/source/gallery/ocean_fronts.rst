===================
Fronts in the Ocean
===================

.. image:: ../images/gallery/ocean_fronts.png
    :width: 720
    :align: center
    :alt: A synthetic sea surface temperature with a meandering front and eddies, and the magnitude of its gradient computed from 16 dask chunks

Oceanographers find fronts, where warm and cold water meet, as maxima of
the gradient of the sea surface temperature. Such data usually come as an
``xarray.DataArray`` with dimensions like ``"lat"`` and ``"lon"`` and the
coordinates in degrees. ``Diff("lat")`` and ``Diff("lon")`` find their
axes by these names and their grids in the coordinates, and return
DataArrays with the same dimensions.

On the sphere, a degree of latitude is :math:`R \pi / 180 \approx 111`
km long, a degree of longitude only :math:`\cos(\text{lat})` times that.
The gradient is therefore

.. math::

    \nabla T = \Big( \frac{1}{R \cos\varphi} \frac{\partial T}{\partial \lambda},\
    \frac{1}{R} \frac{\partial T}{\partial \varphi} \Big),

and xarray takes care of multiplying the derivative along ``"lon"`` with
the factor that depends on ``"lat"``. The temperature here is synthetic: a
warm south, a meandering front around 40°N and three eddies. The gradient
reaches 4.5 K per 100 km in the front.

Real data sets are often too large for the memory and come as dask arrays
in chunks. The same function, applied to the temperature split into
:math:`4 \times 4` chunks, builds a lazy computation that runs only when
``.compute()`` is called. Each chunk is extended by the two points that the
stencils of order 4 reach into its neighbors, so the result is the same as
for the whole array, to the last digit: the borders of the chunks (dashed)
leave no trace.

.. literalinclude:: ocean_fronts.py
    :language: python
    :end-before: def plot(

The complete program, including the plot, is
:download:`ocean_fronts.py <ocean_fronts.py>`; it needs xarray and dask.
:doc:`../guides/xarray-and-dask` explains the use of both, and
:doc:`../theory/operators` why the chunks leave no trace.
