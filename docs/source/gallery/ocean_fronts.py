"""Fronts in the sea surface temperature, with xarray and dask.

The temperature of the sea surface is given as an xarray DataArray on a
grid of latitudes and longitudes. Diff("lat") and Diff("lon") find their
axes by the names of the dimensions and the grid in the coordinates. The
gradient on the sphere needs the metric factors: one degree of latitude is
R * pi / 180 long, one degree of longitude R * cos(lat) * pi / 180. Its
magnitude shows the fronts. The same computation on a dask array, split
into chunks, gives the same result at every point, also at the borders of
the chunks, and runs only when it is computed.
"""

import numpy as np
import xarray as xr

from findiff import Diff

RADIUS = 6371.0  # km


def temperature(lat, lon):
    """A synthetic sea surface temperature in degrees Celsius: a warm south,
    a meandering front and a few eddies."""
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    front = 40 + 3 * np.sin(np.radians(LON) * 7) + 1.5 * np.sin(np.radians(LON) * 17)
    T = 26 - 0.3 * (LAT - 20) - 4 * np.tanh((LAT - front) / 1.2)
    eddies = [(36, -45, 2.5, 2.0), (45, -30, -2.0, 1.6), (33, -20, 1.5, 1.8)]
    for lat0, lon0, amplitude, width in eddies:
        T += amplitude * np.exp(-((LAT - lat0) ** 2 + (LON - lon0) ** 2) / width**2)
    return xr.DataArray(
        T,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="temperature",
        attrs={"units": "degC"},
    )


def gradient_magnitude(T):
    """The magnitude of the gradient in K per 100 km, on the sphere."""
    per_degree = RADIUS * np.pi / 180 / 100  # 100 km per degree of latitude
    north = Diff("lat", acc=4)(T) / per_degree
    east = Diff("lon", acc=4)(T) / (per_degree * np.cos(np.radians(T.lat)))
    return np.sqrt(north**2 + east**2)


def compute(n_lat=160, n_lon=240, chunks=(40, 60)):
    lat = np.linspace(20, 60, n_lat)
    lon = np.linspace(-60, 0, n_lon)
    T = temperature(lat, lon)
    gradient = gradient_magnitude(T)

    # the same with dask, in chunks: nothing is computed yet
    lazy = gradient_magnitude(T.chunk({"lat": chunks[0], "lon": chunks[1]}))
    chunked = lazy.compute()
    difference = float(np.max(np.abs(chunked - gradient)))
    return T, gradient, lazy.chunks, difference


def plot(result, path):
    import matplotlib.pyplot as plt

    T, gradient, chunks, difference = result
    lon, lat = T.lon.values, T.lat.values

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=110)
    image = left.pcolormesh(lon, lat, T.values, cmap="RdYlBu_r", shading="auto")
    left.contour(
        lon, lat, T.values, levels=np.arange(12, 30, 2), colors="k", linewidths=0.4
    )
    fig.colorbar(image, ax=left, label="temperature (°C)", shrink=0.9)
    left.set_title("sea surface temperature", fontsize=10.5, color="#191919")

    image = right.pcolormesh(lon, lat, gradient.values, cmap="magma", shading="auto")
    fig.colorbar(image, ax=right, label="|∇T| (K per 100 km)", shrink=0.9)
    # the borders of the dask chunks
    for border in np.cumsum(chunks[0])[:-1]:
        right.axhline(
            lat[border] - (lat[1] - lat[0]) / 2, color="white", ls="--", lw=0.8
        )
    for border in np.cumsum(chunks[1])[:-1]:
        right.axvline(
            lon[border] - (lon[1] - lon[0]) / 2, color="white", ls="--", lw=0.8
        )
    right.set_title(
        "its gradient, from %d dask chunks (dashed)"
        % (len(chunks[0]) * len(chunks[1])),
        fontsize=10.5,
        color="#191919",
    )
    right.text(
        0.03,
        0.04,
        "largest difference to NumPy: %g" % difference,
        transform=right.transAxes,
        color="white",
        fontsize=9,
    )
    for ax in (left, right):
        ax.set_xlabel("longitude (°)", color="#666666")
        ax.set_ylabel("latitude (°)", color="#666666")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.set_aspect(1 / np.cos(np.radians(40)))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(compute(), "ocean_fronts.png")
