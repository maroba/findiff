import numpy as np
import pytest

from findiff import Diff, Filter, SmoothDiff

# --- without xarray: names need a DataArray ----------------------------------


def test_named_diff_needs_a_data_array():
    d = Diff("x")
    assert str(d) == "d/dx" and str(d**2) == "d2/dx2"
    with pytest.raises(TypeError, match="DataArray"):
        d(np.ones(10))
    with pytest.raises(TypeError, match="DataArray"):
        d.matrix(10)
    with pytest.raises(ValueError, match="empty"):
        Diff("")
    with pytest.raises(NotImplementedError, match="staggered"):
        Diff("x", 0.1, to="midpoints")
    with pytest.raises(ValueError, match="Spacing"):
        Diff("x", -1.0)


def test_numpy_input_is_unchanged():
    x = np.linspace(0, 1, 21)
    d = Diff(0, x[1] - x[0])
    np.testing.assert_allclose(d(x**2), 2 * x, atol=1e-12)
    assert type(d(x**2)) is np.ndarray


# --- xarray -------------------------------------------------------------------


def grid_2d():
    x = np.linspace(0, 1, 41)
    y = np.linspace(0, 2, 33) ** 1.5  # non-uniform
    X, Y = np.meshgrid(x, y, indexing="ij")
    return x, y, np.sin(3 * X) * np.cos(Y)


def test_data_array_by_dimension_names():
    xr = pytest.importorskip("xarray")
    x, y, f = grid_2d()
    data = xr.DataArray(
        f, dims=("x", "y"), coords={"x": x, "y": y}, name="f", attrs={"units": "m"}
    )
    dx = x[1] - x[0]

    result = Diff("x")(data)
    assert isinstance(result, xr.DataArray)
    assert result.dims == ("x", "y")
    np.testing.assert_array_equal(result.coords["y"], y)
    np.testing.assert_array_equal(result.values, Diff(0, dx)(f))

    # the non-uniform coordinate gives a non-uniform grid
    np.testing.assert_array_equal(
        (Diff("y", acc=4) ** 2)(data).values, (Diff(1, y, acc=4) ** 2)(f)
    )
    # expressions, also with the axes in another order
    L = Diff("x") ** 2 + 3 * Diff("x") * Diff("y", acc=4) - 2
    expected = (Diff(0, dx) ** 2 + 3 * Diff(0, dx) * Diff(1, y, acc=4) - 2)(f)
    np.testing.assert_array_equal(L(data).values, expected)
    np.testing.assert_array_equal(L(data.transpose("y", "x")).values, expected.T)
    # an accuracy order for this call only
    np.testing.assert_array_equal(Diff("x")(data, acc=6).values, Diff(0, dx, acc=6)(f))


def test_data_array_with_grid_options():
    xr = pytest.importorskip("xarray")
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    data = xr.DataArray(np.sin(x), dims="x", coords={"x": x})
    periodic = Diff("x", periodic=True, acc=4)
    np.testing.assert_allclose(periodic(data).values, np.cos(x), atol=1e-4)
    # an explicit grid wins over the coordinate
    np.testing.assert_array_equal(Diff("x", 0.5)(data).values, Diff(0, 0.5)(np.sin(x)))
    # without a coordinate, the grid is needed
    plain = xr.DataArray(np.sin(x), dims="x")
    with pytest.raises(ValueError, match="no coordinate"):
        Diff("x")(plain)
    np.testing.assert_array_equal(
        Diff("x", x[1] - x[0])(plain).values, Diff(0, x[1] - x[0])(np.sin(x))
    )
    # integer coordinates are fine, dates are not
    ints = xr.DataArray(np.arange(10.0) ** 2, dims="i", coords={"i": np.arange(10)})
    np.testing.assert_allclose(Diff("i")(ints).values, 2 * np.arange(10.0))
    dates = xr.DataArray(
        np.ones(5),
        dims="t",
        coords={"t": np.arange(5).astype("datetime64[D]")},
    )
    with pytest.raises(TypeError, match="not numeric"):
        Diff("t")(dates)
    # a decreasing coordinate
    down = xr.DataArray(x[::-1] ** 2, dims="x", coords={"x": x[::-1]})
    np.testing.assert_allclose(Diff("x")(down).values, 2 * x[::-1], atol=1e-10)


def test_data_array_cells_and_other_operators():
    xr = pytest.importorskip("xarray")
    centers = (np.arange(20) + 0.5) / 20
    data = xr.DataArray(centers**2, dims="x", coords={"x": centers})
    np.testing.assert_allclose(
        Diff("x", location="cells")(data).values, 2 * centers, atol=1e-10
    )
    np.testing.assert_allclose(
        Diff("x", 1 / 20, location="cells")(data).values, 2 * centers, atol=1e-10
    )
    # operators with axis indices work on the values
    smooth = SmoothDiff(0, 1 / 20, window=7, degree=3)(data)
    assert isinstance(smooth, xr.DataArray)
    np.testing.assert_allclose(smooth.values, 2 * centers, atol=1e-10)
    x = np.linspace(0, 1, 30)
    two_d = xr.DataArray(np.outer(x, x), dims=("a", "b"), coords={"a": x, "b": x})
    filtered = Filter(1, periodic=False)(two_d)
    assert filtered.dims == ("a", "b")


def test_data_array_errors():
    xr = pytest.importorskip("xarray")
    data = xr.DataArray(np.ones(10), dims="x", coords={"x": np.arange(10.0)})
    with pytest.raises(ValueError, match="no dimension 'y'"):
        Diff("y")(data)
    with pytest.raises(TypeError, match="Dataset"):
        Diff("x")(xr.Dataset({"f": data}))
    with pytest.raises(TypeError, match="DataArray"):
        Diff("x")(data.variable)


# --- dask ---------------------------------------------------------------------


@pytest.mark.parametrize("chunks", [(5, 5), (3, 7), (41, 33), (20, 4), (13, 33)])
def test_dask_equals_numpy_also_at_chunk_borders(chunks):
    da = pytest.importorskip("dask.array")
    x, y, f = grid_2d()
    dx = x[1] - x[0]
    L = Diff(0, dx) ** 2 + 3 * Diff(0, dx) * Diff(1, y, acc=4) + 2 * Diff(1, y)
    result = L(da.from_array(f, chunks=chunks))
    assert type(result).__module__.startswith("dask.")
    np.testing.assert_array_equal(result.compute(), L(f))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"acc": 6},
        {"upwind": 1.0, "acc": 3},
        {"upwind": -1.0, "acc": 2},
        {"optimized": 7, "acc": 4},
        {"boundary": "centered", "acc": 6},
        {"location": "cells"},
    ],
)
def test_dask_with_stencil_options(kwargs):
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 60)
    f = np.sin(5 * x)
    d = Diff(0, x[1] - x[0], **kwargs)
    np.testing.assert_array_equal(d(da.from_array(f, chunks=11)).compute(), d(f))
    np.testing.assert_array_equal(
        (d**2)(da.from_array(f, chunks=11)).compute(), (d**2)(f)
    )


def test_dask_periodic_and_negative_axes():
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    f = np.sin(x)
    d = Diff(0, x[1] - x[0], periodic=True, acc=4)
    for chunks in (16, 64, 10):
        np.testing.assert_array_equal(
            d(da.from_array(f, chunks=chunks)).compute(), d(f)
        )
    rng = np.random.RandomState(0)
    xs = np.sort(rng.uniform(0, 2 * np.pi, 64))
    d = Diff(-1, xs, period=2 * np.pi, acc=4)
    np.testing.assert_allclose(
        d(da.from_array(np.sin(xs), chunks=16)).compute(), d(np.sin(xs)), atol=1e-12
    )
    # the wrapped coordinates differ from the periodic ones by rounding
    np.testing.assert_allclose(
        d(da.from_array(np.outer([1.0, 2.0], np.sin(xs)), chunks=(1, 20))).compute(),
        d(np.outer([1.0, 2.0], np.sin(xs))),
        atol=1e-12,
    )


def test_dask_merges_small_chunks_lazily():
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 101)
    f = da.from_array(x**3, chunks=20)  # the last chunk has a single point
    d = Diff(0, x[1] - x[0], acc=4) ** 2
    result = d(f)
    assert min(result.chunks[0]) > 1
    np.testing.assert_array_equal(result.compute(), d(x**3))


def test_dask_computes_nothing_before_compute():
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    x, y, f = grid_2d()

    def forbidden(*args, **kwargs):
        raise AssertionError("computed before .compute()")

    with dask.config.set(scheduler=forbidden):
        lazy = da.from_array(f, chunks=(10, 10))
        result = (Diff(0, x[1] - x[0]) * Diff(1, y))(lazy)
        data = xr.DataArray(lazy, dims=("x", "y"), coords={"x": x, "y": y})
        labeled = (Diff("x") ** 2)(data)
        assert type(labeled.data).__module__.startswith("dask.")
    np.testing.assert_array_equal(
        result.compute(), (Diff(0, x[1] - x[0]) * Diff(1, y))(f)
    )
    np.testing.assert_array_equal(
        labeled.compute().values, (Diff(0, x[1] - x[0]) ** 2)(f)
    )


def test_dask_float32_and_complex():
    da = pytest.importorskip("dask.array")
    x = np.linspace(0, 1, 30)
    d = Diff(0, x[1] - x[0])
    result = d(da.from_array((1 + 2j) * x**2, chunks=7))
    assert result.dtype.kind == "c"
    np.testing.assert_allclose(result.compute(), (1 + 2j) * d(x**2))


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda h: Diff(0, h, compact=3), "Compact"),
        (lambda h: Diff(0, h, to="midpoints"), "staggered"),
        (lambda h: Diff(0, h, upwind=np.ones(30)), "array of velocities"),
        (lambda h: np.ones(30) * Diff(0, h), "array coefficients"),
        (lambda h: Filter(0), "Filter"),
    ],
)
def test_dask_rejects_operators_that_are_not_local(make, match):
    da = pytest.importorskip("dask.array")
    with pytest.raises(NotImplementedError, match=match):
        make(0.1)(da.ones(30, chunks=10))


def test_dask_errors():
    da = pytest.importorskip("dask.array")
    f = da.ones((10, 10), chunks=5)
    with pytest.raises(TypeError, match="DataArray"):
        Diff("x")(f)
    with pytest.raises(TypeError, match="No grid"):
        Diff(0)(f)
    with pytest.raises(ValueError, match="axis 2"):
        Diff(2, 0.1)(f)
    with pytest.raises(TypeError, match="acc"):
        Diff(0, 0.1)(f, foo=1)


@pytest.mark.parametrize(
    "dtype, origin",
    [(np.int64, 1_700_000_000_000_000_000), (np.uint64, 2**64 - 100)],
)
@pytest.mark.parametrize(
    "offsets", [[0, 10, 20, 30, 40, 50, 60], [0, 10, 21, 30, 45, 51, 60]]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_data_array_large_integer_coordinates(dtype, origin, offsets, reverse):
    xr = pytest.importorskip("xarray")
    if reverse:
        offsets = offsets[::-1]
    coords = np.array([origin + offset for offset in offsets], dtype=dtype)
    x = np.asarray(offsets, dtype=float)
    data = xr.DataArray(x**2, dims="time", coords={"time": coords})
    result = Diff("time")(data)
    np.testing.assert_allclose(result.values, 2 * x, atol=1e-10)
    np.testing.assert_array_equal(result.coords["time"], coords)


def test_dask_data_array_large_integer_coordinates():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    x = np.arange(40) * 10
    coords = np.int64(1_700_000_000_000_000_000) + x
    data = xr.DataArray(x.astype(float) ** 2, dims="time", coords={"time": coords})
    result = Diff("time")(data.chunk({"time": 8}))
    assert type(result.data).__module__.startswith("dask.")
    np.testing.assert_allclose(result.compute().values, 2 * x, atol=1e-10)
    np.testing.assert_array_equal(result.coords["time"], coords)
