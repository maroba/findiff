"""Runs the code examples of the documentation.

The examples of a page are executed in order and share their variables. A
page of the guides explains things with snippets that are not complete
programs, so three kinds of blocks are skipped: blocks that are no Python
code (printed results), blocks that use names the page never defines, and
blocks that need an optional package which is not installed. Everything
else must run. The programs of the gallery are tested below.
"""

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "source"

# snippets with placeholders instead of code
PLACEHOLDERS = ("LinearOperator(...)",)

# pages whose blocks are complete programs, relative to the root
SELF_CONTAINED = ("docs/source/index.rst", "docs/source/getting-started/index.rst")

OPTIONAL_PACKAGES = ("jax", "cupy", "xarray", "dask")


def _pages():
    pages = sorted(DOCS.glob("**/*.rst")) if DOCS.is_dir() else []
    readme = ROOT / "README.md"
    if readme.is_file():
        pages.append(readme)
    return [page for page in pages if _code_blocks(page)]


def _code_blocks(page):
    text = page.read_text(encoding="utf-8")
    if page.suffix == ".md":
        return re.findall(r"```python\n(.*?)```", text, flags=re.S)

    blocks = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if not re.match(
            r"\s*\.\. (code|code-block|ipython)::\s*(python|ipython3)?\s*$", lines[i]
        ):
            i += 1
            continue
        i += 1
        indent = None
        block = []
        while i < len(lines):
            line = lines[i]
            if line.strip() == "":
                block.append("")
                i += 1
                continue
            line_indent = len(line) - len(line.lstrip())
            if indent is None:
                if line.lstrip().startswith(":"):  # directive option
                    i += 1
                    continue
                indent = line_indent
            if line_indent < indent:
                break
            block.append(line[indent:])
            i += 1
        blocks.append("\n".join(block))
    return blocks


def _as_script(block):
    if ">>>" in block:  # interpreter session: keep the input only
        lines = [
            line[4:] for line in block.split("\n") if line.startswith((">>> ", "... "))
        ]
        return "\n".join(lines)
    return block


def _missing_optional_package(error):
    return (
        isinstance(error, ImportError)
        and getattr(error, "name", None) in OPTIONAL_PACKAGES
    )


def _name(page):
    return page.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("page", _pages(), ids=_name)
def test_code_examples_run(page, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)  # examples may write files
    self_contained = _name(page) in SELF_CONTAINED
    namespace = {}
    executed = 0
    missing_package = None
    try:
        for number, block in enumerate(_code_blocks(page)):
            if any(placeholder in block for placeholder in PLACEHOLDERS):
                continue
            where = f"{_name(page)}, code block {number}"
            try:
                code = compile(_as_script(block), where, "exec")
            except SyntaxError:
                assert not self_contained, f"{where} is not valid Python"
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exec(code, namespace)
            except NameError as error:
                assert not self_contained, f"{where}: {error}"
                continue
            except Exception as error:
                if _missing_optional_package(error):
                    missing_package = error.name
                    continue
                raise AssertionError(
                    f"{where} fails with {type(error).__name__}: {error}\n\n{block}"
                ) from error
            executed += 1
    finally:
        plt.close("all")

    if executed == 0 and missing_package:
        pytest.skip(f"The examples of {_name(page)} need {missing_package}")
    assert executed > 0, f"No code block of {_name(page)} could be executed"


def test_documentation_is_found():
    if not DOCS.is_dir():
        pytest.skip("The documentation sources are not available")
    names = {_name(page) for page in _pages()}
    assert set(SELF_CONTAINED) <= names
    guides = {"coefficients-and-stencils", "grids", "solving-pdes", "symbolic-schemes"}
    assert {f"docs/source/guides/{guide}.rst" for guide in guides} <= names


GALLERY = DOCS / "gallery"

# examples with a figure: compute() and plot(result, path)
FIGURES = [
    "step_size",
    "ball_modes",
    "absorbing_layers",
    "adi",
    "advection_diffusion",
    "advection_schemes",
    "allen_cahn",
    "boundary_layer",
    "boundary_stability",
    "bratu",
    "burgers",
    "capacitor",
    "coefficients",
    "convergence",
    "critical_points",
    "curvature",
    "cylinder_flow",
    "difference_calculus",
    "double_well",
    "drum",
    "edges",
    "embedded_boundary",
    "error_along_grid",
    "error_estimate",
    "field_lines",
    "fill_in",
    "filtering",
    "finite_volume",
    "fisher_kpp",
    "flux_limiters",
    "fractional",
    "ground_temperature",
    "heat_equation",
    "heat_plate",
    "helmholtz",
    "hydrogen",
    "kepler",
    "laplace_poisson",
    "layered_wall",
    "matrices",
    "mehrstellen",
    "modified_wavenumber",
    "multigrid",
    "matrix_free",
    "noisy_data",
    "oscillator",
    "periodic_peak",
    "polar",
    "ocean_fronts",
    "projection",
    "sbp_advection",
    "short_waves",
    "stability_regions",
    "staggered_compact",
    "stencils",
    "stiff_integrators",
    "stokes",
    "strain",
    "timoshenko_beam",
    "vortices",
]
# examples with an animation: simulate() and animate(*result, path)
ANIMATIONS = [
    "dispersion",
    "double_slit",
    "gray_scott",
    "plucked_string",
    "tunneling",
    "yee_cavity",
]


# examples that need optional packages
REQUIRES = {"ocean_fronts": ("xarray", "dask")}


def _gallery_example(name):
    import importlib.util

    for package in REQUIRES.get(name, ()):
        pytest.importorskip(package)

    spec = importlib.util.spec_from_file_location(name, GALLERY / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gallery_is_complete():
    scripts = {path.stem for path in GALLERY.glob("*.py")} - {"make_images"}
    assert scripts == set(FIGURES + ANIMATIONS)

    overview = (DOCS / "gallery.rst").read_text(encoding="utf-8")
    images = DOCS / "images" / "gallery"
    for name in FIGURES + ANIMATIONS:
        suffix = ".gif" if name in ANIMATIONS else ".png"
        assert (GALLERY / (name + ".rst")).is_file(), name
        assert f"gallery/{name}\n" in overview, name
        assert (images / (name + suffix)).is_file(), name
        assert (images / (name + "_preview.png")).is_file(), name


def test_gallery_convergence():
    import numpy as np

    example = _gallery_example("convergence")
    spacings, errors = example.compute(sizes=(33, 65, 129))

    def orders(derivative, method):
        e = errors[derivative][method]
        return np.log2(e[:-1] / e[1:])

    for derivative in (1, 2):
        for acc in example.ORDERS:
            # halving the grid spacing divides the error by about 2 ** acc
            observed = orders(derivative, f"findiff, acc={acc}")
            assert np.all(observed > acc - 1), (derivative, acc)
            assert np.all(observed < acc + 2), (derivative, acc)

    # numpy.gradient: the same as acc=2 for the first derivative ...
    np.testing.assert_allclose(
        errors[1]["numpy.gradient, edge_order=2"], errors[1]["findiff, acc=2"]
    )
    # ... first order at the boundary with its default ...
    assert np.all(np.abs(orders(1, "numpy.gradient") - 1) < 0.15)
    # ... and one order less when it is applied twice
    assert np.all(np.abs(orders(2, "numpy.gradient, edge_order=2") - 1) < 0.05)
    assert np.all(np.abs(orders(2, "numpy.gradient")) < 0.3)


def test_gallery_error_estimate():

    x, estimated, true_error = _gallery_example("error_estimate").compute()

    relevant = true_error > 1e-9  # above the rounding errors
    ratio = estimated[relevant] / true_error[relevant]
    assert relevant.sum() > 100
    assert 0.5 < ratio.min() and ratio.max() < 1.5


def test_gallery_boundary_layer():
    import numpy as np

    example = _gallery_example("boundary_layer")
    result = example.compute()

    error = {
        name: np.abs(derivative - example.slope(x)).max()
        for name, (x, derivative) in result.items()
    }
    assert len(result["uniform"][0]) == len(result["clustered"][0])
    assert error["uniform"] > 20
    assert error["clustered"] < 0.01


def test_gallery_short_waves():
    import numpy as np

    points, errors = _gallery_example("short_waves").compute()

    explicit2, explicit6, compact6, spectral = errors.values()
    assert np.all(explicit6 < explicit2)
    assert np.all(compact6 < explicit6)
    # the spectral-like scheme wins for short waves
    short = points < 6
    assert np.all(spectral[short] < compact6[short])
    assert spectral.max() < 1e-3


def test_gallery_kepler():
    import numpy as np

    position, acceleration = _gallery_example("kepler").compute()

    distance = np.hypot(*position)
    # inverse square law with GM = 1 ...
    np.testing.assert_allclose(np.hypot(*acceleration) * distance**2, 1, atol=1e-6)
    # ... and the acceleration points to the sun
    np.testing.assert_allclose(acceleration, -position / distance**3, atol=1e-6, rtol=0)


def test_gallery_critical_points():
    example = _gallery_example("critical_points")
    x, y, f, points = example.compute(n=121)

    kinds = sorted(kind for _, _, kind in points)
    assert kinds == ["hollow"] * 3 + ["pass"] * 3 + ["summit"] * 3
    heights = [example.landscape(px, py) for px, py, _ in points]
    assert max(heights) == pytest.approx(8.1062, abs=1e-3)
    assert min(heights) == pytest.approx(-6.5511, abs=1e-3)


def test_gallery_curvature():
    import numpy as np

    example = _gallery_example("curvature")

    def cap(x, y):  # a part of a sphere with radius 2
        return np.sqrt(4 - x**2 - y**2)

    X, Y, f, gaussian, mean = example.compute(cap, extent=2.0, n=81)
    np.testing.assert_allclose(gaussian, 1 / 4, atol=2e-5)
    np.testing.assert_allclose(mean, -1 / 2, atol=2e-5)

    X, Y, f, gaussian, mean = example.compute(n=61)
    # a saddle at the origin, a hill at (pi / 2, pi / 2)
    assert gaussian[30, 30] == pytest.approx(-1, abs=1e-3)
    assert gaussian[45, 45] == pytest.approx(1, abs=1e-3)


def test_gallery_edges():
    import numpy as np

    example = _gallery_example("edges")
    image, steepness, laplacian = example.compute()

    n = image.shape[0]
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    on_rim_of_disk = np.abs(np.hypot(X + 0.45, Y - 0.4) - 0.3) < 0.01
    in_background = (np.abs(X + 0.85) < 0.05) & (np.abs(Y + 0.85) < 0.05)
    assert steepness[on_rim_of_disk].min() > 10 * steepness[in_background].max()
    # the background gets brighter at a constant rate
    assert np.abs(laplacian[in_background]).max() < 1e-12


def test_gallery_field_lines():
    import numpy as np

    example = _gallery_example("field_lines")
    x, y, phi, field = example.compute()

    X, Y = np.meshgrid(x, y, indexing="ij")
    step = 1e-6
    exact = -np.array(
        [
            example.potential(X + step, Y) - example.potential(X - step, Y),
            example.potential(X, Y + step) - example.potential(X, Y - step),
        ]
    ) / (2 * step)
    assert field.shape == (2, len(x), len(y))
    np.testing.assert_allclose(field, exact, atol=0.05)
    assert np.abs(exact).max() > 20


def test_gallery_vortices():
    import numpy as np

    example = _gallery_example("vortices")
    x, y, flow, vorticity, divergence = example.compute()

    X, Y = np.meshgrid(x, y, indexing="ij")
    np.testing.assert_allclose(vorticity, example.exact_vorticity(X, Y), atol=2e-4)
    np.testing.assert_allclose(divergence, 0, atol=5e-5)
    assert np.abs(vorticity).max() > 5


def test_gallery_polar():
    import numpy as np

    example = _gallery_example("polar")
    r, phi, f, laplace_f = example.compute()

    np.testing.assert_allclose(laplace_f, -(example.WAVENUMBER**2) * f, atol=1e-3)
    assert np.abs(laplace_f).max() > 40
    assert np.abs(example.mode(1.0, phi)).max() < 1e-12  # it vanishes on the rim


def test_gallery_stencils():
    example = _gallery_example("stencils")

    for acc in (2, 4):
        stencils = example.compute(acc)
        assert set(stencils) == {"interior", "edge", "corner"}
        for name, stencil in stencils.items():
            # the Laplacian of a constant is zero, of x**2 + y**2 it is four
            assert sum(stencil.values()) == pytest.approx(0, abs=1e-12), name
            laplacian = sum(c * (i**2 + j**2) for (i, j), c in stencil.items())
            assert laplacian == pytest.approx(4), name
            if name != "interior":
                assert min(i for i, _ in stencil) == 0, name
    assert example.compute()["interior"] == {
        (0, 0): -4,
        (1, 0): 1,
        (-1, 0): 1,
        (0, 1): 1,
        (0, -1): 1,
    }


def test_gallery_matrices():
    import numpy as np

    matrices = _gallery_example("matrices").compute()

    assert len(matrices) == 6
    for name, matrix in matrices.items():
        assert matrix.shape[0] == matrix.shape[1], name
        # every row is a stencil of a second derivative: its entries add up to zero
        np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-12, err_msg=name)
        if "periodic" in name:
            np.testing.assert_allclose(matrix, matrix.T, err_msg=name)


def test_gallery_drum():
    import numpy as np
    from scipy.special import jn_zeros

    x, y, frequencies, modes = _gallery_example("drum").compute(n=61, modes=6)

    # the frequencies of a round drum are zeros of Bessel functions
    exact = np.array(
        [jn_zeros(0, 1)[0]]
        + [jn_zeros(1, 1)[0]] * 2
        + [jn_zeros(2, 1)[0]] * 2
        + [jn_zeros(0, 2)[1]]
    )
    np.testing.assert_allclose(frequencies, exact, rtol=2e-3)
    np.testing.assert_allclose(
        frequencies / frequencies[0], exact / exact[0], rtol=1e-3
    )

    X, Y = np.meshgrid(x, y, indexing="ij")
    assert modes.shape == (6, 61, 61)
    assert np.abs(modes[:, X**2 + Y**2 >= 1]).max() < 1e-12


def test_gallery_double_well():
    import numpy as np

    x, energies, states = _gallery_example("double_well").compute()

    dx = x[1] - x[0]
    np.testing.assert_allclose(np.sum(states**2, axis=1) * dx, 1)
    # pairs of a symmetric and an antisymmetric state ...
    for state, sign in zip(states, (1, -1, 1, -1)):
        np.testing.assert_allclose(state, sign * state[::-1], atol=1e-8)
    # ... whose energies are close together
    lower_gap, between, upper_gap = np.diff(energies)
    assert lower_gap == pytest.approx(0.0054, abs=2e-4)
    assert upper_gap == pytest.approx(0.29, abs=5e-3)
    assert between > 15 * upper_gap


def test_gallery_oscillator():
    import numpy as np

    example = _gallery_example("oscillator")
    t, solutions = example.compute()

    exact = example.exact(t)
    np.testing.assert_allclose(exact[[0, -1]], [0, 1], atol=1e-12)
    # the exact solution solves the equation
    fine = np.linspace(0, 10, 20001)
    u = example.exact(fine)
    du = np.gradient(u, fine[1] - fine[0])
    d2u = np.gradient(du, fine[1] - fine[0])
    residual = (d2u - du + 5 * u - np.cos(2 * fine))[5:-5]
    assert np.abs(residual).max() < 1e-4 * np.abs(u).max()

    assert np.abs(solutions[2] - exact).max() == pytest.approx(3.7, rel=0.05)
    assert np.abs(solutions[4] - exact).max() < 5e-3


def test_gallery_laplace_poisson():
    import numpy as np

    example = _gallery_example("laplace_poisson")
    for acc, tolerance in ((2, 2e-4), (4, 1e-7)):
        x, y, *problems = example.compute(acc=acc)
        for u, exact in problems:
            assert np.abs(u - exact).max() < tolerance


def test_gallery_heat_plate():
    import numpy as np

    def trapezoid(values, grid):
        return np.sum((values[1:] + values[:-1]) / 2 * np.diff(grid))

    x, y, temperature, flux = _gallery_example("heat_plate").compute()

    assert temperature.min() == pytest.approx(100)
    assert temperature.max() == pytest.approx(300)
    np.testing.assert_allclose(temperature[:, 0], 300)
    # no heat flows across the insulated edges ...
    assert np.abs(flux[0][0, :]).max() < 1e-8
    assert np.abs(flux[1][1:-1, -1]).max() < 1e-8
    # ... so what enters at the bottom leaves through the right edge
    entering = trapezoid(flux[1][:, 0], x)
    leaving = trapezoid(flux[0][-1, :], y)
    assert entering > 100
    assert leaving == pytest.approx(entering, rel=0.02)


def test_gallery_advection_diffusion():
    import numpy as np

    example = _gallery_example("advection_diffusion")
    x, solutions = example.compute()

    assert len(solutions) == len(example.DIFFUSIONS)
    for diffusion, u in zip(example.DIFFUSIONS, solutions):
        exact = example.exact(x, diffusion)
        assert exact[0] == pytest.approx(1)
        assert np.abs(u - exact).max() < 5e-3
    # the larger the Peclet number, the more stays at one
    assert solutions[0][100] < solutions[1][100] < solutions[2][100]


def test_gallery_heat_equation():
    import numpy as np

    example = _gallery_example("heat_equation")
    x, times, temperatures = example.compute()

    np.testing.assert_allclose(times, [0, 0.25, 1, 4, 16])
    for time, u in zip(times, temperatures):
        np.testing.assert_allclose(u, example.exact(x, time), atol=3e-4)
    # the temperature only falls
    assert np.all(np.diff(temperatures.max(axis=1)) < 0)


def test_gallery_double_slit():
    import numpy as np

    x, y, u = _gallery_example("double_slit").simulate(frames=4)

    assert u.shape[1:] == (len(x), len(y))
    assert np.all(np.isfinite(u))
    # the two slits are mirror images of each other, and so is the wave
    np.testing.assert_allclose(u[-1], u[-1][:, ::-1], atol=1e-9)
    # the wave has passed the slits and stays of the size of its source
    assert 0.1 < np.abs(u[-1][len(x) // 2 :]).max() < 2


def test_gallery_tunneling():
    import numpy as np

    x, potential, psi = _gallery_example("tunneling").simulate(frames=4)

    dx = x[1] - x[0]
    probability = np.sum(np.abs(psi) ** 2, axis=1) * dx
    np.testing.assert_allclose(probability, 1, atol=1e-8)
    transmitted = np.sum(np.abs(psi[-1][x > 1]) ** 2) * dx
    reflected = np.sum(np.abs(psi[-1][x < -1]) ** 2) * dx
    assert 0.2 < transmitted < 0.5 < reflected
    assert transmitted + reflected == pytest.approx(1, abs=1e-3)


def test_gallery_boundary_stability():
    import numpy as np

    example = _gallery_example("boundary_stability")
    spectra, runs = example.compute()

    # centered stencils: negative real eigenvalues for every order
    for values in spectra["centered"].values():
        assert np.abs(values.imag).max() < 1e-8
        assert values.real.max() < 0
    one_sided = spectra["one-sided"]
    assert np.abs(one_sided[2].imag).max() < 1e-8
    # acc=4: complex, but decaying; acc=6 and 8: growing modes
    assert np.abs(one_sided[4].imag).max() == pytest.approx(1.46, abs=0.01)
    assert one_sided[4].real.max() < 0
    assert one_sided[6].real.max() == pytest.approx(1.92, abs=0.01)
    assert one_sided[8].real.max() == pytest.approx(4.81, abs=0.01)
    # the scaled eigenvalues hardly depend on the grid
    finer = example.spectrum(6, "one-sided", n=101)
    assert finer.real.max() == pytest.approx(1.92, abs=0.01)

    t, error = runs["one-sided"]
    assert error[-1] > 1e20
    k = np.searchsorted(t, [0.01, 0.015])
    assert error[k[1]] / error[k[0]] > 1e9
    t, error = runs["centered"]
    assert error.max() < 1e-7


def test_gallery_stability_regions():
    import numpy as np

    example = _gallery_example("stability_regions")
    diffusion, advection = example.compute()
    euler = example.STABILITY["forward Euler"]
    rk4 = example.STABILITY["RK4"]
    assert euler(-2) == -1 and rk4(-1) == pytest.approx(3 / 8)

    def stable(method, values):
        return np.abs(method(values)).max() <= 1 + 1e-12

    # diffusion: Euler is stable below h^2 / 2D, RK4 also above
    assert np.abs(diffusion[0.9].imag).max() < 1e-12
    assert stable(euler, diffusion[0.9])
    assert not stable(euler, diffusion[1.25])
    assert stable(rk4, diffusion[1.25])
    # advection: imaginary eigenvalues up to c / h
    assert np.abs(advection[1.0].real).max() < 1e-12
    assert np.abs(advection[1.0].imag).max() == pytest.approx(1)
    assert not stable(euler, advection[1.0])
    assert not stable(euler, advection[1.0] / 100)  # any step is too large
    assert stable(rk4, advection[1.0])
    assert stable(rk4, 2.82j) and not stable(rk4, 2.84j)
    assert not stable(rk4, advection[3.0])


def test_gallery_error_along_grid():
    import numpy as np

    x, errors = _gallery_example("error_along_grid").compute()

    for acc in (2, 4, 6, 8):
        one_sided = errors["one-sided"][acc]
        interior = np.median(one_sided[10:-10])
        # one-sided stencils at acc / 2 points at each end, with larger errors
        edge = one_sided[: acc // 2]
        assert edge.min() > 1.5 * interior
        assert one_sided[acc // 2] == pytest.approx(interior, rel=0.1)
        centered = errors["centered"][acc]
        assert centered[0] == pytest.approx(one_sided[0])
        if acc > 2:
            # the second point uses the stencil of second order
            assert centered[1] == pytest.approx(errors["centered"][2][1])
    ratios = [
        errors["one-sided"][acc][0] / np.median(errors["one-sided"][acc][10:-10])
        for acc in (2, 4, 6, 8)
    ]
    np.testing.assert_allclose(ratios, [2, 7, 23, 85], rtol=0.1)


def test_gallery_staggered_compact():
    import numpy as np

    example = _gallery_example("staggered_compact")
    w, modified, needed = example.compute()
    for k in modified.values():
        assert abs(k[0] - w[0]) < 1e-3 * w[0]
        assert np.all(k <= w + 1e-8)
    # Lele's scheme of sixth order at k h = pi
    expected = (2 * 63 / 62 - 2 * 17 / 186) / (1 - 18 / 62)
    assert abs(modified["compact=3, acc=6"][-1] - expected) < 1e-10
    assert abs(modified["compact=3, acc=6, on the points"][-1]) < 1e-10
    rounded = {name: round(value, 1) for name, value in needed.items()}
    assert rounded == {
        "explicit, acc=2": 12.8,
        "explicit, acc=6": 3.8,
        "compact=3, acc=4": 4.6,
        "compact=3, acc=6": 3.2,
        "compact=3, acc=6, on the points": 3.9,
    }


def test_gallery_modified_wavenumber():
    import numpy as np

    from findiff import Diff
    from findiff.analysis import modified_wavenumber

    example = _gallery_example("modified_wavenumber")
    w, modified, needed = example.compute()

    # every scheme is exact for long waves, too slow for short ones (the
    # spectral-like scheme overshoots by less than 1e-4) and zero at k h = pi
    for name, k in modified.items():
        assert abs(k[0] - w[0]) < 1e-6
        if name.startswith("optimized"):
            # the optimized stencil trades a small overshoot for resolution
            assert np.all(k <= w + 0.011)
        else:
            assert np.all(k <= w + 1e-4)
        assert abs(k[-1]) < 1e-12
    expected = {
        "explicit, acc=2": 25.5,
        "explicit, acc=4": 8.3,
        "explicit, acc=6": 5.7,
        "explicit, acc=8": 4.7,
        "explicit, acc=10": 4.2,
        "optimized=7, acc=4": 4.1,
        "compact=3, acc=6": 4.0,
        "compact=5, spectral": 2.6,
    }
    for name, points in expected.items():
        assert needed[name] == pytest.approx(points, abs=0.1), name

    # the curves agree with the periodic operators applied to a sine wave
    n = 64
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = x[1] - x[0]
    for k in (5, 20):
        for acc in example.EXPLICIT:
            derivative = Diff(0, h, periodic=True, acc=acc)(np.sin(k * x))
            np.testing.assert_allclose(
                derivative * h,
                modified_wavenumber(Diff(0, h, acc=acc), k * h) * np.cos(k * x),
                atol=1e-12,
            )
        for options in example.COMPACT.values():
            d_dx = Diff(0, h, periodic=True, **options)
            np.testing.assert_allclose(
                d_dx(np.sin(k * x)) * h,
                d_dx.scheme.modified_wavenumber(k * h) * np.cos(k * x),
                atol=1e-10,
            )


def test_gallery_coefficients():
    from math import factorial

    import numpy as np

    example = _gallery_example("coefficients")
    stencils, orders, first = example.compute()

    assert len(stencils) == 4 * 5
    for (deriv, _acc), (offsets, values) in stencils.items():
        # symmetric for even, antisymmetric for odd derivatives
        np.testing.assert_allclose(values, (-1) ** deriv * values[::-1], atol=1e-12)
        # the stencil differentiates x**deriv exactly
        assert np.dot(values, offsets.astype(float) ** deriv) == pytest.approx(
            factorial(deriv)
        )
    # the closed formula of the first derivative
    for acc in range(2, 41, 2):
        m = acc // 2
        offsets, values = example.centered(1, acc)
        for k in range(1, m + 1):
            formula = (-1) ** (k + 1) / k * factorial(m) ** 2
            formula /= factorial(m - k) * factorial(m + k)
            assert values[offsets == k][0] == pytest.approx(formula, abs=1e-12)
    # ... approaches (-1)**(k+1) / k
    assert orders[-1] == 64
    np.testing.assert_allclose(first[-1], [32 / 33, -0.442, 0.2526], atol=1e-3)
    assert np.all(np.diff(first[:, 0]) > 0)


def test_gallery_fill_in():
    import numpy as np

    examples, growth = _gallery_example("fill_in").compute()

    assert set(examples) == {(15, 15), (6, 6, 6)}
    for matrix, factors in examples.values():
        assert factors.nnz > matrix.nnz
    unknowns_2d, counts_2d = growth[2]
    unknowns_3d, counts_3d = growth[3]
    assert unknowns_2d[-1] == 14400
    assert unknowns_3d[-1] == 15625
    lu_2d = counts_2d[:, 1] / counts_2d[:, 0]
    lu_3d = counts_3d[:, 1] / counts_3d[:, 0]
    ilu = np.r_[counts_2d[:, 2] / counts_2d[:, 0], counts_3d[:, 2] / counts_3d[:, 0]]
    # the fill-in of LU grows, in 3D much faster than in 2D ...
    assert np.all(np.diff(lu_2d) > 0) and np.all(np.diff(lu_3d) > 0)
    assert 13 < lu_2d[-1] < 19
    assert 70 < lu_3d[-1] < 100
    # ... while ILU stays sparse
    assert np.all(ilu < 10)


def test_gallery_dispersion():
    import numpy as np

    example = _gallery_example("dispersion")
    x, times, solutions = example.simulate(frames=4)

    assert times[-1] == pytest.approx(2 * np.pi)
    exact = example.packet(x, np.pi)
    errors = {}
    for name, u in solutions.items():
        assert u.shape == (5, len(x))
        np.testing.assert_allclose(u[0], exact)
        errors[name] = np.abs(u[-1] - exact).max()
    assert errors["acc=2"] > 0.9
    assert 0.05 < errors["acc=6"] < 0.15
    assert errors["compact=3, acc=6"] < 0.01


def test_gallery_noisy_data():
    import numpy as np

    example = _gallery_example("noisy_data")
    result = example.compute()
    spacings, errors, (x, naive), (x_mean, averaged), smoothed, (t, speeds) = result

    best = {}
    for acc, error in errors.items():
        error = np.asarray(error)
        # large on fine grids (noise) and on coarse grids (truncation) ...
        assert error[-1] > 5 and error[0] > 0.4
        best[acc] = error.min()
        # ... and smallest in between
        assert 0 < error.argmin() < len(error) - 1
    assert best[2] == pytest.approx(0.072, abs=0.01)
    assert best[4] == pytest.approx(0.073, abs=0.01)
    assert best[6] > 2 * best[2]
    # on the finest grid, higher orders add up more noise
    assert errors[2][-1] < errors[4][-1] < errors[6][-1]
    # averaging over blocks removes most of the noise
    naive_error = example.rms(naive - example.slope(x))
    averaged_error = example.rms(averaged - example.slope(x_mean))
    assert naive_error == pytest.approx(1.46, abs=0.05)
    assert averaged_error == pytest.approx(0.031, abs=0.003)
    assert len(x_mean) == 100
    # smoothing while differentiating does better, on all points
    for values in smoothed.values():
        assert values.shape == x.shape
        assert example.rms(values - example.slope(x)) < averaged_error / 2
    # the speed: total variation keeps the jumps
    errors = {
        name: example.rms(values - example.speed(t)) for name, values in speeds.items()
    }
    assert errors["total variation"] < 0.6 * min(
        error for name, error in errors.items() if name != "total variation"
    )


def test_gallery_helmholtz():
    import numpy as np

    from findiff import Curl, Divergence

    example = _gallery_example("helmholtz")
    x, y, flow, (curl_free, divergence_free), exact = example.compute()

    h = x[1] - x[0]
    np.testing.assert_allclose(curl_free + divergence_free, flow, atol=1e-12)
    assert np.abs(curl_free - exact[0]).max() < 2e-4
    assert np.abs(divergence_free - exact[1]).max() < 2e-4
    # the gradient has no curl, the rest (almost) no divergence
    assert np.abs(Curl(h=[h, h], acc=4)(curl_free)).max() < 1e-11
    divergence = Divergence(h=[h, h], acc=4)
    assert np.abs(divergence(divergence_free)).max() < 2e-3
    assert np.abs(divergence(flow)).max() > 10
    # fourth order: half the spacing, a sixteenth of the error
    coarse = example.compute(n=71)
    coarse_error = np.abs(coarse[3][0] - coarse[4][0]).max()
    assert 12 < coarse_error / np.abs(curl_free - exact[0]).max() < 20


def test_gallery_strain():
    import numpy as np

    example = _gallery_example("strain")
    r, theta, strain, largest, direction = example.compute()

    R, THETA = np.meshgrid(r, theta, indexing="ij")
    exact = example.exact_strain(R, THETA)
    for computed, expected in zip(strain, exact):
        assert np.abs(computed - expected).max() < 4e-4
    # the strain concentration at the rim, above and below the hole
    top = np.argmin(np.abs(theta - np.pi / 2))
    assert largest[0, top] == pytest.approx(3, abs=1e-4)
    assert largest.max() == pytest.approx(3, abs=1e-4)
    # there the material is stretched along the rim, perpendicular to the radius
    assert abs(np.cos(direction[0, top])) == pytest.approx(1, abs=1e-6)
    # compression along the rim at the sides
    assert strain[1][0, 0] == pytest.approx(-1, abs=1e-4)


def test_gallery_ground_temperature():
    import numpy as np

    example = _gallery_example("ground_temperature")
    z, t, u = example.compute()

    # the last day, every 15 minutes
    assert len(t) == 97
    assert t[-1] - t[0] == pytest.approx(example.DAY)
    # after ten days the ground follows the periodic solution
    for time, profile in zip(t, u):
        np.testing.assert_allclose(profile, example.exact(z, time), atol=0.01)
    # the swing falls and the peak comes later with depth
    depth = np.sqrt(2 * example.DIFFUSIVITY / example.OMEGA)
    assert depth == pytest.approx(0.117, abs=1e-3)
    k = int(np.argmin(np.abs(z - 0.2)))
    swing = (u[:, k].max() - u[:, k].min()) / 2
    assert swing == pytest.approx(1.82, abs=0.02)
    peak = (t[np.argmax(u[:, k])] - t[0]) / 3600
    assert peak == pytest.approx(20.5, abs=0.3)


def test_gallery_hydrogen():
    import numpy as np

    result = _gallery_example("hydrogen").compute()

    exact = -0.5 / np.arange(1, 5) ** 2
    r, energies, states = result["non-uniform"]
    np.testing.assert_allclose(energies, exact, rtol=5e-5)
    # the ground state is 2 r exp(-r)
    np.testing.assert_allclose(np.abs(states[0]), 2 * r * np.exp(-r), atol=1e-3)
    # the uniform grid of the same size is far less accurate
    uniform_error = np.abs(result["uniform"][1] / exact - 1)
    assert uniform_error[0] == pytest.approx(0.094, abs=0.002)
    assert np.all(uniform_error > 500 * np.abs(energies / exact - 1))


def test_gallery_capacitor():
    import numpy as np

    example = _gallery_example("capacitor")
    x, y, potential, (ex, ey), capacitance = example.compute()

    assert potential.max() == pytest.approx(0.5)
    assert potential.min() == pytest.approx(-0.5)
    # antisymmetric: the lower half is the negative mirror image of the upper
    np.testing.assert_allclose(potential, -potential[:, ::-1], atol=1e-10)
    # between the plates the field is nearly uniform: voltage / gap
    i, j = len(x) // 2, len(y) // 2
    assert ey[i, j] == pytest.approx(-1 / example.GAP, rel=0.02)
    # more than the ideal plate capacitor, and converging with the grid
    assert capacitance == pytest.approx(5.71, abs=0.01)
    assert capacitance > example.WIDTH / example.GAP
    coarse = example.compute(h=0.05)[-1]
    assert abs(coarse - capacitance) < 0.05


def test_gallery_plucked_string():
    import numpy as np

    example = _gallery_example("plucked_string")
    x, t, u = example.simulate(frames=4)

    assert u.shape == (5, len(x))
    np.testing.assert_allclose(t[[0, -1]], [0, 2])
    for time, displacement in zip(t, u):
        assert np.abs(displacement - example.exact(x, time)).max() < 0.025
    # after one period the string is back in its initial shape
    assert np.abs(u[-1] - example.initial(x)).max() < 0.025
    # with the time step equal to the grid spacing the scheme is exact
    x, t, u = example.simulate(frames=4, courant=1)
    for time, displacement in zip(t, u):
        np.testing.assert_allclose(displacement, example.exact(x, time), atol=1e-12)


def test_gallery_projection():
    import numpy as np

    example = _gallery_example("projection")
    for project, acc in (
        (example.project_staggered, 2),
        (example.project_staggered, 4),
    ):
        x, before, (u, v), divergence, (u0, v0) = project(32, acc)
        assert u.shape == v.shape == (32, 32)
        assert np.abs(divergence).max() < 1e-11
        assert max(np.abs(u - u0).max(), np.abs(v - v0).max()) < 0.01
    _, _, _, divergence, _ = example.project_collocated(32, 2)
    assert np.abs(divergence).max() > 0.1
    _, sizes, remaining = example.compute(sizes=(16, 32))
    errors = remaining["staggered, acc=4"][1]
    assert errors[0] / errors[1] > 10


def test_gallery_yee_cavity():
    import numpy as np

    example = _gallery_example("yee_cavity")
    x, t, fields, divergence = example.simulate(frames=4, n=61, duration=0.8)
    assert fields.shape == (5, 61, 61)
    np.testing.assert_allclose(t[-1], 0.8, rtol=0.05)
    assert divergence < 1e-12
    assert np.all(fields[:, 0, :] == 0)
    for n in (21, 41):
        measured = example.mode_frequency(n)
        np.testing.assert_allclose(measured, example.discrete_frequency(n), rtol=1e-5)
    error = np.pi * np.sqrt(2) - example.mode_frequency(41)
    assert 0 < error / (np.pi * np.sqrt(2)) < 2e-4


def test_gallery_advection_schemes():
    import numpy as np

    example = _gallery_example("advection_schemes")
    x, u0, results = example.compute()
    errors = {name: np.abs(u - u0).mean() for name, u in results.items()}
    assert errors["WENO5"] < errors["upwind, acc=3"] < errors["centered, acc=4"]
    assert errors["upwind, acc=1"] > 0.15
    # WENO and first order upwind do not oscillate
    for name in ("WENO5", "upwind, acc=1"):
        assert results[name].max() < 1 + 1e-3
        assert results[name].min() > -1e-3
    assert results["centered, acc=4"].min() < -0.2


def test_gallery_burgers():
    import numpy as np

    example = _gallery_example("burgers")
    x, results = example.compute(n=100, times=(0.0, 0.1, 0.3))
    times, solutions = results["WENO5"]
    np.testing.assert_allclose(times, [0, 0.1, 0.3], atol=0.01)
    for time, u in zip(times, solutions):
        far = np.abs(x - 0.5) > 0.06
        assert np.abs(u - example.exact(x, time))[far].max() < 1e-4
        assert np.abs(u).max() <= 1 + 1e-6
    times, solutions = results["centered, acc=4"]
    assert np.abs(solutions[-1]).max() > 1.2  # wiggles at the shock
    # the exact solution: odd, and with the shock at x = 1/2
    np.testing.assert_allclose(example.exact(np.array([0.25, 0.75]), 0), [1, -1])
    assert example.exact(np.array([0.499]), 0.5) > 0.6


def test_gallery_filtering():
    import numpy as np

    example = _gallery_example("filtering")
    omega, transfer, x, plain, filtered, x_ref, reference = example.compute(
        n=128, n_reference=512
    )
    for values in transfer.values():
        assert abs(values[0] - 1) < 1e-12 and abs(values[-1]) < 1e-12
    assert np.isfinite(plain[0]).all()
    assert not np.isfinite(plain[1]).all()  # without the filter, it blows up
    assert np.isfinite(filtered[1]).all()
    assert np.abs(filtered[1] - reference[1][::4]).max() < 0.05


def test_gallery_mehrstellen():
    import numpy as np

    example = _gallery_example("mehrstellen")
    sizes, errors, stencils = example.compute(sizes=(11, 21, 41))
    order = np.log2(errors["Mehrstellen"][:-1] / errors["Mehrstellen"][1:])
    np.testing.assert_allclose(order, 4, atol=0.1)
    assert errors["Mehrstellen"][-1] * 10 < errors["acc=4"][-1]
    assert errors["acc=4"][-1] * 10 < errors["5-point, acc=2"][-1]
    center = stencils["Mehrstellen"][2:5, 2:5] * 6
    np.testing.assert_allclose(center, [[1, 4, 1], [4, -20, 4], [1, 4, 1]])
    assert np.count_nonzero(stencils["acc=4"]) == 9


def test_gallery_periodic_peak():
    import numpy as np

    example = _gallery_example("periodic_peak")
    sizes, errors = example.compute(sizes=(20, 40, 80))
    for acc in (2, 4):
        clustered = np.array(errors[("clustered", acc)])
        uniform = np.array(errors[("uniform", acc)])
        assert np.all(clustered < uniform / 2)
        order = np.log2(clustered[-2] / clustered[-1])
        assert order == pytest.approx(acc, abs=0.3)
    # the grid is dense near the peak and repeats with the period
    x = example.clustered(40)
    assert np.diff(x).min() < np.diff(x).max() / 2.5
    assert x[0] + 2 * np.pi > x[-1]


def test_gallery_cylinder_flow():
    import numpy as np

    example = _gallery_example("cylinder_flow")
    sizes, errors, grid, psi, speed = example.compute(sizes=(17, 33))
    assert np.log2(errors[2][0] / errors[2][1]) == pytest.approx(2, abs=0.3)
    assert np.log2(errors[4][0] / errors[4][1]) > 3.5
    X, Y = grid.coords
    phi = np.arctan2(Y[0], X[0])
    np.testing.assert_allclose(speed[0], 2 * np.abs(np.sin(phi)), atol=1e-4)
    assert np.abs(psi[0]).max() == 0


def test_gallery_embedded_boundary():
    import numpy as np

    example = _gallery_example("embedded_boundary")
    sizes, errors, X, Y, u = example.compute(sizes=(23, 45, 89))
    steps = np.array(errors["steps"])
    embedded = np.array(errors["Shortley-Weller"])
    assert np.all(embedded < steps / 100)
    orders = np.log2(embedded[:-1] / embedded[1:])
    np.testing.assert_allclose(orders, 2, atol=0.2)
    assert np.all(np.log2(steps[:-1] / steps[1:]) < 1.3)
    # the solution is only computed inside the flower
    inside = example.flower(X, Y) < 0
    assert np.all(np.isnan(u[~inside]))
    assert not np.any(np.isnan(u[inside]))


def test_gallery_sbp_advection():
    import numpy as np

    example = _gallery_example("sbp_advection")
    x, (one_sided, penalized), runs, error = example.compute(n=81, end=1.5)
    assert one_sided.real.max() > 0.3
    assert penalized.real.max() < 0
    # the strong version explodes and is stopped, SBP-SAT runs to the end
    strong = runs["one-sided, strong"]
    assert np.abs(strong.u[-1]).max() > 1e8 and strong.t[-1] < 1.5
    assert runs["SBP-SAT"].t[-1] == pytest.approx(1.5)
    assert error < 0.02


def test_gallery_flux_limiters():
    import numpy as np

    example = _gallery_example("flux_limiters")
    x, u0, results = example.compute(n=100)
    square = x < 0.5
    error = {name: np.abs(u - u0)[square].mean() for name, u in results.items()}
    bump = {name: np.abs(u - u0)[~square].mean() for name, u in results.items()}
    assert error["superbee"] < error["MC"] < error["van Leer"] < error["minmod"]
    assert bump["WENO5"] < bump["ENO3"] < min(bump[name] for name in example.LIMITERS)
    for name in example.LIMITERS:
        assert results[name].min() >= -1e-12 and results[name].max() <= 1 + 1e-12


def test_gallery_bratu():

    example = _gallery_example("bratu")
    x, lambdas, branches, errors, history = example.compute(n=51)
    assert errors["lower"] < 2e-3 and errors["upper"] < 5e-3
    assert all(lo.max() < hi.max() for lo, hi in zip(*branches.values()))
    for norms in history.values():
        assert norms[-1] < 1e-10 * norms[0]


def test_gallery_fisher_kpp():

    example = _gallery_example("fisher_kpp")
    x, t, u, fronts = example.compute(length=60, n=301, end=20, steps=200)
    speed = (fronts[-1] - fronts[-2]) / (t[-1] - t[-2])
    assert 1.85 < speed < 2
    assert u[-1].min() > -1e-6 and u[-1].max() < 1 + 1e-6


def test_gallery_allen_cahn():
    import numpy as np

    example = _gallery_example("allen_cahn")
    result = example.compute(n=48, eps=0.05, end=4.0, dt=0.25, snapshots=(1.0, 4.0))
    energy, reference = result["energy_imex"], result["energy_rk4"]
    assert np.all(np.diff(energy) < 0)
    assert np.max(np.abs(energy - reference) / reference) < 0.02
    assert result["steps_imex"] < result["steps_rk4"]


def test_gallery_stiff_integrators():
    import numpy as np

    example = _gallery_example("stiff_integrators")
    x, t, u, evaluations = example.compute(
        n=101, end=100.0, end_explicit=20.0, outputs=20
    )
    fronts = [np.sum(np.diff(np.sign(v)) != 0) for v in u[1:]]
    assert fronts[0] == 5 and fronts[-1] == 3
    for stiff in ("BDF", "Radau", "LSODA"):
        assert evaluations[stiff].max() == pytest.approx(100.0)
        for explicit in ("RK45", "DOP853", "RK23"):
            assert len(evaluations[stiff]) < len(evaluations[explicit])


def test_gallery_adi():
    import numpy as np

    example = _gallery_example("adi")
    dt, errors, times = example.compute(
        n_error=33,
        steps=(5, 10, 20),
        sizes_2d=(17, 33),
        sizes_3d=(9, 17),
        largest_3d_crank_nicolson=9,
    )
    for error in errors.values():
        assert np.all(np.log2(error[:-1] / error[1:]) > 1.9)
    assert len(times[3, "adi"][0]) == 2 and len(times[3, "crank-nicolson"][0]) == 1


def test_gallery_absorbing_layers():
    import numpy as np

    example = _gallery_example("absorbing_layers")
    (x, inner, with_pml, without, exact), (t, energies) = example.compute(
        {"n": 121, "k": 6.0}, {"n": 121, "end": 6.0}
    )
    middle = len(x) // 2
    line = x[middle:]
    inside = (line > 0.5) & (line <= inner)
    error_pml = np.max(np.abs(with_pml[middle:, middle] - exact)[inside])
    error_without = np.max(np.abs(without[middle:, middle] - exact)[inside])
    assert error_pml < error_without / 10
    absorbed = energies["absorbing layer"]
    reflected = energies["u = 0 at the edges"]
    assert absorbed[-1] < 1e-2 * absorbed[0]
    assert reflected[-1] > 0.3 * reflected[0]


def test_gallery_multigrid():
    import numpy as np

    (x, errors), histories, times = _gallery_example("multigrid").compute(
        residuals={"sizes": (33, 65), "cycles": 8},
        timings={"sizes_direct": (9, 13), "sizes_multigrid": (9, 13, 17)},
    )
    # Jacobi removes the oscillations of the error, not the error
    roughness = {k: np.abs(np.diff(e, 2)).max() for k, e in errors.items()}
    assert roughness[10] < 0.1 * roughness[0]
    assert np.abs(errors[10]).max() > 0.2 * np.abs(errors[0]).max()
    # the same factor per cycle on every grid
    for n in (33, 65):
        assert histories[n, "jacobi"][8] < 1e-7
        assert histories[n, "gauss-seidel"][8] < 1e-10
    assert set(times) == {"direct", "GMRES with ILU", "multigrid"}
    assert list(times["multigrid"][0]) == [729, 2197, 4913]
    assert np.all(times["multigrid"][1] > 0)


def test_gallery_matrix_free():
    import numpy as np

    residuals, costs = _gallery_example("matrix_free").compute(
        histories={"sizes": (9, 17)}, costs={"sizes": (9, 13)}
    )
    # the FFT preconditioner keeps the number of iterations, without it grows
    assert len(residuals[9, True]) < 15 and len(residuals[17, True]) < 15
    assert len(residuals[17, False]) > len(residuals[9, False]) > 15
    assert set(costs) == {"with the matrix", "matrix-free"}
    points, seconds, per_point, errors = costs["matrix-free"]
    assert list(points) == [729, 2197]
    assert np.all(seconds > 0) and np.all(per_point > 0)
    # the same solution, with the error of the discretization
    np.testing.assert_allclose(errors, costs["with the matrix"][3], rtol=1e-6)
    assert errors[1] < errors[0] < 0.1


def test_gallery_ball_modes():
    import numpy as np

    example = _gallery_example("ball_modes")
    grid, eigenvalues, shapes = example.modes(n=8, acc=2, count=9)
    assert grid.shape == (8, 8, 16) and len(shapes) == 9
    assert shapes[0].shape == grid.shape
    # the multiplicities 1, 3, 5 of the degrees 0, 1, 2
    exact = list(example.EXACT.values())
    for group, value in zip(
        (eigenvalues[:1], eigenvalues[1:4], eigenvalues[4:9]), exact
    ):
        assert np.all(np.abs(group - value) < 0.1 * value)
    errors = example.convergence(disk=(10, 20), ball=(6, 8))
    for acc in (2, 4):
        assert errors["disk", acc][1][1] < errors["disk", acc][1][0] / 3
        assert errors["ball", acc][1][1] < errors["ball", acc][1][0]


def test_gallery_step_size():
    import numpy as np

    example = _gallery_example("step_size")
    steps, curves, ridders = example.errors_against_step(steps=np.logspace(-10, 0, 11))
    assert set(curves) == set(example.METHODS)
    for name, (errors, _step, error) in curves.items():
        assert errors.shape == steps.shape
        if name != "complex step":
            # the default step beats the largest and the smallest step
            assert error < errors[0] and error < errors[-1]
    assert curves["complex step"][2] < 1e-15
    assert curves["central, acc=6"][2] < curves["central, acc=2"][2] / 100
    assert ridders < 1e-13
    measured = example.estimates()
    default = measured["default"]
    # the default error estimates are not too small
    assert np.all(default[:, 0] <= 1.5 * default[:, 1])
    assert np.all(measured["richardson"][:, 0] < 1e-12)


def test_gallery_ocean_fronts():
    import numpy as np

    example = _gallery_example("ocean_fronts")
    T, gradient, chunks, difference = example.compute(
        n_lat=40, n_lon=60, chunks=(10, 15)
    )
    assert gradient.dims == ("lat", "lon")
    assert len(chunks[0]) == 4 and len(chunks[1]) == 4
    # the chunks leave no trace
    assert difference < 1e-12
    # the gradient is largest at the front, a few K per 100 km
    assert 1 < float(gradient.max()) < 20
    # it agrees with numpy.gradient on the sphere away from the boundary
    per_degree = example.RADIUS * np.pi / 180 / 100
    north, east = np.gradient(T.values, T.lat.values, T.lon.values)
    cos = np.cos(np.radians(T.lat.values))[:, None]
    reference = np.hypot(north / per_degree, east / (per_degree * cos))
    inner = (slice(2, -2), slice(2, -2))
    assert np.max(np.abs(gradient.values - reference)[inner]) < 0.1 * float(
        gradient.max()
    )


def test_gallery_finite_volume():
    import numpy as np

    example = _gallery_example("finite_volume")
    # what the source puts in leaves through the cooled edge
    balance = example.balance(sizes=(8, 16))
    assert [n for n, _, _ in balance] == [8, 16]
    for _, source, outflow in balance:
        assert source == 0.0625
        assert abs(outflow - source) < 1e-13
    sizes, errors = example.convergence(sizes=(8, 16, 32), reference=128)
    harmonic = np.log2(errors["harmonic"][:-1] / errors["harmonic"][1:])
    arithmetic = np.log2(errors["arithmetic"][:-1] / errors["arithmetic"][1:])
    assert np.all(harmonic > 1.8)
    assert np.all((arithmetic > 0.8) & (arithmetic < 1.2))
    assert np.all(errors["harmonic"] < errors["arithmetic"])


def test_gallery_difference_calculus():
    import numpy as np

    example = _gallery_example("difference_calculus")
    fine, x, errors = example.interpolation()
    assert len(x) == 11
    assert max(e.max() for e in errors.values()) < 2e-5
    assert errors["stirling"].max() < 0.1 * errors["bessel"].max()
    # Bessel's formula is the best cubic inside the table
    inside = (fine > 0.2) & (fine < 0.8)
    assert errors["bessel"][inside].max() < errors["newton-forward"][inside].max()

    sizes, quadrature = example.quadrature(sizes=(17, 33, 65))
    for order, expected in ((0, 2), (2, 4), (4, 6)):
        rates = np.log2(quadrature[order][:-1] / quadrature[order][1:])
        assert rates[-1] > expected - 0.3
    assert quadrature[6][-1] < 1e-12

    starts, series, plain = example.series(starts=range(5, 11), terms=(0, 3))
    assert plain[-1] > 0.05
    assert series[3][-1] < 1e-10
    assert np.all(series[3] < series[0])


def test_gallery_fractional():
    import numpy as np

    example = _gallery_example("fractional")
    sizes, errors = example.convergence(sizes=(51, 101, 201), accs=(1, 3))
    # the powers k + j/2 restore the order
    assert errors[3, True][-1] < 1e-5
    assert errors[3, False][-1] > 1e3 * errors[3, True][-1]
    assert np.log2(errors[3, True][-2] / errors[3, True][-1]) > 2
    t, solutions = example.relaxation(alphas=(1, 0.5), n=201)
    assert abs(solutions[1][-1] - np.exp(-20)) < 1e-8
    # slow decay like t^(-1/2) / Gamma(1/2)
    assert abs(solutions[0.5][-1] - 1 / np.sqrt(20 * np.pi)) < 0.01
    x, profiles = example.diffusion(alphas=(2, 1.5), n=201)
    tail = np.abs(x) > 1
    assert profiles[1.5][tail].max() > 100 * profiles[2][tail].max()


@pytest.mark.parametrize("name", FIGURES)
def test_gallery_figures_are_written(name, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")

    example = _gallery_example(name)
    example.plot(example.compute(), tmp_path / "figure.png")

    assert (tmp_path / "figure.png").stat().st_size > 1000


@pytest.mark.parametrize("name", ANIMATIONS)
def test_gallery_animations_are_written(name, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    matplotlib.use("Agg")

    example = _gallery_example(name)
    example.animate(*example.simulate(frames=2), tmp_path / "animation.gif")

    assert (tmp_path / "animation.gif").stat().st_size > 1000


def test_citation_file_names_the_current_version():
    import findiff

    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = re.search(r"^version: *(\S+)$", text, flags=re.M).group(1)
    assert version.strip("\"'") == findiff.__version__
    assert re.search(r'^date-released: *"\d{4}-\d{2}-\d{2}"$', text, flags=re.M)


def test_readme_figure(tmp_path):
    import importlib.util

    import numpy as np

    pytest.importorskip("matplotlib").use("Agg")
    script = DOCS / "scripts" / "make_readme_figure.py"
    spec = importlib.util.spec_from_file_location("make_readme_figure", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    f, df_dx, d2f_dxdy, laplace_f = (values for _, _, values in module.derivatives())
    x = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x, x, indexing="ij")
    envelope = np.exp(-(X**2 + Y**2) / 4)
    exact = (2 * np.cos(2 * X) - X / 2 * np.sin(2 * X)) * np.cos(Y) * envelope
    np.testing.assert_allclose(df_dx, exact, atol=2e-3)
    assert d2f_dxdy.shape == laplace_f.shape == f.shape

    module.make_figure(tmp_path / "derivatives.png")
    assert (tmp_path / "derivatives.png").stat().st_size > 1000


def test_gallery_layered_wall():
    import numpy as np

    example = _gallery_example("layered_wall")
    profiles, sizes, errors = example.compute(sizes=(20, 40, 80))

    # 0.27 W/(m^2 K): the wall loses 8 W per square meter
    assert 1 / example.RESISTANCE == pytest.approx(0.267, abs=1e-3)
    assert example.FLUX == pytest.approx(8.0, abs=0.01)
    # the mean of 1/k over each cell gives the exact temperatures
    assert max(errors["cell"]) < 1e-11
    # the arithmetic mean is worse than the harmonic one, both converge
    for arithmetic, harmonic in zip(errors["arithmetic"], errors["harmonic"]):
        assert harmonic < arithmetic
    assert errors["arithmetic"][0] == pytest.approx(4.13, abs=0.01)
    assert errors["harmonic"][0] == pytest.approx(2.19, abs=0.01)
    assert errors["harmonic"][-1] < errors["harmonic"][0] / 4
    # the heat flux in the brick on the coarse grid
    for average, flux in (("arithmetic", 9.24), ("harmonic", 8.00), ("cell", 8.00)):
        x, u = profiles[average]
        assert -0.8 * (u[1] - u[0]) / (x[1] - x[0]) == pytest.approx(flux, abs=0.01)
    np.testing.assert_allclose(profiles["cell"][1], example.exact(profiles["cell"][0]))


def test_gallery_timoshenko_beam():
    import numpy as np

    example = _gallery_example("timoshenko_beam")
    deep, (x, w, theta), ratios = example.compute()
    # the solution is a polynomial of degree 4, exact with acc=4
    w_exact, theta_exact = example.exact(x, deep)
    np.testing.assert_allclose(w, w_exact, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(theta, theta_exact, rtol=1e-10, atol=1e-14)
    # 28 % more deflection than Euler-Bernoulli for a beam three times as long as high
    assert ratios[1] == pytest.approx(1.2765, abs=1e-4)
    area, inertia = example.section(1.0)
    formula = 1 + 48 * example.E * inertia / (
        5 * example.KAPPA * example.G * area * example.SLENDERNESS**2
    )
    np.testing.assert_allclose(ratios, formula, rtol=1e-8)


def test_gallery_stokes():
    import numpy as np

    example = _gallery_example("stokes")
    h, (u, v, p), psi, errors = example.compute(n=32)
    # the primary eddy of Stokes flow in the cavity, psi = -0.100 near (0.5, 0.765)
    assert psi.min() == pytest.approx(-0.100, abs=2e-3)
    i, j = np.unravel_index(psi.argmin(), psi.shape)
    assert (i * h, j * h) == pytest.approx((0.5, 0.77), abs=0.04)
    # the velocity converges with order 2 and is free of divergence
    orders = np.log2(errors[:-1, :3] / errors[1:, :3])
    assert np.all(orders > 1.8)
    assert np.all(errors[:, 3] < 1e-9)


def test_gallery_gray_scott():
    import numpy as np

    example = _gallery_example("gray_scott")
    t, spots, stripes = example.simulate(frames=2, n=32, duration=1000)
    assert spots.shape == (3, 32, 32) and stripes.shape == (3, 32, 32)
    np.testing.assert_allclose(t, [0, 500, 1000])
    # the seeds grow, and the concentrations stay between 0 and 1
    for frames in (spots, stripes):
        assert np.all(frames[-1] > -0.1) and np.all(frames[-1] < 1)
        assert (frames[-1] > 0.1).sum() > (frames[0] > 0.1).sum()


def _modules():
    import pkgutil

    import findiff

    return sorted(
        "findiff." + module.name for module in pkgutil.iter_modules(findiff.__path__)
    )


@pytest.mark.parametrize("name", _modules())
def test_docstring_examples(name):
    """The examples in the docstrings, shown in the API reference, run and
    give the results they claim."""
    import doctest
    import importlib

    module = importlib.import_module(name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for test in finder.find(module, name):
            runner.run(test, out=lambda text: None)
    failed, attempted = runner.summarize(verbose=False)
    assert failed == 0, "%d of %d docstring examples of %s fail" % (
        failed,
        attempted,
        name,
    )
