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

OPTIONAL_PACKAGES = ("jax", "cupy")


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
    "advection_diffusion",
    "boundary_layer",
    "convergence",
    "critical_points",
    "curvature",
    "double_well",
    "drum",
    "edges",
    "error_estimate",
    "field_lines",
    "heat_equation",
    "heat_plate",
    "kepler",
    "laplace_poisson",
    "matrices",
    "oscillator",
    "polar",
    "short_waves",
    "stencils",
    "vortices",
]
# examples with an animation: simulate() and animate(*result, path)
ANIMATIONS = ["double_slit", "tunneling"]


def _gallery_example(name):
    import importlib.util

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
    np.testing.assert_allclose(frequencies, exact, rtol=0.02)
    np.testing.assert_allclose(
        frequencies / frequencies[0], exact / exact[0], rtol=3e-3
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
