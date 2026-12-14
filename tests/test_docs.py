"""Runs the code examples of the documentation.

The examples of a page are executed in order and share their variables. A
page of the guides explains things with snippets that are not complete
programs, so three kinds of blocks are skipped: blocks that are no Python
code (printed results), blocks that use names the page never defines, and
blocks that need an optional package which is not installed. Everything
else must run. The recipes of the cookbook are complete programs and must
run without exception.
"""

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "source"

# snippets with placeholders instead of code
PLACEHOLDERS = ("LinearOperator(...)",)

# pages whose blocks are complete programs
SELF_CONTAINED = ("cookbook.rst",)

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


@pytest.mark.parametrize("page", _pages(), ids=lambda page: page.name)
def test_code_examples_run(page, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)  # examples may write files
    self_contained = page.name in SELF_CONTAINED
    namespace = {}
    executed = 0
    missing_package = None
    try:
        for number, block in enumerate(_code_blocks(page)):
            if any(placeholder in block for placeholder in PLACEHOLDERS):
                continue
            where = f"{page.name}, code block {number}"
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
        pytest.skip(f"The examples of {page.name} need {missing_package}")
    assert executed > 0, f"No code block of {page.name} could be executed"


def test_documentation_is_found():
    if not DOCS.is_dir():
        pytest.skip("The documentation sources are not available")
    names = {page.name for page in _pages()}
    assert {"cookbook.rst", "solving-pdes.rst", "boundary-conditions.rst"} <= names


GALLERY = DOCS / "gallery"


def _gallery_example(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, GALLERY / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize("name", ["double_slit", "tunneling"])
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
