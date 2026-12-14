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
