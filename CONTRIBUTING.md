## How to contribute to *findiff*

#### **Did you find a bug?**

* **Ensure the bug was not already reported** by searching on GitHub
  under [Issues](https://github.com/maroba/findiff/issues).

* If you're unable to find an open issue addressing the
  problem, [open a new one](https://github.com/maroba/findiff/issues/new). Be sure to include a **title and clear
  description**, as much relevant information as possible, and a **code sample** or an **executable test case**
  demonstrating the expected behavior that is not occurring.

#### **Did you write a patch that fixes a bug?**

* Open a new GitHub pull request with the patch.

* Ensure the PR description clearly describes the problem and solution. Include the relevant issue number if applicable.

* The checks of a pull request can be run locally before pushing:

  ```
  pytest                         # the tests; warnings count as errors
  pytest -W default              # ... or not, e.g. with old versions of NumPy and SciPy
  tox run -e fmt,lint            # formatting and lint rules (ruff)
  ruff format . && ruff check --fix .    # fixes most of what fmt and lint report
  ```

  `tox` installs the version of `ruff` that the checks use; another version may format differently.

#### **Do you intend to add a new feature or change an existing one?**

* Suggest your change in the [findiff discussion forum](https://github.com/maroba/findiff/discussions) and
  start writing code.

* Do not open an issue on GitHub until you have collected positive feedback about the change. GitHub issues are
  primarily intended for bug reports and fixes.

#### **Do you have questions about the source code?**

* Ask any question about how to use *findiff* in
  the [discussion forum](https://github.com/maroba/findiff/discussions).

#### **Releasing a new version** (maintainers)

* Set `__version__` in `findiff/__init__.py`, set `version` and `date-released` in `CITATION.cff` and make sure
  `CHANGES.md` is up to date.

* Once the checks on `master` are green, publish a GitHub release with a new tag `vX.Y.Z` (or push that tag).
  The tag starts the `Release` workflow, which builds the package, runs the tests against the built wheel and
  uploads it to PyPI. Nothing is uploaded if the tag does not match `__version__` or a test fails.

Thanks! :heart: :heart: :heart:

The *findiff* Team