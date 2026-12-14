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

#### **Do you intend to add a new feature or change an existing one?**

* Suggest your change in the [findiff discussion forum](https://github.com/maroba/findiff/discussions) and
  start writing code.

* Do not open an issue on GitHub until you have collected positive feedback about the change. GitHub issues are
  primarily intended for bug reports and fixes.

#### **Do you have questions about the source code?**

* Ask any question about how to use *findiff* in
  the [discussion forum](https://github.com/maroba/findiff/discussions).

#### **Releasing a new version** (maintainers)

* Set `__version__` in `findiff/__init__.py` and make sure `CHANGES.md` is up to date.

* Once the checks on `master` are green, publish a GitHub release with a new tag `vX.Y.Z` (or push that tag).
  The tag starts the `Release` workflow, which builds the package and uploads it to PyPI. It refuses to run if
  the tag does not match `__version__`.

Thanks! :heart: :heart: :heart:

The *findiff* Team