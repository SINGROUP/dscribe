Contributing
============

Follow these general instructions if you wish to contribute a new descriptor
implementation to DScribe:

    1. Contact the authors to discuss your idea for a new descriptor
       implementation.
    2. Read the code style guideline and the development setup (below).
    3. Fork the repository and do all modifications within it.
    4. Implement the descriptor as a class within a new module in
       *dscribe/descriptors/*. The descriptor class should inherit from the
       :class:`.DescriptorGlobal` or :class:`.DescriptorLocal` class.
    5. Create new test module for the descriptor in *tests/*. `pytest
       <https://docs.pytest.org/>`_ is used as the testing framework and
       several test utilities can be found in *tests/conftest.py*. Ensure that
       your new tests and the existing tests run successfully (see below).
    6. Create tutorial for the descriptor in *docs/src/tutorials*.
       Follow the structure of the existing tutorials.
    7. Create a pull request in GitHub.

Development setup
-----------------
The development environment is managed with `uv
<https://docs.astral.sh/uv/>`_. After cloning the repository, fetch the Eigen
submodule and create an environment with all the development dependencies:

.. code-block:: sh

    git submodule update --init
    uv sync --group dev
    uv run pre-commit install

This compiles the C++ extension and installs the package in editable mode.
Changes to the Python code are picked up automatically, but after modifying the
C++ code in *dscribe/ext* you need to rebuild it with :code:`uv sync --reinstall-package dscribe`.

Common tasks:

.. code-block:: sh

    uv run pytest                     # Run the tests
    uv run ruff check                 # Lint
    uv run ruff format                # Format
    uv run pre-commit run --all-files # Run all pre-commit checks
    uv run sphinx-build -b html docs/src docs/_build/html  # Build the docs

Note that the tests should be started with :code:`pytest`, not
:code:`python -m pytest`, so that the installed package (with its compiled
extension) is imported instead of the source folder.

Code style guideline
--------------------
  - Code is formatted and linted with `ruff <https://docs.astral.sh/ruff/>`_
    (formatting is compatible with the Black code style). The pre-commit hooks
    run it automatically on each commit, and any remaining issues are caught by
    the checks in CI.
  - Classes and functions should be documented by following the `Google style guide
    <http://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings>`_
    that can be interpreted by the `sphinx Napoleon-extension
    <https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html>`_

Releases
--------
Releases are made by bumping the version in *pyproject.toml*, adding an entry
to *docs/src/changelog.rst*, and pushing a tag of the form :code:`vX.Y.Z`. The
tag triggers GitHub Actions that build the source distribution and wheels,
publish them to PyPI and update the documentation.
