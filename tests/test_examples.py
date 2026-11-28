import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"

# The training and analysis examples are not included since they require
# installing quite large libraries and can take a significant amount of time.
EXCLUDE = {
    "forces_and_energies/training_pytorch.py",
    "forces_and_energies/training_tensorflow.py",
    "forces_and_energies/analysis.py",
    "clustering/training.py",
}

EXAMPLE_FILES = sorted(
    path.relative_to(EXAMPLES).as_posix()
    for path in EXAMPLES.rglob("*.py")
    if path.relative_to(EXAMPLES).as_posix() not in EXCLUDE
)


@pytest.mark.parametrize("example", EXAMPLE_FILES)
def test_example(example, monkeypatch):
    """Runs an example script from its own folder, like a user would."""
    path = EXAMPLES / example
    monkeypatch.chdir(path.parent)
    monkeypatch.syspath_prepend(str(path.parent))
    try:
        runpy.run_path(str(path), run_name=path.stem)
    finally:
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close("all")
