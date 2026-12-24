"""The curated examples run end to end on synthetic data using supported imports."""

import runpy
import sys
import warnings
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_runs(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(path)])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*geoh5vista", category=DeprecationWarning)
        runpy.run_path(str(path), run_name="__main__")
    assert list(tmp_path.glob("*.geoh5"))
