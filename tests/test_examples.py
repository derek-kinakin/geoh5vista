"""The curated examples run end to end on synthetic data using supported imports."""

import ast
import runpy
import sys
import warnings
from pathlib import Path

import pytest

from tests.test_imports import DEPRECATED_MODULES

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_runs_without_deprecated_imports(path, tmp_path, monkeypatch):
    deprecated = {f"geoh5vista.{name}" for name, _ in DEPRECATED_MODULES}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported = {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported = {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
        else:
            continue
        assert not deprecated & imported, imported

    # Already-imported deprecated modules do not warn again, hence the static check above.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(path)])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*geoh5vista", category=DeprecationWarning)
        runpy.run_path(str(path), run_name="__main__")
    assert list(tmp_path.glob("*.geoh5"))
