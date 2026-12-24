"""Canonical package boundaries and deprecated compatibility imports."""

import ast
import os
import re
import subprocess
import sys
import warnings
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

import geoh5vista

COMPATIBILITY_MODULES = (
    ("blockmodel", "geoh5vista.converters.blockmodel"),
    ("curve", "geoh5vista.converters.curve"),
    ("data", "geoh5vista.converters.arrays and geoh5vista.converters.metadata"),
    ("drillholes", "geoh5vista.converters.drillholes and geoh5vista.io.drillhole_vtm"),
    ("grid2d", "geoh5vista.converters.grid2d"),
    ("label", "geoh5vista.converters.label"),
    ("points", "geoh5vista.converters.points"),
    ("slicer", "geoh5vista.converters.slicer"),
    ("surface", "geoh5vista.converters.surface"),
    ("catalog", "geoh5vista.io.catalog and geoh5vista.models"),
    ("hierarchy", "geoh5vista.io.hierarchy"),
    ("selective", "geoh5vista.io.selective"),
    ("constants", "geoh5vista.converters.registry"),
    ("visibility", "read the stored 'visible' field"),
    (
        "wrapper",
        (
            "geoh5vista.converters.dispatch, geoh5vista.io.readers, or "
            "geoh5vista.io.writers"
        ),
    ),
)

DEPRECATED_MODULES = (
    *COMPATIBILITY_MODULES,
    ("utilities", "will be removed in 0.17"),
)


@pytest.mark.parametrize(("name", "replacement"), DEPRECATED_MODULES)
def test_legacy_modules_warn_and_remain_importable(name, replacement, monkeypatch):
    # Other test modules may already have imported it; the warning fires on first import.
    monkeypatch.delitem(sys.modules, f"geoh5vista.{name}", raising=False)
    with pytest.warns(
        DeprecationWarning,
        match=f"geoh5vista\\.{name} is deprecated",
    ) as captured:
        module = import_module(f"geoh5vista.{name}")
    assert module.__name__ == f"geoh5vista.{name}"
    assert replacement in str(captured[0].message)


@pytest.mark.parametrize(("name", "replacement"), COMPATIBILITY_MODULES)
def test_legacy_module_exports_are_canonical_objects(name, replacement):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        module = import_module(f"geoh5vista.{name}")
    canonical = [import_module(path) for path in re.findall(r"geoh5vista\.[\w.]+", replacement)]
    for export in module.__all__:
        value = getattr(module, export)
        assert any(getattr(source, export, None) is value for source in canonical), export


DISPLAY_NAME_MODULES = (
    *(
        f"geoh5vista.converters.{name}"
        for name in (
            "arrays", "blockmodel", "curve", "dispatch", "drillholes", "grid2d",
            "label", "metadata", "points", "slicer", "surface",
        )
    ),
    "geoh5vista.io.drillhole_vtm",
    "geoh5vista.io.readers",
    "geoh5vista.io.writers",
)


@pytest.mark.parametrize("path", DISPLAY_NAME_MODULES)
def test_display_names_are_deprecated(path):
    module = import_module(path)
    for name in ("MODULE_DISPLAY_NAME", "FUNCTION_DISPLAY_NAMES"):
        assert name not in module.__all__
        with pytest.warns(DeprecationWarning, match=f"{path}.{name} is deprecated") as record:
            value = getattr(module, name)
        assert value is getattr(module, f"_{name}")
        assert record[0].filename == __file__
    with pytest.deprecated_call():
        exec(f"from {path} import FUNCTION_DISPLAY_NAMES", {})
    with pytest.raises(AttributeError):
        _ = module.missing


def test_package_root_exports_use_canonical_modules():
    from geoh5vista.converters.dispatch import geoh5wrap, vtkwrap
    from geoh5vista.io.catalog import catalog_geoh5
    from geoh5vista.io.readers import read_geoh5
    from geoh5vista.io.selective import read_geoh5_entities
    from geoh5vista.io.writers import write_geoh5
    from geoh5vista.models import EntityMetadata

    assert geoh5vista.EntityMetadata is EntityMetadata
    assert geoh5vista.catalog_geoh5 is catalog_geoh5
    assert geoh5vista.geoh5wrap is geoh5wrap
    assert geoh5vista.read_geoh5 is read_geoh5
    assert geoh5vista.read_geoh5_entities is read_geoh5_entities
    assert geoh5vista.vtkwrap is vtkwrap
    assert geoh5vista.write_geoh5 is write_geoh5
    assert set(geoh5vista.__all__).issubset(dir(geoh5vista))


def test_metadata_subpackages_do_not_import_vtk_or_loaders():
    code = """
import importlib.abc
import sys

class NoVTK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('pyvista', 'vtk', 'vtkmodules'):
            raise AssertionError('VTK import attempted: ' + fullname)

sys.meta_path.insert(0, NoVTK())
import geoh5vista
import geoh5vista.io
import geoh5vista.converters
import geoh5vista.models
import geoh5vista.converters.registry
import geoh5vista.io.hierarchy
import geoh5vista.io.catalog
import geoh5vista.io._visibility
for name in (
    'geoh5vista.converters.dispatch',
    'geoh5vista.converters.arrays',
    'geoh5vista.converters.metadata',
    'geoh5vista.converters.drillholes',
    'geoh5vista.io.readers',
    'geoh5vista.io.selective',
    'geoh5vista.io.writers',
    'geoh5vista.io.drillhole_vtm',
):
    assert name not in sys.modules, name
assert set(geoh5vista.__all__).issubset(dir(geoh5vista))
"""
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_library_modules_do_not_import_deprecated_modules():
    root = Path(__file__).parents[1] / "src" / "geoh5vista"
    deprecated = {f"geoh5vista.{name}" for name, _ in DEPRECATED_MODULES}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root.parent).with_suffix("")
        if ".".join(relative.parts) in deprecated:
            continue
        package = ".".join(relative.parent.parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                imported = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            assert not deprecated.intersection(imported), (str(relative), imported)
