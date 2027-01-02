"""Canonical package boundaries and removed legacy modules."""

import ast
import os
import subprocess
import sys
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

import geoh5vista

# Deprecated in 0.15.0 and removed in 0.16.0.
REMOVED_MODULES = (
    "blockmodel", "catalog", "constants", "curve", "data", "drillholes", "grid2d",
    "hierarchy", "label", "points", "selective", "slicer", "surface", "utilities",
    "visibility", "wrapper",
)

SOURCE = Path(geoh5vista.__file__).parent


@pytest.mark.parametrize("name", REMOVED_MODULES)
def test_removed_legacy_modules_are_not_importable(name):
    with pytest.raises(ModuleNotFoundError):
        import_module(f"geoh5vista.{name}")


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


def test_library_modules_do_not_import_removed_modules():
    root = Path(__file__).parents[1] / "src" / "geoh5vista"
    removed = {f"geoh5vista.{name}" for name in REMOVED_MODULES}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root.parent).with_suffix("")
        package = ".".join(relative.parent.parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                imported = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            assert not removed.intersection(imported), (str(relative), imported)


PUBLIC_MODULES = [
    f"geoh5vista.{path.relative_to(SOURCE).with_suffix('').as_posix().replace('/', '.')}"
    for path in sorted(SOURCE.rglob("*.py"))
    if not path.name.startswith("_")
]


@pytest.mark.parametrize("name", PUBLIC_MODULES)
def test_public_modules_declare_importable_names(name):
    module = import_module(name)

    assert isinstance(module.__all__, tuple)
    assert all(hasattr(module, exported) for exported in module.__all__)
