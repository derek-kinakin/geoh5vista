"""Convert geoh5 objects to and from PyVista for visualization and processing.

``catalog_geoh5`` and ``read_workspace_hierarchy`` provide detached,
metadata-only discovery without importing PyVista/VTK. Conversion and
payload-reading entry points are loaded lazily when accessed. See the
conversion reference for supported entities and round-trip limitations.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from .io.catalog import catalog_geoh5
from .io.hierarchy import read_workspace_hierarchy
from .models import EntityMetadata, HierarchyEntity, WorkspaceHierarchy

if TYPE_CHECKING:
    from .converters.dispatch import geoh5wrap, vtkwrap
    from .io.readers import read_geoh5
    from .io.selective import read_geoh5_entities
    from .io.writers import write_geoh5

try:
    __version__ = version("geoh5vista")
except PackageNotFoundError:
    # Fallback for non-installed, source-only execution contexts.
    __version__ = "unknown"


__all__ = (
    "EntityMetadata",
    "HierarchyEntity",
    "WorkspaceHierarchy",
    "catalog_geoh5",
    "geoh5wrap",
    "read_geoh5",
    "read_geoh5_entities",
    "read_workspace_hierarchy",
    "vtkwrap",
    "write_geoh5"
)


_LAZY_EXPORTS = {
    "geoh5wrap": ".converters.dispatch",
    "read_geoh5": ".io.readers",
    "read_geoh5_entities": ".io.selective",
    "vtkwrap": ".converters.dispatch",
    "write_geoh5": ".io.writers",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        value = getattr(import_module(_LAZY_EXPORTS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
