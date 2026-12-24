"""Compatibility imports for file I/O and converter dispatch."""

import warnings
from typing import Final

warnings.warn(
    "geoh5vista.wrapper is deprecated; use geoh5vista.converters.dispatch, "
    "geoh5vista.io.readers, or geoh5vista.io.writers instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import dispatch as _dispatch
from .converters.dispatch import geoh5wrap, vtkwrap
from .io import readers as _readers
from .io import writers as _writers
from .io.readers import read_geoh5
from .io.writers import write_geoh5

__all__ = (
    "geoh5wrap",
    "read_geoh5",
    "vtkwrap",
    "write_geoh5",
)

# Importable until removal for existing callers, but not re-exported.
GEOH5WRAPPERS = _dispatch.GEOH5WRAPPERS
VTKWRAPPERS = _dispatch.VTKWRAPPERS
entities_to_vtk = _dispatch.entities_to_vtk
vtk_to_entities = _writers.vtk_to_entities

MODULE_DISPLAY_NAME: Final[str] = "Wrapper"
FUNCTION_DISPLAY_NAMES: Final[dict[str, str]] = {
    name: label
    for module in (_dispatch, _readers, _writers)
    for name, label in module._FUNCTION_DISPLAY_NAMES.items()
    if name in __all__
}
