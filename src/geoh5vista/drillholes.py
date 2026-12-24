"""Compatibility imports for drillhole conversion and VTM persistence."""

import warnings
from typing import Final

warnings.warn(
    "geoh5vista.drillholes is deprecated; use geoh5vista.converters.drillholes "
    "and geoh5vista.io.drillhole_vtm instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import drillholes as _drillholes
from .converters.drillholes import drillhole_to_vtk, drillholes_to_vtk
from .io import drillhole_vtm as _drillhole_vtm
from .io.drillhole_vtm import read_drillholes, save_drillholes

__all__ = (
    "drillhole_to_vtk",
    "drillholes_to_vtk",
    "read_drillholes",
    "save_drillholes",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME: Final[str] = _drillholes._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES: Final[dict[str, str]] = {
    name: label
    for module in (_drillholes, _drillhole_vtm)
    for name, label in module._FUNCTION_DISPLAY_NAMES.items()
    if name in __all__
}
