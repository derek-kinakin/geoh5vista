"""Compatibility imports; surface conversion lives in :mod:`geoh5vista.converters.surface`."""

import warnings

warnings.warn(
    "geoh5vista.surface is deprecated; use geoh5vista.converters.surface instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import surface as _surface
from .converters.surface import (
    surface_geom_to_vtk,
    surface_to_vtk,
    vtk_geom_to_surface,
    vtk_to_surface,
)

__all__ = (
    "surface_geom_to_vtk",
    "surface_to_vtk",
    "vtk_geom_to_surface",
    "vtk_to_surface",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _surface._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _surface._FUNCTION_DISPLAY_NAMES
