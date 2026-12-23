"""Compatibility imports; surface conversion lives in :mod:`geoh5vista.converters.surface`."""

import warnings

warnings.warn(
    "geoh5vista.surface is deprecated; use geoh5vista.converters.surface instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.surface import (
    FUNCTION_DISPLAY_NAMES,
    MODULE_DISPLAY_NAME,
    surface_geom_to_vtk,
    surface_to_vtk,
    vtk_geom_to_surface,
    vtk_to_surface,
)

__all__ = (
    "FUNCTION_DISPLAY_NAMES",
    "MODULE_DISPLAY_NAME",
    "surface_geom_to_vtk",
    "surface_to_vtk",
    "vtk_geom_to_surface",
    "vtk_to_surface",
)
