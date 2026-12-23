"""Compatibility imports; point conversion lives in :mod:`geoh5vista.converters.points`."""

import warnings

warnings.warn(
    "geoh5vista.points is deprecated; use geoh5vista.converters.points instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.points import (
    FUNCTION_DISPLAY_NAMES,
    MODULE_DISPLAY_NAME,
    points_geom_to_vtk,
    points_to_vtk,
    vtk_geom_to_points,
    vtk_to_points,
)

__all__ = (
    "FUNCTION_DISPLAY_NAMES",
    "MODULE_DISPLAY_NAME",
    "points_geom_to_vtk",
    "points_to_vtk",
    "vtk_geom_to_points",
    "vtk_to_points",
)
