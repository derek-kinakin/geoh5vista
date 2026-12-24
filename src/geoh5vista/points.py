"""Compatibility imports; point conversion lives in :mod:`geoh5vista.converters.points`."""

import warnings

warnings.warn(
    "geoh5vista.points is deprecated; use geoh5vista.converters.points instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import points as _points
from .converters.points import (
    points_geom_to_vtk,
    points_to_vtk,
    vtk_geom_to_points,
    vtk_to_points,
)

__all__ = (
    "points_geom_to_vtk",
    "points_to_vtk",
    "vtk_geom_to_points",
    "vtk_to_points",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _points._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _points._FUNCTION_DISPLAY_NAMES
