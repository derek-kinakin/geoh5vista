"""Compatibility imports; grid conversion lives in :mod:`geoh5vista.converters.grid2d`."""

import warnings

warnings.warn(
    "geoh5vista.grid2d is deprecated; use geoh5vista.converters.grid2d instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import grid2d as _grid2d
from .converters.grid2d import (
    grid2d_geom_to_vtk,
    grid2d_to_vtk,
    vtk_geom_to_grid2d,
    vtk_to_grid2d,
)

__all__ = (
    "grid2d_geom_to_vtk",
    "grid2d_to_vtk",
    "vtk_geom_to_grid2d",
    "vtk_to_grid2d",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _grid2d._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _grid2d._FUNCTION_DISPLAY_NAMES
