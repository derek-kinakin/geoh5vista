"""Compatibility imports; slicer conversion lives in :mod:`geoh5vista.converters.slicer`."""

import warnings

warnings.warn(
    "geoh5vista.slicer is deprecated; use geoh5vista.converters.slicer instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.slicer import (
    FUNCTION_DISPLAY_NAMES,
    MODULE_DISPLAY_NAME,
    slicer_to_vtk_plane,
)

__all__ = ("FUNCTION_DISPLAY_NAMES", "MODULE_DISPLAY_NAME", "slicer_to_vtk_plane")
