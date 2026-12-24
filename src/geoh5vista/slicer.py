"""Compatibility imports; slicer conversion lives in :mod:`geoh5vista.converters.slicer`."""

import warnings

warnings.warn(
    "geoh5vista.slicer is deprecated; use geoh5vista.converters.slicer instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import slicer as _slicer
from .converters.slicer import slicer_to_vtk_plane

__all__ = ("slicer_to_vtk_plane",)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _slicer._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _slicer._FUNCTION_DISPLAY_NAMES
