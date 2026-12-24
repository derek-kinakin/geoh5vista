"""Compatibility imports; label conversion lives in :mod:`geoh5vista.converters.label`."""

import warnings

warnings.warn(
    "geoh5vista.label is deprecated; use geoh5vista.converters.label instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import label as _label
from .converters.label import (
    get_label_text,
    label_geom_to_vtk,
    label_to_vtk,
)

__all__ = (
    "get_label_text",
    "label_geom_to_vtk",
    "label_to_vtk",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _label._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _label._FUNCTION_DISPLAY_NAMES
