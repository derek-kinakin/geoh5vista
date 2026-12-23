"""Compatibility imports; label conversion lives in :mod:`geoh5vista.converters.label`."""

import warnings

warnings.warn(
    "geoh5vista.label is deprecated; use geoh5vista.converters.label instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.label import (
    FUNCTION_DISPLAY_NAMES,
    MODULE_DISPLAY_NAME,
    get_label_text,
    label_geom_to_vtk,
    label_to_vtk,
)

__all__ = (
    "FUNCTION_DISPLAY_NAMES",
    "MODULE_DISPLAY_NAME",
    "get_label_text",
    "label_geom_to_vtk",
    "label_to_vtk",
)
