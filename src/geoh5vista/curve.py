"""Compatibility imports; curve conversion lives in :mod:`geoh5vista.converters.curve`."""

import warnings

warnings.warn(
    "geoh5vista.curve is deprecated; use geoh5vista.converters.curve instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import curve as _curve
from .converters.curve import (
    curve_geom_to_vtk,
    curve_to_vtk,
    vtk_geom_to_curve,
    vtk_to_curve,
)

__all__ = (
    "curve_geom_to_vtk",
    "curve_to_vtk",
    "vtk_geom_to_curve",
    "vtk_to_curve",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _curve._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _curve._FUNCTION_DISPLAY_NAMES
