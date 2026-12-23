"""Compatibility imports; curve conversion lives in :mod:`geoh5vista.converters.curve`."""

import warnings

warnings.warn(
    "geoh5vista.curve is deprecated; use geoh5vista.converters.curve instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.curve import (
    FUNCTION_DISPLAY_NAMES,
    MODULE_DISPLAY_NAME,
    curve_geom_to_vtk,
    curve_to_vtk,
    vtk_geom_to_curve,
    vtk_to_curve,
)

__all__ = (
    "FUNCTION_DISPLAY_NAMES",
    "MODULE_DISPLAY_NAME",
    "curve_geom_to_vtk",
    "curve_to_vtk",
    "vtk_geom_to_curve",
    "vtk_to_curve",
)
