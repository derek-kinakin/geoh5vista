"""Compatibility imports; see :mod:`geoh5vista.converters.blockmodel`."""

import warnings

warnings.warn(
    "geoh5vista.blockmodel is deprecated; use geoh5vista.converters.blockmodel instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters import blockmodel as _blockmodel
from .converters.blockmodel import (
    blockmodel_grid_geom_to_image_vtk,
    blockmodel_grid_geom_to_structured_vtk,
    blockmodel_to_vtk,
    get_blockmodel_shape,
    vtk_geom_to_blockmodel,
    vtk_to_blockmodel,
)

__all__ = (
    "blockmodel_grid_geom_to_image_vtk",
    "blockmodel_grid_geom_to_structured_vtk",
    "blockmodel_to_vtk",
    "get_blockmodel_shape",
    "vtk_geom_to_blockmodel",
    "vtk_to_blockmodel",
)

# Deprecated display metadata stays importable until removal but is not re-exported.
MODULE_DISPLAY_NAME = _blockmodel._MODULE_DISPLAY_NAME
FUNCTION_DISPLAY_NAMES = _blockmodel._FUNCTION_DISPLAY_NAMES
