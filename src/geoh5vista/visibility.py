"""Deprecated; entity visibility is resolved by geoh5vista's readers and converters."""

import warnings

warnings.warn(
    "geoh5vista.visibility is deprecated and will be removed in 0.17; read the stored "
    "'visible' field from catalog_geoh5 or read_workspace_hierarchy records instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .io import _hdf5, _visibility

__all__ = ()

# Importable until removal for existing callers, but not re-exported.
entity_visibility = _visibility.entity_visibility
stored_visibility = _visibility.stored_visibility
project_group = _hdf5.project_group
