"""Compatibility imports; native discovery lives in :mod:`geoh5vista.io.hierarchy`."""

import warnings

warnings.warn(
    "geoh5vista.hierarchy is deprecated; use geoh5vista.io.hierarchy instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .io import _hdf5
from .io.hierarchy import (
    HierarchyNode,
    concatenated_object_type,
    concatenated_records,
    read_hierarchy,
    read_workspace_hierarchy,
)

__all__ = (
    "HierarchyNode",
    "concatenated_object_type",
    "concatenated_records",
    "read_hierarchy",
    "read_workspace_hierarchy",
)

# Private HDF5 helpers, importable until removal for existing callers but not re-exported.
dataset = _hdf5.dataset
group = _hdf5.group
text = _hdf5.text
uid = _hdf5.uid
