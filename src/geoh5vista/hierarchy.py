"""Compatibility imports; native discovery lives in :mod:`geoh5vista.io.hierarchy`."""

import warnings

warnings.warn(
    "geoh5vista.hierarchy is deprecated; use geoh5vista.io.hierarchy instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .io._hdf5 import dataset, group, text, uid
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
    "dataset",
    "group",
    "read_hierarchy",
    "read_workspace_hierarchy",
    "text",
    "uid",
)
