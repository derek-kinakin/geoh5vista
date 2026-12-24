"""Compatibility imports; catalog discovery lives in :mod:`geoh5vista.io.catalog`."""

import warnings

warnings.warn(
    "geoh5vista.catalog is deprecated; use geoh5vista.io.catalog and geoh5vista.models instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .io.catalog import catalog_geoh5
from .models import EntityMetadata

__all__ = ("EntityMetadata", "catalog_geoh5")
