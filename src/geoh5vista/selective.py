"""Compatibility imports; selective loading lives in :mod:`geoh5vista.io.selective`."""

import warnings

warnings.warn(
    "geoh5vista.selective is deprecated; use geoh5vista.io.selective instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .io.selective import read_geoh5_entities

__all__ = ("read_geoh5_entities",)
