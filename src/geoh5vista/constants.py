"""Deprecated; conversion capabilities live in :mod:`geoh5vista.converters.registry`."""

import warnings

warnings.warn(
    "geoh5vista.constants is deprecated and will be removed in 0.17; "
    "use geoh5vista.converters.registry instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .converters.registry import _DATASKIP, CONVERTERS, SUPPORTED

__all__ = ("CONVERTERS", "SUPPORTED")

# Importable until removal for existing callers, but not re-exported.
# DATASKIP is used privately by geoh5vista.converters.arrays; GEOH5SKIP is unused.
DATASKIP = _DATASKIP

GEOH5SKIP = [
    "ReferencedData",
    "TextData",
    "FloatData",
    "IntegerData",
    "FilenameData",
    "ContainerGroup",
    "VisualParameters",
    "GeometricDataConstants",
    "GeoImage",
    "Octree",
    "DrapeModel",
    "AirborneMagnetics",
    "PotentialElectrode",
    "AirborneEMSurvey",
    "AirborneTEMSurvey",
    "AirborneTEMReceivers",
    "AirborneFEMTransmitters",
    "VP Model",
    "UIJsonGroup",
    "InterpretationSection",
    "BooleanData",
    "PropertyGroup",
    "CommentsData",
    "CustomGroup",
    "Maxwell plate",
    "ioGAS Points"
]
