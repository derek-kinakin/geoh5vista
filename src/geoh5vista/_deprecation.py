"""Helpers for deprecating public module attributes."""

import warnings
from collections.abc import Callable, Mapping

REMOVAL_VERSION = "0.17"


def deprecated_attributes(module: str, values: Mapping[str, object]) -> Callable[[str], object]:
    """Return a module ``__getattr__`` that warns before returning deprecated values."""

    def __getattr__(name: str) -> object:
        if name in values:
            warnings.warn(
                f"{module}.{name} is deprecated and will be removed in {REMOVAL_VERSION}; "
                "geoh5vista does not use it.",
                DeprecationWarning,
                stacklevel=2,
            )
            return values[name]
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
