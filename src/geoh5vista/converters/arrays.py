"""Transfer observations and provenance between geoh5py and PyVista.

Ordinary objects and BlockModels use different cell ordering. Referenced and
object-associated arrays carry metadata needed to restore their semantics;
export preflight rejects cases that would silently lose supported data.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import product
from typing import Final, TypeGuard
from uuid import UUID

import numpy as np
import pyvista
from geoh5py.data import Colour
from geoh5py.data.boolean_data import BooleanData
from geoh5py.data.data import Data
from geoh5py.data.data_type import DataTypeEnum
from geoh5py.data.float_data import FloatData
from geoh5py.data.integer_data import IntegerData
from geoh5py.data.referenced_data import ReferencedData
from geoh5py.objects.block_model import BlockModel
from geoh5py.objects.cell_object import CellObject
from geoh5py.objects.drillhole import Drillhole
from geoh5py.objects.grid2d import Grid2D
from geoh5py.objects.object_base import ObjectBase
from geoh5py.objects.points import Points
from geoh5py.objects.surface import Surface
from geoh5py.shared import FLOAT_NDV
from geoh5py.shared.utils import find_unique_name, xy_rotation_matrix

from .metadata import _read_user_dict, _unique_name
from .registry import _DATASKIP

__all__ = (
    "add_data_to_geoh5",
    "add_data_to_vtk",
    "add_data_to_vtk_grid",
    "add_drillhole_interval_data_to_vtk",
    "add_grid_data_to_geoh5",
    "create_value_map",
    "get_data_type",
    "get_vtk_array_association",
)


DEFAULT_COMPRESSION: Final = 2
"""Default gzip level for written geometry and data; geoh5py's own default is 5."""

_FLOAT_VALIDATION_CHUNK: Final = 262_144
_UNCACHED_READS: ContextVar[bool] = ContextVar("geoh5vista_uncached_reads", default=False)
_FLOAT_OVERRIDES: ContextVar[Mapping[UUID, np.ndarray] | None] = ContextVar(
    "geoh5vista_float_overrides", default=None,
)


@contextmanager
def uncached_data_reads() -> Iterator[None]:
    """Read values without caching them on their geoh5py entities.

    Only for callers that own the workspace and discard its entities. geoh5py
    entities sit in reference cycles, so cached values would otherwise stay in
    memory beside the converted arrays until the next garbage collection.
    """
    token = _UNCACHED_READS.set(True)
    try:
        yield
    finally:
        _UNCACHED_READS.reset(token)


@contextmanager
def _preserved_float_values(values: Mapping[UUID, np.ndarray]) -> Iterator[None]:
    """Temporarily supply selected native float payloads during reconstruction.

    Overrides are scoped to this context and keyed by source data UID, so
    conversion can avoid lower-precision reconstructed caches.
    """
    token = _FLOAT_OVERRIDES.set(values)
    try:
        yield
    finally:
        _FLOAT_OVERRIDES.reset(token)


def _needs_float_preservation(values: object) -> TypeGuard[np.ndarray]:
    return (
        isinstance(values, np.ndarray)
        and values.dtype.kind == "f"
        and values.dtype.itemsize > np.dtype(DataTypeEnum.FLOAT.value).itemsize
    )


def _normalize_float_byteorder(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "f" and not values.dtype.isnative:
        values = values.astype(values.dtype.newbyteorder("="))
        values[values == FLOAT_NDV] = np.nan
    return values


def _data_values(data: Data, *, format_length: bool = True) -> np.ndarray | None:
    """Read values while preserving selected or uncached native float precision.

    An explicit reconstruction override wins first, followed by any existing
    entity cache, which can contain unsaved edits. Owned read-only conversions
    may opt out of populating caches with ``uncached_data_reads``.
    """
    overrides = _FLOAT_OVERRIDES.get()
    if isinstance(data, FloatData) and overrides is not None and data.uid in overrides:
        values = overrides[data.uid]
        return data.format_length(values) if format_length else values
    # An existing cache may hold unsaved in-place edits, so it wins over the file.
    if getattr(data, "_values", None) is not None:
        return data.values
    if isinstance(data, FloatData) and data.on_file:
        values = data.workspace.fetch_values(data)
        if isinstance(values, np.ndarray):
            values = _normalize_float_byteorder(values)
        if _needs_float_preservation(values):
            return data.format_length(values) if format_length else values
        if not format_length and values is not None:
            return data.format_type(values)
        return data.validate_values(values)
    if _UNCACHED_READS.get():
        return data.validate_values(data.workspace.fetch_values(data))
    return data.values


def add_data_to_vtk(
    output: pyvista.DataSet, entity: ObjectBase, *, referenced_labels: bool = False,
) -> pyvista.DataSet:
    """Transfer data from a geoh5py entity to a VTK object.

    Vertex and cell data is added as point or cell arrays. Object data is
    represented by field arrays and provenance. Boolean channels are imported
    as boolean arrays. Referenced codes and their value maps are retained;
    companion text arrays are optional. Native colour channels are imported
    as four-component unsigned 8-bit RGBA arrays. Uncached float64 channels
    retain their stored precision; an existing geoh5py cache takes precedence.

    Parameters
    ----------
    output : pyvista.DataSet
        The VTK data object to update in place.
    entity : geoh5py.objects.object_base.ObjectBase
        The geoh5py entity to source the data from.
    referenced_labels : bool, optional
        Expand referenced codes into companion text arrays. Default is False.

    Returns
    -------
    pyvista.DataSet
        The same VTK data object with added data.

    """

    fields = sorted(
        (child for child in entity.children
         if isinstance(child, (Colour, FloatData, IntegerData))
         and (child.name not in _DATASKIP or child.association.name in ("VERTEX", "CELL"))),
        key=lambda child: (child.name, str(child.uid)),
    )
    reserved = {data.name for data in fields}
    used = (
        set(output.point_data.keys()) | set(output.cell_data.keys())
        | set(output.field_data.keys()) | {"_PYVISTA_USER_DICT"}
    )
    provenance = {}
    object_provenance = {}
    for data in fields:
        values = _data_values(data) if isinstance(data, FloatData) else data.values
        if values is None:
            continue
        association = data.association.name
        if (
            association == "CELL"
            and isinstance(entity, Points)
            and not isinstance(entity, CellObject)
        ):
            raise ValueError(
                f"Points cell-associated channel {data.name!r} cannot be represented: "
                "Points has no cell topology."
            )
        if association == "VERTEX" and isinstance(entity, Grid2D):
            raise ValueError(
                f"Grid2D vertex-associated channel {data.name!r} cannot be represented "
                "as native cell data."
            )
        if association == "OBJECT":
            name = data.name
            if name in used:
                name = _unique_name(used | reserved, name, str(data.uid))
            used.add(name)
            _add_object_to_vtk(output, data, name, values, object_provenance)
            continue
        if association not in ("VERTEX", "CELL"):
            raise ValueError(f"Array {data.name!r} has unsupported association {association!r}.")
        arrays = output.point_data if association == "VERTEX" else output.cell_data
        name = data.name
        if name in used:
            name = _unique_name(used | reserved, name, str(data.uid))
        used.add(name)
        if isinstance(data, Colour):
            arrays[name] = _colour_to_array(values)
        elif isinstance(data, BooleanData):
            arrays[name] = np.asarray(values, dtype=bool)
        elif isinstance(data, ReferencedData):
            arrays[name] = values
            entry = _referenced_entry(data, "point" if association == "VERTEX" else "cell")
            if referenced_labels:
                label_name = f"{name}_names"
                if label_name in used or label_name in reserved:
                    label_name = _unique_name(used | reserved, label_name, str(data.uid))
                arrays[label_name] = _referenced_labels(values, entry["value_map"])
                used.add(label_name)
                entry["labels_array"] = label_name
            provenance[name] = entry
        else:
            arrays[name] = values

    if provenance or object_provenance:
        metadata = output.user_dict.get("geoh5", {})
        if provenance:
            metadata["arrays"] = provenance
        if object_provenance:
            metadata["object_arrays"] = object_provenance
        output.user_dict["geoh5"] = metadata

    return output


def _colour_to_array(values: np.ndarray) -> np.ndarray:
    """Convert geoh5py's structured RGBA values to a VTK-compatible array."""
    return np.column_stack([values[band] for band in ("r", "g", "b", "a")])


def _referenced_entry(data: ReferencedData, association: str) -> dict:
    value_map = data.value_map
    if value_map is None:
        raise ValueError(f"Referenced array {data.name!r} has no value map.")
    mapping = {
        str(int(code)): label.decode("utf-8") if isinstance(label, bytes) else str(label)
        for code, label in value_map.map
    }
    if len(mapping) != len(value_map.map):
        raise ValueError(f"Referenced array {data.name!r} has duplicate map keys.")
    return {
        "uid": str(data.uid), "name": data.name, "association": data.association.name,
        "vtk_association": association, "primitive_type": data.entity_type.primitive_type.name,
        "value_map": mapping,
    }


def _add_object_to_vtk(
    output: pyvista.DataSet, data: Data, name: str, values: np.ndarray, provenance: dict,
) -> None:
    entry = {
        "uid": str(data.uid), "name": data.name, "association": "OBJECT",
        "primitive_type": data.entity_type.primitive_type.name,
    }
    if isinstance(data, Colour):
        values = _colour_to_array(values)
    elif isinstance(data, BooleanData):
        values = np.asarray(values, dtype=bool)
    elif isinstance(data, ReferencedData):
        entry["value_map"] = _referenced_entry(data, "field")["value_map"]
    output.field_data[name] = values
    provenance[name] = entry


def add_drillhole_interval_data_to_vtk(
    output: pyvista.PolyData, entity: Drillhole
) -> pyvista.PolyData:
    """Transfer independent drillhole tables to a supplied line view.

    The line must have sequential two-point cells, increasing measured
    depths, and vertices at every interval boundary within its extent.
    Point observations are transferred only at exact matching depths.
    Overlapping observations in one array raise ``ValueError`` rather
    than overwriting values. Prefer the composite drillhole converter
    for lossless import.

    Parameters
    ----------
    output : pyvista.PolyData
        The VTK line object representing the drillhole trace. It must have
        a point data array named 'depth'.
    entity : geoh5py.objects.drillhole.Drillhole
        The geoh5py drillhole entity containing the interval data.

    Returns
    -------
    pyvista.PolyData
        The input VTK line object, updated with point and cell observations.

    Raises
    ------
    ValueError
        If the trace geometry or depth array is incompatible with the tables,
        or overlapping observations cannot be represented.

    """

    from .drillholes import _merged_hole, drillhole_to_vtk

    converted = _merged_hole(entity, drillhole_to_vtk(entity), output=output.copy(deep=True))
    output.copy_from(converted)
    return output


def add_data_to_vtk_grid(
    output: pyvista.StructuredGrid | pyvista.ImageData,
    entity: BlockModel,
    reverse_axes: tuple[bool, bool, bool] | None = None,
    *,
    referenced_labels: bool = False,
) -> pyvista.DataSet:
    """Transfer data from a geoh5py grid entity to a VTK grid object.

    This function is specialized for grid objects like ``BlockModel``, where
    data needs to be reshaped and transposed to match the VTK cell
    ordering. Uncached float64 channels retain their stored precision; an
    existing geoh5py cache takes precedence.
    Supported cell observations become cell arrays; object observations use
    field arrays with provenance. The supplied grid is updated in place.

    Parameters
    ----------
    output : pyvista.StructuredGrid | pyvista.ImageData
        The VTK grid object to add the data to.
    entity : geoh5py.objects.block_model.BlockModel
        The geoh5py grid entity to source the data from.
    reverse_axes : tuple[bool, bool, bool] | None, optional
        U/V/Z axes whose VTK index order is reversed relative to geoh5.
    referenced_labels : bool, optional
        Add text labels for referenced cell arrays. Default is False.

    Returns
    -------
    pyvista.DataSet
        The VTK grid object with added data.

    """

    fields = sorted(
        (child for child in entity.children
         if isinstance(child, Data)
         and (child.name not in _DATASKIP or child.association.name in ("VERTEX", "CELL"))),
        key=lambda child: (child.name, str(child.uid)),
    )
    reserved = {data.name for data in fields}
    used = set(output.cell_data.keys()) | set(output.field_data.keys()) | {"_PYVISTA_USER_DICT"}
    provenance = {}
    object_provenance = {}
    for data in fields:
        association = data.association.name
        if association == "OBJECT" and not isinstance(data, (Colour, FloatData, IntegerData)):
            continue
        values = _data_values(data)
        if values is None:
            continue
        f = data.name
        if f in used:
            f = _unique_name(used | reserved, f, str(data.uid))
        used.add(f)
        if association == "OBJECT":
            _add_object_to_vtk(output, data, f, values, object_provenance)
            continue
        if association != "CELL":
            raise ValueError(f"Array {data.name!r} has unsupported association {association!r}.")
        if entity.shape is None:
            continue
        n_u, n_v, n_z = entity.shape

        values_3d = values.reshape((n_v, n_u, n_z), order="C").transpose(1, 0, 2)
        if reverse_axes is not None:
            values_3d = np.flip(
                values_3d, axis=tuple(i for i, reverse in enumerate(reverse_axes) if reverse)
            )

        values_vtk = values_3d.flatten(order="F")
        # Free the source array before the next channel is read.
        del values, values_3d

        if isinstance(data, Colour):
            output.cell_data[f] = _colour_to_array(values_vtk)
        elif isinstance(data, BooleanData):
            output.cell_data[f] = np.asarray(values_vtk, dtype=bool)
        elif isinstance(data, ReferencedData):
            output.cell_data[f] = values_vtk
            entry = _referenced_entry(data, "cell")
            if referenced_labels:
                label_name = f"{f}_names"
                if label_name in used or label_name in reserved:
                    raise ValueError(f"Generated label array {label_name!r} collides with data.")
                output.cell_data[label_name] = _referenced_labels(values_vtk, entry["value_map"])
                entry["labels_array"] = label_name
                used.add(label_name)
            provenance[f] = entry
        else:
            output.cell_data[f] = values_vtk

    if provenance or object_provenance:
        metadata = output.user_dict.get("geoh5", {})
        if provenance:
            metadata["arrays"] = provenance
        if object_provenance:
            metadata["object_arrays"] = object_provenance
        output.user_dict["geoh5"] = metadata
    return output


def _referenced_labels(values: np.ndarray, value_map: dict[str, str]) -> np.ndarray:
    """Expand known keys; represent unmapped codes by their numeric text."""
    keys = np.array(sorted(int(key) for key in value_map), dtype=np.int64)
    labels = np.asarray([value_map[str(key)] for key in keys], dtype=str)
    positions = np.searchsorted(keys, values)
    valid = positions < len(keys)
    valid[valid] &= keys[positions[valid]] == values[valid]
    result = values.astype(str)
    width = max(result.dtype.itemsize // 4, labels.dtype.itemsize // 4)
    result = result.astype(f"U{width}")
    result[valid] = labels[positions[valid]]
    if any(not label.isascii() for label in np.unique(result)):
        raise ValueError("Referenced labels contain non-ASCII text unsupported by PyVista/VTK.")
    return result


def _referenced_metadata(data: pyvista.DataSet, *, cell_only: bool = False) -> dict:
    metadata = _read_user_dict(data).get("geoh5")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("geoh5 metadata must be a dictionary.")
    if "drillhole" in metadata:
        return {}
    entries = metadata.get("arrays", {})
    if not isinstance(entries, dict):
        raise TypeError("geoh5.arrays must be a dictionary.")
    labels_seen = set()
    for name, entry in entries.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise TypeError("geoh5.arrays entries must be named dictionaries.")
        association = entry.get("vtk_association")
        if entry.get("primitive_type") != "REFERENCED" or (
            (association, entry.get("association")) not in (("cell", "CELL"), ("point", "VERTEX"))
            or (cell_only and association != "cell")
        ):
            raise ValueError(f"Invalid referenced metadata for {name!r}.")
        if not isinstance(entry.get("name"), str):
            raise TypeError(f"Invalid source name for referenced array {name!r}.")
        arrays = data.point_data if association == "point" else data.cell_data
        value_map = entry.get("value_map")
        _validate_value_map(name, value_map)
        if name not in arrays:
            raise ValueError(f"Referenced {association} array {name!r} is missing.")
        values = np.asarray(arrays[name])
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError(f"Referenced {association} array {name!r} must contain integer codes.")
        if np.any(values < 0) or np.any(values > 2**32 - 1):
            raise ValueError(f"Referenced cell array {name!r} has codes outside uint32 range.")
        label_name = entry.get("labels_array")
        if "labels_array" in entry:
            if (
                not isinstance(label_name, str) or label_name == name
                or label_name in labels_seen or label_name in entries
                or label_name not in arrays
            ):
                raise ValueError(f"Invalid or missing label array for {name!r}.")
            labels_seen.add(label_name)
            labels = np.asarray(arrays[label_name])
            if labels.ndim != 1 or not np.array_equal(
                labels, _referenced_labels(values, value_map)
            ):
                raise ValueError(f"Referenced labels for {name!r} conflict with the codes.")
    return entries


def _validate_value_map(name: str, value_map: object) -> None:
    if not isinstance(value_map, dict) or not value_map:
        raise ValueError(f"Referenced array {name!r} requires a nonempty value map.")
    for key, label in value_map.items():
        if (
            not isinstance(key, str) or not key.isascii() or not key.isdecimal()
            or str(int(key)) != key or int(key) > 2**32 - 1
            or not isinstance(label, str)
        ):
            raise ValueError(f"Invalid value map for referenced array {name!r}.")
    if len({label.lower() for label in value_map.values()}) != len(value_map):
        raise ValueError(f"Referenced array {name!r} has non-unique map labels.")


def _object_metadata(data: pyvista.DataSet) -> dict:
    metadata = _read_user_dict(data).get("geoh5")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("geoh5 metadata must be a dictionary.")
    entries = metadata.get("object_arrays", {})
    if not isinstance(entries, dict):
        raise TypeError("geoh5.object_arrays must be a dictionary.")
    for name, entry in entries.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise TypeError("geoh5.object_arrays entries must be named dictionaries.")
        kind = entry.get("primitive_type")
        if (
            not isinstance(entry.get("name"), str)
            or entry.get("association") != "OBJECT"
            or kind not in ("FLOAT", "INTEGER", "BOOLEAN", "COLOUR", "REFERENCED")
        ):
            raise ValueError(f"Invalid object-array metadata for {name!r}.")
        if name not in data.field_data:
            raise ValueError(f"Object field array {name!r} is missing.")
        values = np.asarray(data.field_data[name])
        if np.iscomplexobj(values):
            raise ValueError(f"Object field array {name!r} contains complex values.")
        if kind == "COLOUR":
            valid = values.ndim == 2 and values.shape[1] == 4 and values.dtype == np.uint8
        elif kind == "FLOAT":
            valid = values.ndim == 1 and values.dtype.kind == "f"
            _validate_float_values(name, values)
        elif kind == "INTEGER":
            valid = values.ndim == 1 and values.dtype.kind in "iu"
            _validate_integer_values(name, values)
        elif kind == "BOOLEAN":
            valid = (
                values.ndim == 1 and values.dtype.kind in "biu"
                and np.all((values == 0) | (values == 1))
            )
        else:
            valid = (
                values.ndim == 1 and values.dtype.kind in "iu"
                and not np.any(values < 0) and not np.any(values > 2**32 - 1)
            )
            _validate_value_map(name, entry.get("value_map"))
        if not valid:
            raise ValueError(f"Object field array {name!r} does not match {kind} metadata.")
    return entries


def _validate_object_arrays_preserved(
    source: pyvista.DataSet, result: pyvista.DataSet, entries: dict,
) -> None:
    if not entries or source is result:
        return
    if _object_metadata(result) != entries:
        raise ValueError("Object-array metadata was lost during VTK conversion.")
    for name in entries:
        if not np.array_equal(
            np.asarray(source.field_data[name]), np.asarray(result.field_data[name]),
            equal_nan=True,
        ):
            raise ValueError(f"Object field array {name!r} changed during VTK conversion.")


def _referenced_grid_metadata(data: pyvista.DataSet) -> dict:
    entries = _referenced_metadata(data, cell_only=True)
    _validate_output_names(data, entries, cell_only=True)
    return entries


def get_vtk_array_association(data: pyvista.DataSet, name: str) -> str | None:
    """Determine if a VTK array should be assigned to 'VERTEX' or 'CELL'
    for writing to geoh5.

    Parameters
    ----------
    data : pyvista.DataSet
        The VTK data object containing the array.
    name : str
        The name of the array.

    Returns
    -------
    str | None
        'VERTEX' for point data, 'CELL' for cell data, or None if absent.
        Point data takes precedence when both contain the name.

    """
    if name in data.point_data:
        return "VERTEX"
    elif name in data.cell_data:
        return "CELL"
    else:
        return None


def create_value_map(data: pyvista.DataSet, name: str) -> dict:
    """Create a mapping dictionary for referenced data values.

    Parameters
    ----------
    data : pyvista.DataSet
        The VTK data object containing the array.
    name : str
        The name of the array.

    Returns
    -------
    dict
        The unique values mapped from integer keys, with 'Unknown' at key 0.

    Raises
    ------
    ValueError
        If text values collide case-insensitively with each other or the
        reserved 'Unknown' label. The exact label 'Unknown' is allowed at key 0.
    """
    _validate_text_values(name, np.asarray(data[name]).ravel())
    return _value_map_from_values(data[name])


def _value_map_from_values(values: np.ndarray) -> dict:
    return _value_map_from_unique(np.unique(values))


def _value_map_from_unique(unique_values: np.ndarray) -> dict:
    # Check if there is already and "Unknown" entry in the unique values;
    # if so, set move it to position 0 and create the values dict from 0
    if "Unknown" in unique_values:
        unique_values = [v for v in unique_values if v != "Unknown"]
        unique_values.insert(0, "Unknown")
        values_dict = {int(n): i for n, i in enumerate(unique_values)}
    else:
        values_dict = {int(n+1): i for n, i in enumerate(unique_values)}
        values_dict[0] = "Unknown"

    return values_dict


def get_data_type(data: pyvista.DataSet, name: str) -> str:
    """Determine the data type for a VTK array when writing to geoh5.

    Parameters
    ----------
    data : pyvista.DataSet
        The VTK data object containing the array.
    name : str
        The name of the array.

    Returns
    -------
    str
        'FLOAT', 'INTEGER', or 'REFERENCED'. Boolean and unrecognized
        types return 'FLOAT' for compatibility.

    """
    array = data[name]
    if np.issubdtype(array.dtype, np.bool_):
        return "FLOAT"
    return _array_data_type(array)


_XYZ_SUFFIXES: Final[tuple[str, ...]] = ("x", "y", "z")


def _is_colour_array(values: np.ndarray, output: ObjectBase | None = None) -> bool:
    """Identify RGB/RGBA arrays exported as native colour rather than components."""
    if not (values.ndim == 2 and values.shape[1] in (3, 4) and values.dtype == np.uint8):
        return False
    return not isinstance(output, Surface)


def _split_components(name: str, values: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Split a multi-component array into named 1D component arrays.

    geoh5 data entries are one value per vertex or cell, so an ``(n, k)``
    array (e.g. ``Normals``) is written as ``k`` entries. Three-component
    arrays use ``_x``, ``_y``, ``_z`` suffixes; others use ``_0`` ... ``_k-1``.
    """
    values = np.asarray(values)
    if values.ndim == 1:
        return [(name, values)]
    values = values.reshape(values.shape[0], -1)
    if values.shape[1] == 1:
        return [(name, values[:, 0])]
    suffixes = _XYZ_SUFFIXES if values.shape[1] == 3 else range(values.shape[1])
    return [(f"{name}_{suffix}", values[:, i]) for i, suffix in enumerate(suffixes)]


def _array_data_type(values: np.ndarray) -> str:
    if np.issubdtype(values.dtype, np.bool_):
        return "INTEGER"
    if np.issubdtype(values.dtype, np.floating):
        return "FLOAT"
    if np.issubdtype(values.dtype, np.integer):
        return "INTEGER"
    if np.issubdtype(values.dtype, np.str_):
        return "REFERENCED"
    return "FLOAT"


def _validate_integer_values(name: str, values: np.ndarray) -> None:
    """Reject integer values that geoh5py would silently truncate to int32."""
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or not values.size:
        return
    if (values.dtype.kind == "i" and values.dtype.itemsize <= 4) or (
        values.dtype.kind == "u" and values.dtype.itemsize <= 2
    ):
        return
    bounds = np.iinfo(np.int32)
    if int(values.min()) < bounds.min or int(values.max()) > bounds.max:
        raise ValueError(f"Integer array {name!r} exceeds the signed 32-bit geoh5 range.")


def _validate_text_values(name: str, values: np.ndarray) -> None:
    if values.dtype.kind != "U":
        return
    for component_name, component in _split_components(name, values):
        labels = np.unique(component)
        normalized = {label.lower() for label in labels}
        if len(normalized) != len(labels) or (
            "unknown" in normalized and "Unknown" not in labels
        ):
            raise ValueError(
                f"Text array {component_name!r} has labels that collide case-insensitively "
                "with each other or the reserved 'Unknown' label."
            )


def _validate_float_values(name: str, values: np.ndarray) -> None:
    """Reject finite float values that would become infinity, zero, or no-data."""
    if values.dtype.kind != "f":
        return
    dtype = np.dtype(DataTypeEnum.FLOAT.value)
    sentinel = np.asarray(FLOAT_NDV, dtype=dtype)
    for start in range(0, values.size, _FLOAT_VALIDATION_CHUNK):
        source = values.flat[start : start + _FLOAT_VALIDATION_CHUNK]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            stored = source.astype(dtype, copy=False)
        finite = np.isfinite(source)
        if np.any(finite & (
            ~np.isfinite(stored) | ((source != 0) & (stored == 0)) | (stored == sentinel)
        )):
            raise ValueError(
                f"Float array {name!r} contains finite values that cannot be stored "
                "without becoming infinity, zero, or the geoh5 no-data sentinel."
            )


def _validate_complex_arrays(data: pyvista.DataSet, *, cell_only: bool = False) -> None:
    associations = (data.cell_data,) if cell_only else (data.point_data, data.cell_data)
    for arrays in associations:
        for name in arrays:
            if np.iscomplexobj(arrays[name]):
                raise ValueError(
                    f"Array {name!r} contains complex values, which cannot be exported "
                    "without losing the imaginary component."
                )


def _validate_export_arrays(
    data: pyvista.DataSet, referenced: dict, *, cell_only: bool = False,
) -> None:
    """Validate observations after referenced and object metadata preflight."""
    _validate_complex_arrays(data, cell_only=cell_only)
    associations = (("cell", data.cell_data),)
    if not cell_only:
        associations = (("point", data.point_data), *associations)
    labels = {
        (entry["vtk_association"], entry["labels_array"])
        for entry in referenced.values() if "labels_array" in entry
    }
    for association, arrays in associations:
        for name in arrays:
            entry = referenced.get(name)
            if (association, name) in labels or (
                entry is not None and entry["vtk_association"] == association
            ):
                continue
            values = np.asarray(arrays[name])
            _validate_integer_values(name, values)
            _validate_float_values(name, values)
            _validate_text_values(name, values)


def _add_array_to_geoh5(
    output: ObjectBase, name: str, values: np.ndarray, association: str, compression: int,
) -> None:
    """Add one VTK array to a geoh5 entity, handling colour and multi-component arrays."""
    values = np.asarray(values)
    if _is_colour_array(values, output):
        output.add_data(
            {name: {"type": "COLOUR", "association": association, "values": values}},
            compression=compression,
        )
        return

    for component_name, component in _split_components(name, values):
        data_type = _array_data_type(component)
        if np.issubdtype(component.dtype, np.bool_):
            component = component.astype(np.int32)
        if data_type == "REFERENCED":
            unique_values = np.unique(component)
            data_dict = _value_map_from_unique(unique_values)
            data_dict_inverted = {v: k for k, v in data_dict.items()}
            codes = np.array([data_dict_inverted[value] for value in unique_values], dtype=int)
            ref_data = codes[np.searchsorted(unique_values, component)]
            output.add_data(
                {component_name: {
                    "type": "REFERENCED",
                    "association": association,
                    "values": ref_data,
                    "value_map": data_dict,
                }},
                compression=compression,
            )
        else:
            output.add_data(
                {component_name: {
                    "type": data_type,
                    "association": association,
                    "values": component,
                }},
                compression=compression,
            )


def _validate_points_cell_data(data: pyvista.DataSet) -> None:
    if data.cell_data:
        raise ValueError(
            "Points cannot preserve cell data; explicitly convert cell arrays to point data "
            "before export if that mapping is intended."
        )


def _validate_grid2d_point_data(data: pyvista.DataSet) -> None:
    if data.point_data:
        raise ValueError(
            "Grid2D cannot store point data; convert point arrays to cell data before export."
        )


def _validate_blockmodel_point_data(data: pyvista.DataSet) -> None:
    if data.point_data:
        raise ValueError(
            "BlockModel cannot store point data; convert point arrays to cell data before export."
        )


def add_data_to_geoh5(
    output: ObjectBase, data: pyvista.DataSet, *, compression: int = DEFAULT_COMPRESSION,
    _referenced: dict | None = None,
) -> ObjectBase:
    """Add data from a VTK object to a geoh5py entity.

    Modifies the geoh5py entity in place by adding point and cell data
    arrays and provenance-marked object field arrays. Multi-component arrays (e.g. ``Normals``)
    are split into one geoh5 data entry per component, and unsigned 8-bit
    RGB/RGBA arrays are written as geoh5 colour data except on Surface,
    where components are written separately. For BlockModel use
    ``add_grid_data_to_geoh5`` instead to preserve cell ordering.

    Parameters
    ----------
    output : geoh5py.objects.object_base.ObjectBase
        The geoh5py entity to add the data to.
    data : pyvista.DataSet
        The VTK data object to source the data from.
    compression : int, optional
        Gzip compression level passed to geoh5py when creating data; default is 2.

    Returns
    -------
    geoh5py.objects.object_base.ObjectBase
        The same entity, updated in place.

    Raises
    ------
    ValueError
        If an ordinary integer array contains values outside the signed
        32-bit geoh5 range, finite float values cannot be stored safely,
        complex values are present, text labels collide case-insensitively,
        output channel names collide, Points output has cell data, or
        Grid2D output has point data.
        Referenced codes use their separate unsigned range.
    TypeError
        If the output is a BlockModel.

    """
    if isinstance(output, BlockModel):
        raise TypeError("Use add_grid_data_to_geoh5 for BlockModel cell ordering.")
    if isinstance(output, Grid2D):
        _validate_grid2d_point_data(data)
    if isinstance(output, Points) and not isinstance(output, CellObject):
        _validate_points_cell_data(data)
    if _referenced is None:
        referenced = _ordinary_referenced_metadata(data, surface=isinstance(output, Surface))
        _validate_export_arrays(data, referenced)
    else:
        referenced = _referenced
    object_arrays = _object_metadata(data)
    _validate_existing_output_names(
        output, data, referenced, object_arrays, surface=isinstance(output, Surface),
    )
    labels = {
        (entry["vtk_association"], entry["labels_array"])
        for entry in referenced.values() if "labels_array" in entry
    }
    for association, arrays in (("VERTEX", data.point_data), ("CELL", data.cell_data)):
        vtk_association = "point" if association == "VERTEX" else "cell"
        for name in arrays:
            if (vtk_association, name) in labels:
                continue
            entry = referenced.get(name)
            if entry is not None and entry["vtk_association"] == vtk_association:
                output.add_data(
                    {entry["name"]: {
                        "type": "REFERENCED", "association": association,
                        "values": np.asarray(arrays[name]),
                        "value_map": {int(k): v for k, v in entry["value_map"].items()},
                    }},
                    compression=compression,
                )
                continue
            _add_array_to_geoh5(output, name, arrays[name], association, compression)

    _add_object_to_geoh5(output, data, object_arrays, compression)
    return output


def _add_object_to_geoh5(
    output: ObjectBase, data: pyvista.DataSet, object_arrays: dict, compression: int,
) -> None:
    for name, entry in object_arrays.items():
        values = np.asarray(data.field_data[name])
        if entry["primitive_type"] == "BOOLEAN":
            values = values.astype(bool)
        attributes = {
            "type": entry["primitive_type"], "association": "OBJECT", "values": values,
        }
        if entry["primitive_type"] == "REFERENCED":
            attributes["value_map"] = {int(k): v for k, v in entry["value_map"].items()}
        output.add_data({entry["name"]: attributes}, compression=compression)


def _ordinary_referenced_metadata(data: pyvista.DataSet, *, surface: bool = False) -> dict:
    """Validate referenced entries and all native output names before writing."""
    entries = _referenced_metadata(data)
    _validate_output_names(data, entries, surface=surface)
    return entries


def _output_array_names(
    data: pyvista.DataSet, entries: dict, object_arrays: dict, *,
    cell_only: bool = False, surface: bool = False,
) -> Iterator[tuple[str, bool, str]]:
    labels = {
        (entry["vtk_association"], entry["labels_array"])
        for entry in entries.values() if "labels_array" in entry
    }
    associations = (("cell", data.cell_data),)
    if not cell_only:
        associations = (("point", data.point_data), *associations)
    for association, arrays in associations:
        for name in arrays:
            if (association, name) in labels:
                continue
            entry = entries.get(name)
            is_ref = entry is not None and entry["vtk_association"] == association
            values = np.asarray(arrays[name])
            if is_ref:
                output_names = [name if cell_only else entry["name"]]
            elif not surface and _is_colour_array(values):
                output_names = [name]
            else:
                output_names = [component for component, _ in _split_components(name, values)]
            for output_name in output_names:
                yield output_name, is_ref, association
    for entry in object_arrays.values():
        yield entry["name"], entry["primitive_type"] == "REFERENCED", "object"


def _validate_output_names(
    data: pyvista.DataSet, entries: dict, *, cell_only: bool = False, surface: bool = False,
) -> None:
    exact_names: set[tuple[str, str]] = set()
    referenced_names: set[str] = set()
    folded_names: set[str] = set()
    names = list(_output_array_names(
        data, entries, _object_metadata(data), cell_only=cell_only, surface=surface,
    ))
    requested_names = {name for name, _, _ in names}
    written_names: set[str] = set()
    for name, is_ref, association in names:
        folded = name.casefold()
        if (association, name) in exact_names or folded in referenced_names or (
            is_ref and folded in folded_names
        ):
            raise ValueError(f"Output name {name!r} collides with data.")
        if name in written_names:
            generated_name = find_unique_name(name, list(written_names))
            if generated_name in requested_names:
                raise ValueError(f"Output name {generated_name!r} collides with renamed data.")
            written_names.add(generated_name)
        else:
            written_names.add(name)
        exact_names.add((association, name))
        folded_names.add(folded)
        if is_ref:
            referenced_names.add(folded)


def _validate_existing_output_names(
    output: ObjectBase, data: pyvista.DataSet, entries: dict, object_arrays: dict, *,
    cell_only: bool = False, surface: bool = False,
) -> None:
    existing = {child.name for child in output.children if isinstance(child, Data)}
    for name, _, _ in _output_array_names(
        data, entries, object_arrays, cell_only=cell_only, surface=surface,
    ):
        if name in existing:
            raise ValueError(f"Output name {name!r} already exists.")


def _blockmodel_geometry_tolerance(coordinate_scale: float, local_scale: float) -> float:
    """Allow coordinate rounding and small relative lattice errors."""
    return max(4 * np.spacing(coordinate_scale), 1e-10 * local_scale)


def _blockmodel_axis_flips(
    output: BlockModel, data: pyvista.DataSet, *, validated_geometry: bool = False,
) -> tuple[bool, bool, bool]:
    """Validate matching grid geometry and find reversed native index axes."""
    if not isinstance(data, (pyvista.ImageData, pyvista.StructuredGrid)):
        raise TypeError("BlockModel data requires ImageData or StructuredGrid geometry.")
    dimensions = tuple(int(size) + 1 for size in output.shape)
    if any(size < 2 for size in dimensions) or tuple(data.dimensions) != dimensions:
        raise ValueError("BlockModel and VTK grid dimensions must match.")
    delimiters = tuple(
        np.asarray(values, dtype=np.float64)
        for values in (
            output.u_cell_delimiters, output.v_cell_delimiters, output.z_cell_delimiters,
        )
    )
    if any(
        not np.isfinite(axis).all()
        or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))
        for axis in delimiters
    ):
        raise ValueError("BlockModel delimiters must be finite and strictly monotonic.")
    origin = np.asarray(output.origin.tolist(), dtype=np.float64)
    rotation = xy_rotation_matrix(np.deg2rad(output.rotation))
    first = np.asarray(data.GetPoint(0), dtype=np.float64)
    if (
        not np.isfinite(origin).all()
        or not np.isfinite(rotation).all()
        or not np.isfinite(first).all()
    ):
        raise ValueError("BlockModel and VTK grid geometry must be finite.")
    scale = max(1.0, *(float(np.max(np.abs(axis - axis[0]))) for axis in delimiters))
    coordinate_scale = max(1.0, float(np.max(np.abs(origin))), float(np.max(np.abs(first))))
    tolerance = max(
        4 * np.spacing(coordinate_scale + scale),
        16 * np.finfo(np.float64).eps * scale,
    )
    candidates = []
    for flipped in product((False, True), repeat=3):
        corner = np.array([
            axis[-1 if reverse else 0] for axis, reverse in zip(delimiters, flipped)
        ])
        if np.allclose(first, origin + rotation @ corner, rtol=0, atol=tolerance):
            candidates.append(flipped)
    if len(candidates) != 1:
        raise ValueError("BlockModel and VTK grid origins do not define a unique alignment.")
    flips = candidates[0]
    ordered = tuple(axis[::-1] if reverse else axis for axis, reverse in zip(delimiters, flips))

    def expected(indices: np.ndarray) -> np.ndarray:
        i = indices % dimensions[0]
        j = (indices // dimensions[0]) % dimensions[1]
        k = indices // (dimensions[0] * dimensions[1])
        local = np.column_stack((ordered[0][i], ordered[1][j], ordered[2][k]))
        return local @ rotation.T + origin

    if isinstance(data, pyvista.ImageData):
        strides = (1, dimensions[0], dimensions[0] * dimensions[1])
        for axis, stride in enumerate(strides):
            ids = np.arange(dimensions[axis], dtype=np.int64) * stride
            step = data.direction_matrix[:, axis] * data.spacing[axis]
            actual = first + np.arange(dimensions[axis])[:, None] * step
            if not np.allclose(actual, expected(ids), rtol=0, atol=tolerance):
                raise ValueError("BlockModel and VTK grid geometry do not match.")
    else:
        if validated_geometry:
            # A local U/V tolerance can expand by sqrt(2) after horizontal rotation.
            tolerance = max(
                tolerance,
                np.sqrt(2.0) * _blockmodel_geometry_tolerance(coordinate_scale + scale, scale),
            )
        points = np.asarray(data.points)
        for start in range(0, len(points), _FLOAT_VALIDATION_CHUNK):
            stop = min(start + _FLOAT_VALIDATION_CHUNK, len(points))
            if not np.allclose(
                points[start:stop], expected(np.arange(start, stop, dtype=np.int64)),
                rtol=0, atol=tolerance,
            ):
                raise ValueError("BlockModel and VTK grid geometry do not match.")
    return flips


def add_grid_data_to_geoh5(
    output: BlockModel, data: pyvista.DataSet, *, compression: int = DEFAULT_COMPRESSION,
    _referenced: dict | None = None, _validated_geometry: bool = False,
) -> BlockModel:
    """Add data from a VTK object to a geoh5py entity.

    Modifies the geoh5py entity in place by adding data arrays from the
    VTK object, excluding certain metadata arrays. Grid geometry must match
    the target; reversed input axes are reordered to the target's native order.

    Parameters
    ----------
    output : geoh5py.objects.block_model.BlockModel
        The block model to add the data to.
    data : pyvista.ImageData | pyvista.StructuredGrid
        A grid matching the block model geometry.
    compression : int, optional
        Gzip compression level passed to geoh5py when creating data; default is 2.

    Returns
    -------
    geoh5py.objects.block_model.BlockModel
        The same block model, updated in place.

    Raises
    ------
    ValueError
        If an ordinary integer cell array contains values outside the signed
        32-bit geoh5 range, finite float values cannot be stored safely, complex
        values are present, text labels or output channel names collide, or
        point data is present. Mismatched grid geometry is also rejected.
        Referenced codes use their separate unsigned range.
    TypeError
        If the input is not ImageData or StructuredGrid.

    """
    _validate_blockmodel_point_data(data)
    n_u, n_v, n_z = output.shape
    flipped = _blockmodel_axis_flips(output, data, validated_geometry=_validated_geometry)
    reversed_axes = tuple(axis for axis, reverse in enumerate(flipped) if reverse)
    if _referenced is None:
        referenced = _referenced_grid_metadata(data)
        _validate_export_arrays(data, referenced, cell_only=True)
    else:
        referenced = _referenced
    object_arrays = _object_metadata(data)
    _validate_existing_output_names(output, data, referenced, object_arrays, cell_only=True)
    derived_labels = {
        entry["labels_array"] for entry in referenced.values() if "labels_array" in entry
    }
    for name in data.cell_data:
        if name in derived_labels:
            continue
        values = np.asarray(data.cell_data[name])
        if name not in referenced and _is_colour_array(values, output):
            # Reorder rows from VTK's F-order to geoh5py grid cell ordering (C-order)
            order = np.arange(values.shape[0]).reshape((n_u, n_v, n_z), order="F")
            order = np.flip(order, axis=reversed_axes)
            order = order.transpose(1, 0, 2).flatten(order="C")
            _add_array_to_geoh5(output, name, values[order], "CELL", compression)
            continue
        components = [(name, values)] if name in referenced else _split_components(name, values)
        for component_name, component in components:
            # Order data values to match the geoh5py grid cell ordering (C-order) from VTK's F-order
            values_vtk = component.reshape((n_u, n_v, n_z), order="F")
            values_vtk = np.flip(values_vtk, axis=reversed_axes)
            values_geoh5 = values_vtk.transpose(1, 0, 2).flatten(order="C")
            if name in referenced:
                output.add_data(
                    {name: {
                        "type": "REFERENCED",
                        "association": "CELL",
                        "values": values_geoh5,
                        "value_map": {int(k): v for k, v in referenced[name]["value_map"].items()},
                    }},
                    compression=compression,
                )
            else:
                _add_array_to_geoh5(output, component_name, values_geoh5, "CELL", compression)

    _add_object_to_geoh5(output, data, object_arrays, compression)
    return output
