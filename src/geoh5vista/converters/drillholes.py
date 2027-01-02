"""Drillhole geometry and independent sampling-table representations.

Composite blocks retain individual holes and tables. Merged lines are
visualization derivatives and can only represent compatible observations.
See the conversion reference for the component and metadata layout.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, overload
from uuid import UUID

import h5py
import numpy as np
import pyvista
from geoh5py.data import BooleanData, Data, ReferencedData
from geoh5py.data.float_data import FloatData
from geoh5py.groups.drillhole import DrillholeGroup
from geoh5py.objects.drillhole import Drillhole
from geoh5py.shared.concatenation.drillhole import ConcatenatedDrillhole

from ..io._hdf5 import project_group
from ..io._visibility import _concatenated_records, entity_visibility, visibility_cache
from .arrays import _data_values
from .metadata import _unique_name, add_entity_metadata

__all__ = (
    "drillhole_to_vtk",
    "drillholes_to_vtk",
)

@dataclass
class _Field:
    source: Data
    values: np.ndarray | None


@dataclass
class _Table:
    name: str
    uid: str | None
    kind: Literal["points", "intervals"]
    locations: np.ndarray
    data: list[_Field]
    source_rows: np.ndarray


def _table_values(data: Data, *, modern: bool, length: int | None = None):
    """Read float table values without geoh5py caching rounded coordinates."""
    if not isinstance(data, FloatData):
        if modern and getattr(data, "_values", None) is None:
            group = data.property_group
            coordinate = (group.depth_ or group.from_) if group is not None else None
            if coordinate is not None and getattr(coordinate, "_values", None) is None:
                # Length validation may otherwise leave a rounded coordinate cache behind.
                try:
                    return data.values
                finally:
                    coordinate._values = None
        return data.values
    cached = getattr(data, "_values", None) is not None
    values = _data_values(data, format_length=not modern)
    if modern and not cached and values is not None and length is not None:
        values = np.ravel(values)
        if len(values) < length:
            values = np.pad(values, (0, length - len(values)), constant_values=np.nan)
        elif len(values) > length and data.association.name != "OBJECT":
            logging.getLogger(__name__).warning(
                "Input 'values' of shape (%s,) expected. Array of shape %s provided for data %s.",
                length, values.shape, data.name,
            )
            values = values[:length]
    return values


def _normalize_table(
    hole: Drillhole,
    name: str,
    uid: str | None,
    kind: Literal["points", "intervals"],
    locations: np.ndarray,
    fields: list[Data],
) -> _Table:
    """Normalize table rows while retaining their original source indices.

    Non-finite legacy depth rows can represent padding for interval vertices.
    Data values must still align with the original coordinate rows before
    filtering; non-finite modern coordinates and legacy interval bounds fail.
    """
    locations = np.asarray(locations, dtype=float)
    if kind == "points":
        if locations.ndim != 1:
            raise ValueError(f"Depth table {name!r} must have one-dimensional depths.")
        valid = np.isfinite(locations)
    else:
        if locations.ndim != 2 or locations.shape[1] != 2:
            raise ValueError(f"Interval table {name!r} must have shape (n, 2).")
        valid = np.isfinite(locations).all(axis=1)
    legacy = not isinstance(hole, ConcatenatedDrillhole)
    # Legacy depth arrays include padding for vertices that belong to intervals.
    if not valid.all() and (not legacy or kind == "intervals" or np.isinf(locations).any()):
        raise ValueError(f"Non-finite depths in sampling table {name!r}.")
    rows = np.flatnonzero(valid)
    normalized = []
    for data in fields:
        values = _table_values(data, modern=not legacy, length=len(locations))
        if values is not None:
            values = np.asarray(values)
            if values.ndim != 1 or len(values) > len(locations):
                raise ValueError(f"Data {data.name!r} does not match table {name!r}.")
            if legacy:
                values = np.asarray(
                    data.format_length(values)
                    if isinstance(data, FloatData)
                    else data.validate_values(values)
                )
            if len(values) != len(locations):
                raise ValueError(f"Data {data.name!r} does not match table {name!r}.")
            values = values[rows]
        normalized.append(_Field(data, values))
    return _Table(name, uid, kind, locations[rows], normalized, rows)


def _tables(hole: Drillhole) -> list[_Table]:
    tables = []
    if isinstance(hole, ConcatenatedDrillhole):
        sampled_uids = set()
        for group in hole.property_groups or []:
            if group.property_group_type not in ("Depth table", "Interval table"):
                continue
            sampled_uids.update(group.properties or [])
            coordinates = [group.depth_, group.from_, group.to_]
            depth, start, stop = coordinates
            if depth is not None:
                locations = _table_values(depth, modern=True)
            elif start is not None and stop is not None:
                starts = _table_values(start, modern=True)
                stops = _table_values(
                    stop, modern=True, length=len(starts) if starts is not None else None,
                )
                locations = (
                    np.c_[starts, stops] if starts is not None and stops is not None else None
                )
            else:
                locations = None
            if locations is None:
                raise ValueError(f"Sampling table {group.name!r} has no depth coordinates.")
            coordinate_uids = {d.uid for d in coordinates if d is not None}
            fields = [
                hole.get_data(uid)[0]
                for uid in group.properties or []
                if uid not in coordinate_uids
            ]
            tables.append(
                _normalize_table(
                    hole,
                    group.name,
                    str(group.uid),
                    "points" if group.property_group_type == "Depth table" else "intervals",
                    np.asarray(locations),
                    fields,
                )
            )
        for child in hole.children:
            if (
                isinstance(child, Data)
                and child.association.name != "OBJECT"
                and child.uid not in sampled_uids
            ):
                raise ValueError(f"Data {child.name!r} has no depth or interval sampling table.")
    else:
        fields = [child for child in hole.children if isinstance(child, Data)]
        if hole.from_ is not None and hole.to_ is not None:
            tables.append(
                _normalize_table(
                    hole,
                    "intervals",
                    None,
                    "intervals",
                    np.c_[
                        _table_values(hole.from_, modern=False),
                        _table_values(hole.to_, modern=False),
                    ],
                    [
                        d
                        for d in fields
                        if d.association.name == "CELL"
                        and d.uid not in (hole.from_.uid, hole.to_.uid)
                    ],
                )
            )
        if hole.depths is not None:
            tables.append(
                _normalize_table(
                    hole,
                    "depths",
                    None,
                    "points",
                    np.asarray(_table_values(hole.depths, modern=False)),
                    [
                        d
                        for d in fields
                        if d.association.name == "VERTEX" and d.uid != hole.depths.uid
                    ],
                )
            )
    return tables


def _end_of_hole(hole: Drillhole) -> float | None:
    """Read the stored extent without geoh5py's survey-setter normalization."""
    if not hole.on_file:
        return hole.end_of_hole
    if isinstance(hole, ConcatenatedDrillhole):
        metadata = hole.concatenator.concatenated_attributes
        records = metadata["Attributes"] if metadata is not None else []
        try:
            matches = _concatenated_records(records, hole.uid)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"Drillhole {hole.uid}: malformed attribute record.") from error
        if len(matches) != 1:
            raise ValueError(f"Drillhole {hole.uid}: expected one attribute record.")
        return matches[0].get("End of hole")

    project = project_group(hole.workspace.geoh5)
    group = project.get(f"Objects/{{{hole.uid}}}")
    if not isinstance(group, h5py.Group):
        raise ValueError(f"Drillhole {hole.uid}: missing stored object group.")  # noqa: TRY004
    try:
        uid = UUID(str(group.attrs["ID"]).strip("{}"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Drillhole {hole.uid}: malformed stored object UID.") from error
    if uid != hole.uid:
        raise ValueError(f"Drillhole {hole.uid}: stored object UID differs.")
    return group.attrs.get("End of hole")


def _sample_depths(
    hole: Drillhole,
    intervals: dict,
    start: float,
    end: float,
    tolerance: float,
    extra=(),
) -> np.ndarray:
    if start == end:
        return np.array([start])
    stations = intervals["depths"]
    # Stations are sorted, so only those inside the range need to be extracted.
    first = np.searchsorted(stations, start, side="right")
    last = np.searchsorted(stations, end, side="left")
    breaks = np.concatenate(([start], stations[first:last], [end]))
    if len(extra):
        breaks = np.unique(np.concatenate((breaks, extra)))
        breaks = breaks[(breaks >= start) & (breaks <= end)]
    samples = []
    for left, right in pairwise(breaks):
        index = np.searchsorted(stations, left, side="right") - 1
        radius = abs(intervals["rad"][index])
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f"Invalid desurvey radius for drillhole {hole.name!r}.")
        # Circular-arc sagitta is bounded by arc_length**2 / (8 * radius).
        step = min(5.0, np.sqrt(8.0 * radius * tolerance))
        count = int(np.ceil((right - left) / step))
        samples.append(np.linspace(left, right, count + 1)[:-1])
    samples.append([end])
    return np.concatenate(samples)


def _geometry(hole: Drillhole, intervals: dict, depths: np.ndarray) -> np.ndarray:
    points = hole.depths_to_xyz(intervals, depths)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite desurvey coordinates for drillhole {hole.name!r}.")
    return points


def _component(mesh, hole: Drillhole, role: str):
    add_entity_metadata(mesh, hole)
    metadata = mesh.user_dict["geoh5"]
    metadata["drillhole"] = {"role": role, "hole_uid": str(hole.uid)}
    mesh.user_dict["geoh5"] = metadata
    return mesh


def _text_values(values: np.ndarray, name: str) -> np.ndarray:
    if not all(isinstance(value, (str, bytes)) for value in values.flat):
        raise TypeError(f"Non-text object values in drillhole data {name!r}.")
    result = np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else value for value in values.flat],
        dtype=str,
    ).reshape(values.shape)
    if not all(value.isascii() for value in result.flat):
        raise ValueError(
            f"Non-ASCII text in drillhole data {name!r} is not supported by PyVista/VTK."
        )
    return result


def _add_arrays(mesh, fields: list[_Field], rows: np.ndarray, association: str):
    arrays = (
        mesh.point_data
        if association == "point"
        else mesh.cell_data
        if association == "cell"
        else mesh.field_data
    )
    metadata = mesh.user_dict["geoh5"]
    provenance = metadata.get("arrays", {})
    for field in fields:
        data, values = field.source, field.values
        if values is None:
            warnings.warn(f"Data {data.name!r} has no values; omitted.", stacklevel=3)
            continue
        if values.dtype.kind not in "biufUSO":
            raise TypeError(f"Unsupported drillhole data type for {data.name!r}: {values.dtype}.")
        if values.dtype.kind in "OUS":
            values = _text_values(values, data.name)
        name = _unique_name(arrays, data.name, str(data.uid))
        arrays[name] = values[rows]
        valid = np.ones(len(rows), dtype=bool)
        no_data = data.nan_value
        if not isinstance(data, BooleanData):
            if values.dtype.kind == "f":
                valid = np.isfinite(values[rows])
            elif no_data is not None:
                valid = values[rows] != no_data
        validity_name = _unique_name(arrays, f"{name}__valid", str(data.uid))
        arrays[validity_name] = valid
        entry = {
            "uid": str(data.uid),
            "name": data.name,
            "association": data.association.name,
            "vtk_association": association,
            "primitive_type": data.entity_type.primitive_type.name,
            "validity_array": validity_name,
        }
        if not isinstance(data, BooleanData):
            entry["no_data_value"] = (
                None
                if isinstance(no_data, float) and not np.isfinite(no_data)
                else no_data.item()
                if isinstance(no_data, np.generic)
                else no_data
            )
        if isinstance(data, ReferencedData) and data.value_map is not None:
            labels = _unique_name(arrays, f"{name}_names", str(data.uid))
            arrays[labels] = _text_values(data.value_map.map_values(values[rows]), data.name)
            entry["labels_array"] = labels
            entry["value_map"] = {
                str(int(code)): label.decode("utf-8") if isinstance(label, bytes) else str(label)
                for code, label in zip(
                    data.value_map.map["Key"],
                    data.value_map.map_values(data.value_map.map["Key"]),
                )
            }
        provenance[name] = entry
    metadata["arrays"] = provenance
    mesh.user_dict["geoh5"] = metadata


def _table_mesh(
    hole: Drillhole, table: _Table, tolerance: float, end: float, intervals: dict
):
    locations = table.locations
    rows = np.arange(len(locations))
    if (locations < 0).any() or (locations > end).any():
        raise ValueError(f"Sampling table {table.name!r} extends outside the drillhole.")
    omitted_intervals = []
    if table.kind == "intervals":
        malformed = locations[:, 1] <= locations[:, 0]
        omitted_intervals = [
            {"source_row": int(row), "from": float(start), "to": float(stop)}
            for row, (start, stop) in zip(table.source_rows[malformed], locations[malformed])
        ]
        if omitted_intervals:
            warnings.warn(
                f"Drillhole {hole.name!r}, interval table {table.name!r}: "
                f"omitting {len(omitted_intervals)} rows with from >= to "
                f"(zero-based source rows {table.source_rows[malformed].tolist()}). "
                "Original bounds are recorded in drillhole.omitted_intervals metadata.",
                UserWarning,
                stacklevel=3,
            )
            rows = rows[~malformed]
            locations = locations[~malformed]
    if table.kind == "points":
        mesh = pyvista.PolyData(_geometry(hole, intervals, locations))
        mesh.point_data["depth"] = locations
        mesh.point_data["source_row"] = table.source_rows[rows]
        association = "point"
    else:
        samples, cells = [], []
        offset = 0
        for start, stop in locations:
            sample = _sample_depths(hole, intervals, start, stop, tolerance)
            samples.append(sample)
            cells.extend([len(sample), *range(offset, offset + len(sample))])
            offset += len(sample)
        depths = np.concatenate(samples) if samples else np.array([])
        mesh = pyvista.PolyData(
            # One desurvey call for the whole table is much cheaper than one per interval.
            _geometry(hole, intervals, depths) if samples else np.empty((0, 3)),
            lines=np.asarray(cells, dtype=np.int64),
        )
        mesh.point_data["depth"] = depths
        mesh.cell_data["from"] = locations[:, 0]
        mesh.cell_data["to"] = locations[:, 1]
        mesh.cell_data["source_row"] = table.source_rows[rows]
        association = "cell"
    _component(mesh, hole, table.kind)
    metadata = mesh.user_dict["geoh5"]
    metadata["drillhole"].update(table_name=table.name, table_uid=table.uid)
    if omitted_intervals:
        metadata["drillhole"]["omitted_intervals"] = omitted_intervals
    mesh.user_dict["geoh5"] = metadata
    _add_arrays(mesh, table.data, rows, association)
    return mesh


@overload
def drillhole_to_vtk(
    hole: Drillhole,
    *,
    curve_tolerance: float = 0.01,
    representation: Literal["composite"] = "composite",
) -> pyvista.MultiBlock: ...


@overload
def drillhole_to_vtk(
    hole: Drillhole,
    *,
    curve_tolerance: float = 0.01,
    representation: Literal["merged"],
) -> pyvista.PolyData: ...


@overload
def drillhole_to_vtk(
    hole: Drillhole,
    *,
    curve_tolerance: float = 0.01,
    representation: Literal["composite", "merged"],
) -> pyvista.MultiBlock | pyvista.PolyData: ...


def drillhole_to_vtk(
    hole: Drillhole,
    *,
    curve_tolerance: float = 0.01,
    representation: Literal["composite", "merged"] = "composite",
) -> pyvista.MultiBlock | pyvista.PolyData:
    """Convert one modern or legacy hole, preserving independent sampling tables.

    ``curve_tolerance`` bounds circular-arc chord error in workspace distance
    units. Measured-depth steps are also limited to 5 units. Missing surveys
    use geoh5py's vertical default with a warning and explicit provenance.
    Without a known extent, a collar-only hole is retained without inventing
    a path. Persisted end-of-hole attributes are used even if geoh5py loads a
    shorter last-survey depth; the source entity is not modified. Sampling
    beyond an explicit end of hole is rejected.
    Reversed and zero-length intervals are omitted with a warning, retaining
    original row IDs and recording omitted bounds in the table metadata.
    ``representation="merged"`` requests a common-line visualization instead
    of the default composite and rejects overlapping valid observations.
    Uncached float64 observations and sampling coordinates retain their
    stored precision; existing geoh5py value caches take precedence.

    Parameters
    ----------
    hole : geoh5py.objects.drillhole.Drillhole
        Modern or legacy drillhole to convert.
    curve_tolerance : float, optional
        Finite positive chord-error limit in workspace units; default is 0.01.
    representation : {"composite", "merged"}, optional
        Return independent components by default, or a merged line view.

    Returns
    -------
    pyvista.MultiBlock or pyvista.PolyData
        A composite for ``"composite"`` or a line view for ``"merged"``.

    Raises
    ------
    TypeError
        If the input is not a drillhole.
    ValueError
        If the representation, tolerance, geometry, sampling tables, or
        requested merged representation is invalid.
    """
    if not isinstance(hole, Drillhole):
        raise TypeError("Expected a geoh5py Drillhole.")
    if representation not in ("composite", "merged"):
        raise ValueError("representation must be 'composite' or 'merged'.")
    if not np.isfinite(curve_tolerance) or curve_tolerance <= 0:
        raise ValueError("curve_tolerance must be finite and positive.")
    collar = np.asarray(hole.collar.tolist(), dtype=float).reshape((-1, 3))
    if collar.shape != (1, 3) or not np.isfinite(collar).all():
        raise ValueError(f"Invalid collar for drillhole {hole.name!r}.")
    tables = _tables(hole)
    surveys = hole.surveys
    inferred_survey = hole._surveys is None
    if isinstance(hole, ConcatenatedDrillhole) and hole.on_file:
        inferred_survey = hole.concatenator.fetch_values(hole, "surveys") is None
    if (
        surveys.ndim != 2
        or surveys.shape[1] != 3
        or not np.isfinite(surveys).all()
        or (surveys[:, 0] < 0).any()
        or (np.diff(surveys[:, 0]) <= 0).any()
    ):
        raise ValueError(f"Invalid surveys for drillhole {hole.name!r}.")
    finite_depths = [surveys[:, 0]]
    for table in tables:
        values = np.asarray(table.locations, dtype=float).ravel()
        finite_depths.append(values[np.isfinite(values)])
    stored_end = _end_of_hole(hole)
    end = stored_end
    # geoh5py may normalize an unspecified extent to zero during creation.
    if end is None or end == 0:
        end = float(np.concatenate(finite_depths).max(initial=0))
        extent_source = "sampling_and_surveys"
    else:
        end = float(end)
        extent_source = "end_of_hole"
    if not np.isfinite(end) or end < 0:
        raise ValueError(f"Invalid end of hole for drillhole {hole.name!r}.")
    intervals = hole.compute_intervals(surveys, collar[0], end)
    result = pyvista.MultiBlock()
    add_entity_metadata(result, hole)
    metadata = result.user_dict["geoh5"]
    metadata["drillhole"] = {
        "role": "hole",
        "collar": collar[0].tolist(),
        "surveys": surveys.tolist(),
        "survey_source": "inferred_vertical" if inferred_survey else "stored",
        "end_of_hole": stored_end,
        "extent": end,
        "extent_source": extent_source,
        "curve_tolerance": curve_tolerance,
        "planning": hole.planning,
        "cost": hole.cost,
        "distance_unit": hole.workspace.distance_unit,
    }
    result.user_dict["geoh5"] = metadata
    result["collar"] = _component(pyvista.PolyData(collar), hole, "collar")
    object_data = [
        d
        for d in hole.children
        if isinstance(d, Data)
        and d.association.name == "OBJECT"
        and d.name not in ("Visual Parameters", "UserComments")
    ]
    for data in object_data:
        values = _table_values(data, modern=isinstance(hole, ConcatenatedDrillhole))
        values = None if values is None else np.asarray(values)
        size = len(values) if values is not None else 0
        _add_arrays(
            result["collar"], [_Field(data, values)], np.arange(size),
            "point" if size == 1 else "field",
        )
    if end > 0 and inferred_survey:
        warnings.warn(
            f"Drillhole {hole.name!r} has no stored surveys; using a vertical path.",
            UserWarning,
            stacklevel=2,
        )
    if end > 0:
        depth = _sample_depths(hole, intervals, 0, end, curve_tolerance)
        trace = pyvista.lines_from_points(_geometry(hole, intervals, depth))
        trace.point_data["depth"] = depth
        trace.cell_data["from"] = depth[:-1]
        trace.cell_data["to"] = depth[1:]
        result["trace"] = _component(trace, hole, "trace")
    else:
        result["trace"] = _component(pyvista.PolyData(), hole, "trace")
    result["intervals"] = pyvista.MultiBlock()
    result["points"] = pyvista.MultiBlock()
    for table in tables:
        container = result[table.kind]
        container[_unique_name(container.keys(), table.name, table.uid)] = _table_mesh(
            hole,
            table,
            curve_tolerance,
            end,
            intervals,
        )
    return result if representation == "composite" else _merged_hole(hole, result)


def _merged_rows(
    table: pyvista.PolyData,
    depth: np.ndarray,
    kind: Literal["intervals", "points"],
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "intervals":
        midpoint = (depth[:-1] + depth[1:]) / 2
        starts = np.searchsorted(midpoint, table.cell_data["from"], side="left")
        stops = np.searchsorted(midpoint, table.cell_data["to"], side="left")
    else:
        starts = np.searchsorted(depth, table.point_data["depth"], side="left")
        stops = np.searchsorted(depth, table.point_data["depth"], side="right")
    # Retain overlapping rows; conflicts depend on each field's validity mask.
    source_rows = np.repeat(np.arange(len(starts)), stops - starts)
    target_rows = (
        np.concatenate([np.arange(start, stop) for start, stop in zip(starts, stops)])
        if len(starts)
        else np.empty(0, dtype=np.int64)
    )
    return source_rows, target_rows


def _merged_hole(
    hole: Drillhole,
    composite: pyvista.MultiBlock,
    output: pyvista.PolyData | None = None,
) -> pyvista.PolyData:
    """Derive common line cells without interpolating point observations."""
    end = composite.user_dict["geoh5"]["drillhole"]["extent"]
    if end == 0 and output is None:
        empty = _component(pyvista.PolyData(), hole, "merged")
        metadata = empty.user_dict["geoh5"]
        metadata["arrays"] = {}
        empty.user_dict["geoh5"] = metadata
        return empty
    extras = [
        mesh.point_data["depth"] for kind in ("intervals", "points") for mesh in composite[kind]
    ]
    if output is None:
        intervals = hole.compute_intervals(hole.surveys, hole.collar.tolist(), end)
        depth = _sample_depths(
            hole,
            intervals,
            0,
            end,
            composite.user_dict["geoh5"]["drillhole"]["curve_tolerance"],
            np.concatenate(extras) if extras else (),
        )
        output = pyvista.lines_from_points(_geometry(hole, intervals, depth))
    else:
        if "depth" not in output.point_data:
            raise ValueError("The line object must have a 'depth' point data array.")
        depth = np.asarray(output.point_data["depth"])
        if (
            depth.ndim != 1
            or len(depth) < 2
            or not np.isfinite(depth).all()
            or (np.diff(depth) <= 0).any()
            or depth[0] < 0
            or depth[-1] > end
        ):
            raise ValueError("Line depths must increase within the drillhole extent.")
        expected = np.c_[
            np.full(len(depth) - 1, 2), np.arange(len(depth) - 1), np.arange(1, len(depth))
        ].ravel()
        if output.n_cells != len(depth) - 1 or not np.array_equal(output.lines, expected):
            raise ValueError("Expected sequential two-point line cells.")
        for table in composite["intervals"]:
            boundaries = np.r_[table.cell_data["from"], table.cell_data["to"]]
            boundaries = boundaries[(boundaries > depth[0]) & (boundaries < depth[-1])]
            if not np.isin(boundaries, depth).all():
                raise ValueError(
                    "Line cells cross sampling boundaries; split at all interval depths."
                )
        for table in composite["points"]:
            if not np.isin(table.point_data["depth"], depth).all():
                warnings.warn(
                    "Point observations not on the supplied line depths are omitted.",
                    UserWarning,
                    stacklevel=3,
                )
    mesh = _component(output, hole, "merged")
    mesh.point_data["depth"] = depth
    mesh.point_data["dh_name"] = np.repeat(hole.name, mesh.n_points)
    mesh.point_data["dh_uid"] = np.repeat(str(hole.uid), mesh.n_points)
    mesh.cell_data["dh_uid"] = np.repeat(str(hole.uid), mesh.n_cells)
    mesh.cell_data["from"] = depth[:-1]
    mesh.cell_data["to"] = depth[1:]
    metadata = mesh.user_dict["geoh5"]
    metadata["arrays"] = {}
    kinds: tuple[Literal["intervals", "points"], ...] = ("intervals", "points")
    for kind in kinds:
        target = mesh.cell_data if kind == "intervals" else mesh.point_data
        size = mesh.n_cells if kind == "intervals" else mesh.n_points
        for table in composite[kind]:
            source_arrays = table.cell_data if kind == "intervals" else table.point_data
            source_rows, target_rows = _merged_rows(table, depth, kind)
            provenance = table.user_dict["geoh5"]["arrays"]
            for name, entry in provenance.items():
                source = source_arrays[name]
                fill = (
                    np.nan if source.dtype.kind == "f" else "" if source.dtype.kind in "US" else 0
                )
                values = np.full(size, fill, dtype=source.dtype)
                valid = np.zeros(size, dtype=bool)
                selected = source_arrays[entry["validity_array"]][source_rows]
                source_indices, target_indices = source_rows[selected], target_rows[selected]
                if len(np.unique(target_indices)) != len(target_indices):
                    raise ValueError(
                        f"Overlapping observations in {name!r} cannot be merged losslessly; "
                        "use the composite representation."
                    )
                values[target_indices] = source[source_indices]
                valid[target_indices] = True
                key = _unique_name(target, name, entry["uid"])
                target[key] = values
                validity_name = _unique_name(target, f"{key}__valid", entry["uid"])
                target[validity_name] = valid
                exported = dict(entry, validity_array=validity_name)
                if "labels_array" in entry:
                    label_source = source_arrays[entry["labels_array"]]
                    labels = np.full(size, "", dtype=label_source.dtype)
                    labels[target_indices] = label_source[source_indices]
                    label_key = _unique_name(target, f"{key}_names", entry["uid"])
                    target[label_key] = labels
                    exported["labels_array"] = label_key
                metadata["arrays"][key] = exported
    mesh.user_dict["geoh5"] = metadata
    return mesh


@visibility_cache()
def drillholes_to_vtk(
    group: DrillholeGroup,
    *,
    representation: Literal["composite", "merged"] = "composite",
    curve_tolerance: float = 0.01,
    load_only_visible: bool = False,
) -> pyvista.MultiBlock | pyvista.PolyData:
    """Convert a group to independent holes, or an explicit merged-line view.

    Merged output is a visualization derivative. Overlapping observations
    in one array cannot be represented there and raise ``ValueError``.
    Visible-only filtering uses each hole's own stored checkbox, not view flags
    or the group's state. A missing visibility attribute defaults to True.

    Parameters
    ----------
    group : geoh5py.groups.drillhole.DrillholeGroup
        Group whose drillhole children are converted.
    representation : {"composite", "merged"}, optional
        Return independent hole composites by default, or merge their lines.
    curve_tolerance : float, optional
        Finite positive chord-error limit in workspace units; default is 0.01.
    load_only_visible : bool, optional
        Skip holes whose own stored visibility checkbox is false.

    Returns
    -------
    pyvista.MultiBlock or pyvista.PolyData
        A group of hole composites, or a merged line visualization.

    Raises
    ------
    TypeError
        If the input is not a drillhole group.
    ValueError
        If inputs are invalid or merged holes have incompatible observations,
        array schemas, or data definitions.
    """
    if not isinstance(group, DrillholeGroup):
        raise TypeError("Expected a geoh5py DrillholeGroup.")
    if representation not in ("composite", "merged"):
        raise ValueError("representation must be 'composite' or 'merged'.")
    if not np.isfinite(curve_tolerance) or curve_tolerance <= 0:
        raise ValueError("curve_tolerance must be finite and positive.")
    result = pyvista.MultiBlock()
    add_entity_metadata(result, group)
    names = set()
    for hole in group.children:
        if not isinstance(hole, Drillhole):
            continue
        if load_only_visible and not entity_visibility(hole):
            continue
        composite = drillhole_to_vtk(hole, curve_tolerance=curve_tolerance)
        name = _unique_name(names, hole.name, str(hole.uid))
        names.add(name)
        # append, unlike item assignment, does not search the existing block names.
        result.append(
            composite if representation == "composite" else _merged_hole(hole, composite),
            name=name,
        )
    if representation == "composite":
        return result
    merged = pyvista.PolyData()
    # VTK append drops arrays absent from any input: reject heterogeneous schemas.
    signatures = [
        {
            (association, name, values.dtype.kind)
            for association, arrays in (("point", mesh.point_data), ("cell", mesh.cell_data))
            for name, values in arrays.items()
        }
        for mesh in result
    ]
    if signatures and any(signature != signatures[0] for signature in signatures):
        raise ValueError(
            "Holes have different arrays; use the composite representation "
            "or merge individual homogeneous subsets."
        )
    semantics = [
        {
            name: {key: entry.get(key) for key in ("name", "primitive_type", "value_map")}
            for name, entry in mesh.user_dict["geoh5"]["arrays"].items()
        }
        for mesh in result
    ]
    if semantics and any(item != semantics[0] for item in semantics):
        raise ValueError("Holes have different data definitions; use the composite representation.")
    if result.n_blocks:
        first, *rest = result
        merged = first.append_polydata(*rest) if rest else first.copy(deep=True)
        for target, original in (
            (merged.point_data, first.point_data),
            (merged.cell_data, first.cell_data),
        ):
            for name, values in original.items():
                if values.dtype.kind == "b":
                    target[name] = np.asarray(target[name]).astype(bool)
    add_entity_metadata(merged, group)
    metadata = merged.user_dict["geoh5"]
    metadata["drillhole"] = {
        "role": "merged_group",
        "holes": {str(i): dict(mesh.user_dict["geoh5"]) for i, mesh in enumerate(result)},
    }
    merged.user_dict["geoh5"] = metadata
    return merged
