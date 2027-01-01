"""Convert geoh5py Curve objects to and from PyVista data objects."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pyvista
from geoh5py.objects.curve import Curve
from geoh5py.workspace.workspace import Workspace

from .arrays import (
    DEFAULT_COMPRESSION,
    _object_metadata,
    _ordinary_referenced_metadata,
    _validate_complex_arrays,
    _validate_export_arrays,
    _validate_object_arrays_preserved,
    add_data_to_geoh5,
    add_data_to_vtk,
)
from .metadata import _read_user_dict, add_entity_metadata, restore_entity_metadata

__all__ = (
    "curve_geom_to_vtk",
    "curve_to_vtk",
    "vtk_geom_to_curve",
    "vtk_to_curve",
)


def _array_digest(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    digest = sha256()
    digest.update(f"{values.dtype.str}:{values.shape}:".encode("ascii"))
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def curve_geom_to_vtk(crv: Curve) -> pyvista.PolyData:
    """Convert curve geometry to PolyData with a generated Line Index array.

    Provenance for the generated cell array is stored in ``user_dict`` so
    unchanged indices are not exported as native observations.

    Parameters
    ----------
    crv : geoh5py.objects.curve.Curve
        The curve to convert.

    Returns
    -------
    pyvista.PolyData
        The curve geometry as a PolyData object.

    """
    ids = crv.cells
    lines = np.c_[np.full(len(ids), 2, dtype=np.int_), ids]

    output = pyvista.PolyData()
    output.points = crv.vertices
    output.lines = lines

    indices = output.connectivity().cell_data["RegionId"]
    output.cell_data["Line Index"] = indices
    output.user_dict["geoh5"] = {
        "schema_version": 1,
        "curve": {"line_index": {"name": "Line Index", "digest": _array_digest(indices)}},
    }

    return output


def curve_to_vtk(crv: Curve, *, referenced_labels: bool = False) -> pyvista.PolyData:
    """Convert a ``geoh5py.objects.curve.Curve`` to a ``pyvista.PolyData`` object.

    This function converts the geometry and transfers supported associated data.
    The generated Line Index is renamed if it would collide with a source name.

    Parameters
    ----------
    crv : geoh5py.objects.curve.Curve
        The curve to convert.
    referenced_labels : bool, optional
        Expand referenced codes into text arrays. Default is False.

    Returns
    -------
    pyvista.PolyData
        The converted curve.

    """

    # Now add data to lines:
    output = curve_geom_to_vtk(crv)
    source_names = {child.name.casefold() for child in crv.children}
    generated_name = "Line Index"
    if generated_name.casefold() in source_names:
        generated_name = "Line Index [derived]"
        suffix = 2
        while generated_name.casefold() in source_names:
            generated_name = f"Line Index [derived] {suffix}"
            suffix += 1
    if generated_name != "Line Index":
        output.cell_data[generated_name] = output.cell_data["Line Index"]
        del output.cell_data["Line Index"]
        metadata = output.user_dict["geoh5"]
        metadata["curve"]["line_index"]["name"] = generated_name
        output.user_dict["geoh5"] = metadata
    output = add_data_to_vtk(output, crv, referenced_labels=referenced_labels)
    output = add_entity_metadata(output, crv)

    return output


def vtk_geom_to_curve(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Curve:
    """Convert ``pyvista.PolyData`` or ``pyvista.UnstructuredGrid`` to a geoh5py ``Curve``.

    Parameters
    ----------
    vtk : pyvista.PolyData | pyvista.UnstructuredGrid
        The VTK object to convert. It must contain lines or polylines.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new curve to.
    name : str
        The name of the new curve.
    compression : int, optional
        Gzip compression level passed to geoh5py; default is 2.

    Returns
    -------
    geoh5py.objects.curve.Curve
        The newly created curve.

    Raises
    ------
    TypeError
        If the input is not PolyData or UnstructuredGrid.
    ValueError
        If the VTK object does not contain only lines or valid polylines.

    """

    vtk = _line_segments(vtk)
    points = vtk.points
    connectivity = vtk.lines if isinstance(vtk, pyvista.PolyData) else vtk.cells
    lines = connectivity.reshape(-1, 3)[:, 1:]

    curve = Curve.create(
        workspace=workspace, name=name, vertices=points, cells=lines, compression=compression,
    )
    return curve


def _line_segments(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid,
) -> pyvista.PolyData | pyvista.UnstructuredGrid:
    """Validate line topology and split polylines into two-point VTK cells."""
    if not isinstance(vtk, (pyvista.PolyData, pyvista.UnstructuredGrid)):
        raise TypeError("Curve geometry requires PolyData or UnstructuredGrid.")
    cell_types = set(vtk.distinct_cell_types)
    if not cell_types or not cell_types <= {pyvista.CellType.LINE, pyvista.CellType.POLY_LINE}:
        raise ValueError("Curve geometry must contain only lines or polylines.")
    if pyvista.CellType.POLY_LINE in cell_types:
        vtk = vtk.cast_to_unstructured_grid()
        if np.any(np.diff(vtk.cell_offsets) < 2):
            raise ValueError("Curve polylines must contain at least two points.")
        vtk = vtk.triangulate()
        if not vtk.n_cells or set(vtk.distinct_cell_types) != {pyvista.CellType.LINE}:
            raise ValueError("Curve polylines must contain at least two points.")
    return vtk


def _without_unchanged_line_index(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid,
) -> pyvista.PolyData | pyvista.UnstructuredGrid:
    """Exclude a provenance-marked, unchanged generated index without mutating input.

    Edited or unmarked arrays remain observations; invalid provenance is
    rejected rather than silently dropping an array.
    """
    metadata = _read_user_dict(vtk).get("geoh5", {})
    if not isinstance(metadata, dict) or "curve" not in metadata:
        return vtk
    curve = metadata["curve"]
    if not isinstance(curve, dict) or not isinstance(curve.get("line_index"), dict):
        raise TypeError("Invalid generated Curve Line Index metadata.")
    entry = curve["line_index"]
    name, digest = entry.get("name"), entry.get("digest")
    if not isinstance(name, str) or not isinstance(digest, str):
        raise TypeError("Invalid generated Curve Line Index metadata.")
    if name not in vtk.cell_data or _array_digest(vtk.cell_data[name]) != digest:
        return vtk
    vtk = vtk.copy(deep=False)
    del vtk.cell_data[name]
    return vtk


def vtk_to_curve(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Curve:
    """Convert ``pyvista.PolyData`` or ``pyvista.UnstructuredGrid`` to a geoh5py ``Curve``.

    This calls ``vtk_geom_to_curve`` and transfers supported arrays and
    display metadata to the created entity. Polylines are split into
    two-point segments, with cell data repeated for each segment.
    An unchanged, provenance-marked generated Line Index is not written;
    edited or unmarked arrays are exported as ordinary data.
    Complex point and cell arrays are rejected before splitting polylines.

    Parameters
    ----------
    vtk : pyvista.PolyData | pyvista.UnstructuredGrid
        The VTK object to convert.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new curve to.
    name : str
        The name of the new curve.
    compression : int, optional
        Gzip compression level for geometry and data; default is 2.

    Returns
    -------
    geoh5py.objects.curve.Curve
        The newly created curve.

    """
    _validate_complex_arrays(vtk)
    object_arrays = _object_metadata(vtk)
    original = vtk
    vtk = _line_segments(_without_unchanged_line_index(vtk))
    _validate_object_arrays_preserved(original, vtk, object_arrays)
    referenced = _ordinary_referenced_metadata(vtk)
    _validate_export_arrays(vtk, referenced)
    curve = vtk_geom_to_curve(vtk=vtk, workspace=workspace, name=name, compression=compression)
    curve = add_data_to_geoh5(curve, vtk, compression=compression, _referenced=referenced)
    curve = restore_entity_metadata(curve, vtk, name=curve.name if name is not None else None)
    return curve
