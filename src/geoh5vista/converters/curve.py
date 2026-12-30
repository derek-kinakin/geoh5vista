"""Convert geoh5py Curve objects to and from PyVista data objects."""

from __future__ import annotations

import numpy as np
import pyvista
from geoh5py.objects.curve import Curve
from geoh5py.workspace.workspace import Workspace

from .arrays import (
    DEFAULT_COMPRESSION,
    _ordinary_referenced_metadata,
    _validate_integer_arrays,
    add_data_to_geoh5,
    add_data_to_vtk,
)
from .metadata import add_entity_metadata, restore_entity_metadata

__all__ = (
    "curve_geom_to_vtk",
    "curve_to_vtk",
    "vtk_geom_to_curve",
    "vtk_to_curve",
)


def curve_geom_to_vtk(crv: Curve) -> pyvista.PolyData:
    """Convert the curve geometry to a ``pyvista.PolyData`` object.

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

    return output


def curve_to_vtk(crv: Curve, *, referenced_labels: bool = False) -> pyvista.PolyData:
    """Convert a ``geoh5py.objects.curve.Curve`` to a ``pyvista.PolyData`` object.

    This function converts the geometry and transfers supported associated data.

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

    Returns
    -------
    geoh5py.objects.curve.Curve
        The newly created curve.

    Raises
    ------
    ValueError
        If the VTK object does not contain only lines or polylines.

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


def vtk_to_curve(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Curve:
    """Convert ``pyvista.PolyData`` or ``pyvista.UnstructuredGrid`` to a geoh5py ``Curve``.

    This calls ``vtk_geom_to_curve`` and transfers supported arrays and
    display metadata to the created entity. Polylines are split into
    two-point segments, with cell data repeated for each segment.

    Parameters
    ----------
    vtk : pyvista.PolyData | pyvista.UnstructuredGrid
        The VTK object to convert.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new curve to.
    name : str
        The name of the new curve.

    Returns
    -------
    geoh5py.objects.curve.Curve
        The newly created curve.

    """
    vtk = _line_segments(vtk)
    referenced = _ordinary_referenced_metadata(vtk)
    _validate_integer_arrays(vtk, referenced)
    curve = vtk_geom_to_curve(vtk=vtk, workspace=workspace, name=name, compression=compression)
    curve = add_data_to_geoh5(curve, vtk, compression=compression, _referenced=referenced)
    curve = restore_entity_metadata(curve, vtk, name=curve.name if name is not None else None)
    return curve
