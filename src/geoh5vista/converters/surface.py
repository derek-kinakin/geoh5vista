"""Convert geoh5py Surface objects to and from PyVista data objects."""

from __future__ import annotations

import numpy as np
import pyvista
from geoh5py.objects.object_base import ObjectBase
from geoh5py.objects.surface import Surface
from geoh5py.workspace.workspace import Workspace

from .arrays import (
    DEFAULT_COMPRESSION,
    _ordinary_referenced_metadata,
    _validate_export_arrays,
    add_data_to_geoh5,
    add_data_to_vtk,
)
from .metadata import add_entity_metadata, restore_entity_metadata

__all__ = (
    "surface_geom_to_vtk",
    "surface_to_vtk",
    "vtk_geom_to_surface",
    "vtk_to_surface"
)

# Triangles checked per step when looking for one with non-zero area.
_VALIDATION_CHUNK = 65536


def _validate_surface_geometry(vertices: np.ndarray | None, cells: np.ndarray | None) -> None:
    if vertices is None or cells is None:
        raise ValueError("Surface must have vertices and cells defined.")

    vertices = np.asarray(vertices, dtype=float)
    cells = np.asarray(cells)
    if cells.dtype.kind not in "iu":
        cells = cells.astype(int)

    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 3:
        raise ValueError("Surface vertices must have shape (n, 3) with n >= 3.")
    if cells.ndim != 2 or cells.shape[1] != 3 or cells.shape[0] < 1:
        raise ValueError("Surface cells must have shape (m, 3) with m >= 1.")
    if not np.isfinite(vertices).all():
        raise ValueError("Surface vertices must be finite numbers.")

    if cells.min() < 0 or cells.max() >= vertices.shape[0]:
        raise ValueError("Surface cells contain out-of-range vertex indices.")

    # One triangle with area is enough, so avoid expanding every triangle at once.
    for start in range(0, len(cells), _VALIDATION_CHUNK):
        tri = vertices[cells[start : start + _VALIDATION_CHUNK]]
        area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        if np.any(area2 > 0.0):
            return
    raise ValueError("Surface geometry is degenerate (zero-area triangles only).")


def surface_geom_to_vtk(trisurf: Surface) -> pyvista.PolyData:
    """Convert the triangulated surface geometry to a ``pyvista.PolyData`` object.

    Parameters
    ----------
    trisurf : geoh5py.objects.surface.Surface
        The surface to convert.

    Returns
    -------
    pyvista.PolyData
        The surface geometry as a PolyData object.

    Raises
    ------
    ValueError
        If geometry is missing, invalid, or contains no nonzero-area triangle.

    """
    _validate_surface_geometry(trisurf.vertices, trisurf.cells)
    return pyvista.make_tri_mesh(trisurf.vertices, trisurf.cells)


def surface_to_vtk(trisurf: Surface, *, referenced_labels: bool = False) -> pyvista.DataSet:
    """Convert a ``geoh5py.objects.surface.Surface`` to a ``pyvista.PolyData`` object.

    This function converts the geometry and transfers supported associated data.

    Parameters
    ----------
    trisurf : geoh5py.objects.surface.Surface
        The surface to convert.
    referenced_labels : bool, optional
        Expand referenced codes into text arrays. Default is False.

    Returns
    -------
    pyvista.DataSet
        The converted surface.

    """

    output = surface_geom_to_vtk(trisurf)

    # Now add point data:
    output = add_data_to_vtk(output, trisurf, referenced_labels=referenced_labels)
    output = add_entity_metadata(output, trisurf)

    return output


def vtk_geom_to_surface(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Surface:
    """Convert a triangular PyVista mesh to geoh5py Surface geometry.

    Parameters
    ----------
    vtk : pyvista.PolyData | pyvista.UnstructuredGrid
        The VTK object to convert. It must be a triangular mesh.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new surface to.
    name : str
        The name of the new surface.
    compression : int, optional
        Gzip compression level passed to geoh5py; default is 2.

    Returns
    -------
    geoh5py.objects.surface.Surface
        The newly created surface.

    Raises
    ------
    TypeError
        If the input is not PolyData or UnstructuredGrid.
    ValueError
        If the VTK object is not a triangular mesh or its geometry is invalid.

    """

    if not isinstance(vtk, (pyvista.PolyData, pyvista.UnstructuredGrid)):
        raise TypeError("Surface geometry requires PolyData or UnstructuredGrid.")
    if set(vtk.distinct_cell_types) != {pyvista.CellType.TRIANGLE}:
        raise ValueError("Surface geometry must contain only triangles.")
    points = vtk.points
    # extract triangle faces without VTK padding
    connectivity = vtk.faces if isinstance(vtk, pyvista.PolyData) else vtk.cells
    cells = connectivity.reshape((vtk.n_cells, 4))[:, 1:]
    _validate_surface_geometry(points, cells)

    surface = Surface.create(
        workspace=workspace, name=name, vertices=points, cells=cells, compression=compression,
    )
    return surface


def vtk_to_surface(
    vtk: pyvista.PolyData | pyvista.UnstructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> ObjectBase:
    """Convert a triangular PyVista mesh to a geoh5py Surface.

    This calls ``vtk_geom_to_surface`` and transfers supported arrays and
    display metadata to the created entity.

    Parameters
    ----------
    vtk : pyvista.PolyData | pyvista.UnstructuredGrid
        The VTK object to convert.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new surface to.
    name : str
        The name of the new surface.
    compression : int, optional
        Gzip compression level for geometry and data; default is 2.

    Returns
    -------
    geoh5py.objects.surface.Surface
        The newly created surface.

    Raises
    ------
    TypeError
        If the input or its metadata has an unsupported type.
    ValueError
        If geometry or arrays cannot be represented without loss.

    """
    referenced = _ordinary_referenced_metadata(vtk, surface=True)
    _validate_export_arrays(vtk, referenced)
    surface = vtk_geom_to_surface(
        vtk=vtk, workspace=workspace, name=name, compression=compression,
    )
    surface = add_data_to_geoh5(surface, vtk, compression=compression, _referenced=referenced)
    surface = restore_entity_metadata(
        surface, vtk, name=surface.name if name is not None else None,
    )
    return surface
