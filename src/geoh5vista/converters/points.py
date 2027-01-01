"""Convert geoh5py Points objects to and from PyVista data objects."""

from __future__ import annotations

import pyvista
from geoh5py.objects.points import Points
from geoh5py.workspace.workspace import Workspace

from .arrays import (
    DEFAULT_COMPRESSION,
    _ordinary_referenced_metadata,
    _validate_export_arrays,
    _validate_points_cell_data,
    add_data_to_geoh5,
    add_data_to_vtk,
)
from .metadata import add_entity_metadata, restore_entity_metadata

__all__ = (
    "points_geom_to_vtk",
    "points_to_vtk",
    "vtk_geom_to_points",
    "vtk_to_points"
)


def points_geom_to_vtk(pts: Points) -> pyvista.PointSet:
    """Convert the points geometry to a ``pyvista.PointSet`` object.

    Parameters
    ----------
    pts : geoh5py.objects.points.Points
        The points to convert.

    Returns
    -------
    pyvista.PointSet
        The points geometry as a PointSet object.

    """
    points = pts.vertices
    output = pyvista.PointSet(points)

    return output


def points_to_vtk(pts: Points, *, referenced_labels: bool = False) -> pyvista.PointSet:
    """Convert a ``geoh5py.objects.points.Points`` object to a ``pyvista.PointSet``.

    This function converts the geometry and transfers supported associated data.

    Parameters
    ----------
    pts : geoh5py.objects.points.Points
        The points to convert.
    referenced_labels : bool, optional
        Expand referenced codes into text arrays. Default is False.

    Returns
    -------
    pyvista.PointSet
        The converted points.

    """
    output = points_geom_to_vtk(pts)

    # Now add point data:
    output = add_data_to_vtk(output, pts, referenced_labels=referenced_labels)
    output = add_entity_metadata(output, pts)

    return output


def vtk_geom_to_points(
    vtk: pyvista.PointSet, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Points:
    """Convert a ``pyvista.PointSet`` object to a ``geoh5py.objects.points.Points`` object.

    Parameters
    ----------
    vtk : pyvista.PointSet
        The VTK object to convert.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new points to.
    name : str
        The name of the new points.
    compression : int, optional
        Gzip compression level passed to geoh5py; default is 2.

    Returns
    -------
    geoh5py.objects.points.Points
        The newly created points.

    """

    points = Points.create(
        workspace=workspace, name=name, vertices=vtk.points, compression=compression,
    )
    return points


def vtk_to_points(
    vtk: pyvista.PointSet, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> Points:
    """Convert a ``pyvista.PointSet`` object to a ``geoh5py.objects.points.Points`` object.

    This calls ``vtk_geom_to_points`` and transfers supported arrays and
    display metadata to the created entity.

    Parameters
    ----------
    vtk : pyvista.PointSet
        The VTK object to convert.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new points to.
    name : str
        The name of the new points.
    compression : int, optional
        Gzip compression level for geometry and data; default is 2.

    Returns
    -------
    geoh5py.objects.points.Points
        The newly created points.

    Raises
    ------
    ValueError
        If cell data or other unsupported arrays cannot be preserved.

    """
    _validate_points_cell_data(vtk)
    referenced = _ordinary_referenced_metadata(vtk)
    _validate_export_arrays(vtk, referenced)
    points = vtk_geom_to_points(
        vtk=vtk, workspace=workspace, name=name, compression=compression,
    )
    points = add_data_to_geoh5(points, vtk, compression=compression, _referenced=referenced)
    points = restore_entity_metadata(points, vtk, name=points.name if name is not None else None)
    return points
