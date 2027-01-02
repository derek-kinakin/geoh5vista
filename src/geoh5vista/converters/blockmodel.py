"""Convert geoh5py BlockModel objects to and from PyVista data objects."""

from __future__ import annotations

import numpy as np
import pyvista
from geoh5py.objects.block_model import BlockModel
from geoh5py.objects.object_base import ObjectBase
from geoh5py.shared.utils import xy_rotation_matrix
from geoh5py.workspace.workspace import Workspace

from .arrays import (
    DEFAULT_COMPRESSION,
    _referenced_grid_metadata,
    _validate_blockmodel_point_data,
    _validate_export_arrays,
    add_data_to_vtk_grid,
    add_grid_data_to_geoh5,
)
from .metadata import add_entity_metadata, restore_entity_metadata

__all__ = (
    "blockmodel_grid_geom_to_image_vtk",
    "blockmodel_grid_geom_to_structured_vtk",
    "blockmodel_to_vtk",
    "get_blockmodel_shape",
    "vtk_geom_to_blockmodel",
    "vtk_to_blockmodel",
)


def get_blockmodel_shape(bm: BlockModel) -> tuple[int, int, int]:
    """Get the shape of a block model.

    Parameters
    ----------
    bm : geoh5py.objects.block_model.BlockModel
        The block model to get the shape of.

    Returns
    -------
    tuple[int, int, int]
        The shape of the block model as (n_u, n_v, n_z).

    """
    return (bm.shape[0], bm.shape[1], bm.shape[2])


def _create_blockmodel_rot_matrix(blkmdl: BlockModel) -> np.ndarray:
    """Create a rotation matrix for a block model.

    Parameters
    ----------
    blkmdl : geoh5py.objects.block_model.BlockModel
        The block model to create the rotation matrix for.

    Returns
    -------
    numpy.ndarray
        The 2D rotation matrix.

    """
    rotation = np.deg2rad(blkmdl.rotation)
    rotation_mtx = xy_rotation_matrix(rotation)
    return rotation_mtx


def blockmodel_grid_geom_to_image_vtk(
    blkmdl: BlockModel, rotation_matrix: np.ndarray | None = None
) -> pyvista.ImageData:
    """Convert block model geometry, preserving local-axis cell ordering.

    Parameters
    ----------
    blkmdl : geoh5py.objects.block_model.BlockModel
        The block model to convert.
    rotation_matrix : np.ndarray | None, optional
        A 3x3 rotation matrix to apply to the grid points. If None, no
        rotation is applied. Default is None. Descending cell delimiters
        are represented by signed directions with positive spacing.

    Returns
    -------
    pyvista.ImageData
        The block model geometry as an image data object.

    Raises
    ------
    ValueError
        If cell spacing is not uniform within each axis.

    """
    _validate_uniform_spacing(blkmdl)
    output = pyvista.ImageData()

    steps = np.array(
        [blkmdl.u_cells[0], blkmdl.v_cells[0], blkmdl.z_cells[0]],
        dtype=np.float64,
    )
    output.spacing = np.abs(steps)

    # Use a vtkImageData
    dimensions = np.array(blkmdl.shape) + 1
    output.dimensions = dimensions

    rotation = np.eye(3) if rotation_matrix is None else rotation_matrix
    output.direction_matrix = rotation @ np.diag(np.sign(steps))

    model_origin = np.asarray(blkmdl.origin.tolist(), dtype=np.float64)
    first_corner = np.array(
        [
            blkmdl.u_cell_delimiters[0],
            blkmdl.v_cell_delimiters[0],
            blkmdl.z_cell_delimiters[0],
        ],
        dtype=np.float64,
    )
    output.origin = model_origin + rotation @ first_corner

    return output


def _blockmodel_axis_cells(blkmdl: BlockModel):
    return (
        ("u", blkmdl.u_cells),
        ("v", blkmdl.v_cells),
        ("z", blkmdl.z_cells),
    )


def _validate_cell_spacing(blkmdl: BlockModel) -> None:
    """Require finite, nonzero, monotonic cell spacing within each axis."""
    for axis, cells in _blockmodel_axis_cells(blkmdl):
        if (
            cells.size == 0
            or not np.all(np.isfinite(cells))
            or np.any(cells == 0)
        ):
            raise ValueError(
                f"BlockModel '{blkmdl.name}' must have finite, nonzero cell spacing "
                f"along the {axis} axis."
            )
        if not (np.all(cells > 0) or np.all(cells < 0)):
            raise ValueError(
                f"BlockModel '{blkmdl.name}' must have monotonic cell delimiters "
                f"along the {axis} axis."
            )


def _has_uniform_spacing(blkmdl: BlockModel) -> bool:
    return all(
        np.allclose(cells, cells[0], rtol=1e-10, atol=1e-12)
        for _, cells in _blockmodel_axis_cells(blkmdl)
    )


def _validate_uniform_spacing(blkmdl: BlockModel) -> None:
    """Require finite, nonzero cell spacing that is uniform within each axis."""
    _validate_cell_spacing(blkmdl)
    for axis, cells in _blockmodel_axis_cells(blkmdl):
        if not np.allclose(cells, cells[0], rtol=1e-10, atol=1e-12):
            raise ValueError(
                f"BlockModel '{blkmdl.name}' has variable cell spacing along the "
                f"{axis} axis. Use blockmodel_grid_geom_to_structured_vtk for "
                "variable spacing."
            )


def _descending_axes(blkmdl: BlockModel) -> tuple[bool, bool, bool]:
    return tuple(bool(cells[0] < 0) for _, cells in _blockmodel_axis_cells(blkmdl))


def blockmodel_grid_geom_to_structured_vtk(
    blkmdl: BlockModel, rotation_matrix: np.ndarray | None = None
) -> pyvista.StructuredGrid:
    """Convert block model geometry to a ``pyvista.StructuredGrid``.

    Cell spacing may vary within each axis. Descending delimiter axes are
    reversed in VTK index order so that every hexahedron is positively oriented.

    Parameters
    ----------
    blkmdl : geoh5py.objects.block_model.BlockModel
        The block model to convert.
    rotation_matrix : np.ndarray | None, optional
        A 3x3 rotation matrix to apply to the grid points. If None, no
        rotation is applied. Default is None.

    Returns
    -------
    pyvista.StructuredGrid
        The block model geometry as a structured grid.

    Raises
    ------
    ValueError
        If cell spacing is not finite, nonzero, and monotonic within each axis.

    """
    _validate_cell_spacing(blkmdl)
    delimiters = [
        np.asarray(values, dtype=np.float64)
        for values in (
            blkmdl.u_cell_delimiters,
            blkmdl.v_cell_delimiters,
            blkmdl.z_cell_delimiters,
        )
    ]
    delimiters = [
        values[::-1] if descending else values
        for values, descending in zip(delimiters, _descending_axes(blkmdl))
    ]
    rotation = np.eye(3) if rotation_matrix is None else rotation_matrix
    rotation = np.asarray(rotation, dtype=np.float64)
    model_origin = np.asarray(blkmdl.origin.tolist(), dtype=np.float64)
    u, v, z = delimiters

    # Filled in place (U varies fastest) to avoid point-sized temporary arrays.
    points = np.empty((z.size, v.size, u.size, 3))
    for axis, (r_u, r_v, r_z) in enumerate(rotation):
        points[..., axis] = r_u * u + r_v * v[:, None]
        points[..., axis] += (r_z * z)[:, None, None]
        points[..., axis] += model_origin[axis]

    output = pyvista.StructuredGrid()
    output.points = points.reshape(-1, 3)
    output.dimensions = np.array(blkmdl.shape) + 1
    return output


def blockmodel_to_vtk(
    blkmdl: BlockModel,
    *,
    referenced_labels: bool = False,
) -> pyvista.ImageData | pyvista.StructuredGrid:
    """Convert a block model to a PyVista grid.

    Uniformly spaced models are returned as ``pyvista.ImageData``. Models with
    variable spacing within any axis are returned as ``pyvista.StructuredGrid``.
    This function converts the block model geometry and transfers supported
    associated data.

    Parameters
    ----------
    blkmdl : geoh5py.objects.block_model.BlockModel
        The block model to convert.
    referenced_labels : bool, optional
        Expand referenced codes into companion text arrays. Default is False.

    Returns
    -------
    pyvista.ImageData | pyvista.StructuredGrid
        The converted block model.

    Raises
    ------
    ValueError
        If cell spacing is not finite, nonzero, and monotonic within each axis.

    """
    _validate_cell_spacing(blkmdl)
    rotation_mtx = _create_blockmodel_rot_matrix(blkmdl)
    if _has_uniform_spacing(blkmdl):
        output = blockmodel_grid_geom_to_image_vtk(blkmdl, rotation_matrix=rotation_mtx)
        output = add_data_to_vtk_grid(output, blkmdl, referenced_labels=referenced_labels)
    else:
        output = blockmodel_grid_geom_to_structured_vtk(
            blkmdl, rotation_matrix=rotation_mtx
        )
        output = add_data_to_vtk_grid(
            output, blkmdl, reverse_axes=_descending_axes(blkmdl),
            referenced_labels=referenced_labels,
        )

    output = add_entity_metadata(output, blkmdl)
    return output


def _blockmodel_geometry_tolerance(coordinate_scale: float, local_scale: float) -> float:
    """Allow coordinate rounding and small relative lattice errors."""
    return max(4 * np.spacing(coordinate_scale), 1e-10 * local_scale)


def _structured_geom_to_blockmodel_args(vtk: pyvista.StructuredGrid) -> dict:
    """Recover BlockModel geometry from a rectilinear structured lattice."""
    dimensions = tuple(int(dimension) for dimension in vtk.dimensions)
    points = np.asarray(vtk.points, dtype=np.float64)
    if not np.all(np.isfinite(points)):
        raise ValueError("BlockModel conversion requires finite geometry.")

    nodes = points.reshape((*dimensions, 3), order="F")
    origin = nodes[0, 0, 0]
    u_vector = nodes[-1, 0, 0] - origin
    if np.linalg.norm(u_vector[:2]) == 0:
        raise ValueError(
            "BlockModel conversion requires a horizontal U axis with nonzero length."
        )
    angle = np.arctan2(u_vector[1], u_vector[0])
    rotation_matrix = xy_rotation_matrix(angle)
    local = (nodes - origin) @ rotation_matrix

    u_cell_delimiters = local[:, 0, 0, 0]
    v_cell_delimiters = local[0, :, 0, 1]
    z_cell_delimiters = local[0, 0, :, 2]
    expected = np.stack(
        np.meshgrid(u_cell_delimiters, v_cell_delimiters, z_cell_delimiters, indexing="ij"),
        axis=-1,
    )
    coordinate_scale = max(1.0, float(np.max(np.abs(points))))
    local_scale = max(1.0, float(np.max(np.abs(local))))
    # Account for coordinate rounding without scaling geometric error by the origin.
    tolerance = _blockmodel_geometry_tolerance(coordinate_scale, local_scale)
    if not np.allclose(local, expected, rtol=0, atol=tolerance):
        raise ValueError(
            "BlockModel conversion requires a rectilinear StructuredGrid with "
            "orthogonal horizontal U/V axes and a vertical Z axis; tilted, "
            "sheared, or warped grids are not supported."
        )

    for axis, delimiters in (
        ("u", u_cell_delimiters),
        ("v", v_cell_delimiters),
        ("z", z_cell_delimiters),
    ):
        cells = np.diff(delimiters)
        if not (np.all(cells > tolerance) or np.all(cells < -tolerance)):
            raise ValueError(
                "BlockModel conversion requires strictly monotonic, nonzero cell "
                f"spacing along the {axis} axis."
            )

    return {
        "origin": origin,
        "u_cell_delimiters": u_cell_delimiters,
        "v_cell_delimiters": v_cell_delimiters,
        "z_cell_delimiters": z_cell_delimiters,
        "rotation": float(np.rad2deg(angle)),
    }


def vtk_geom_to_blockmodel(
    vtk: pyvista.ImageData | pyvista.StructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> BlockModel:
    """Convert a PyVista grid to a ``geoh5py.objects.block_model.BlockModel``.

    Parameters
    ----------
    vtk : pyvista.ImageData | pyvista.StructuredGrid
        A 3D grid with horizontal U/V axes and a vertical Z axis.
        Rotation and axis reflections are supported; tilt and shear are not.
        StructuredGrid inputs may have variable spacing within each axis, but
        their points must form an orthogonal rectilinear lattice.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new block model to.
    name : str
        The name of the new block model.
    compression : int, optional
        Gzip compression level passed to geoh5py; default is 2.

    Returns
    -------
    geoh5py.objects.block_model.BlockModel
        The newly created block model.

    Raises
    ------
    TypeError
        If the input is not ImageData or StructuredGrid.
    ValueError
        If the grid is not three-dimensional or its geometry cannot be
        represented by a BlockModel.

    """

    if not isinstance(vtk, (pyvista.ImageData, pyvista.StructuredGrid)):
        raise TypeError(
            "BlockModel conversion only supports pyvista.ImageData or "
            "pyvista.StructuredGrid."
        )

    if any(dimension < 2 for dimension in vtk.dimensions):
        raise ValueError("BlockModel conversion requires at least one cell in each axis.")

    if isinstance(vtk, pyvista.StructuredGrid):
        return BlockModel.create(
            workspace, name=name, compression=compression,
            **_structured_geom_to_blockmodel_args(vtk),
        )

    spacing = np.asarray(vtk.spacing, dtype=np.float64)
    origin = np.asarray(vtk.origin, dtype=np.float64)
    direction = vtk.direction_matrix
    if (
        not np.all(np.isfinite(spacing))
        or np.any(spacing == 0)
        or not np.all(np.isfinite(origin))
        or not np.all(np.isfinite(direction))
    ):
        raise ValueError("BlockModel conversion requires finite geometry and nonzero spacing.")

    angle = np.arctan2(direction[1, 0], direction[0, 0])
    rotation_matrix = xy_rotation_matrix(angle)
    # A reversed U axis is absorbed into rotation; V/Z retain their signs.
    signs = np.array(
        [1.0, np.sign(np.linalg.det(direction[:2, :2])), np.sign(direction[2, 2])]
    )
    if np.any(signs == 0) or not np.allclose(
        direction, rotation_matrix @ np.diag(signs), rtol=0, atol=1e-10
    ):
        raise ValueError(
            "BlockModel conversion requires orthonormal horizontal U/V axes and "
            "a vertical Z axis; tilted, sheared, or scaled directions are not supported."
        )

    # ImageData extents may start at nonzero indices (e.g. after cropping).
    origin = origin + direction @ (np.asarray(vtk.extent[::2]) * spacing)
    steps = spacing * signs
    u_cell_delimiters, v_cell_delimiters, z_cell_delimiters = (
        np.arange(dimension, dtype=np.float64) * step
        for dimension, step in zip(vtk.dimensions, steps)
    )
    rotation = float(np.rad2deg(angle))

    blockmodel = BlockModel.create(
        workspace,
        origin=origin,
        u_cell_delimiters=u_cell_delimiters,  # Offsets along u
        v_cell_delimiters=v_cell_delimiters,  # Offsets along v
        z_cell_delimiters=z_cell_delimiters,  # Offsets along z
        rotation=rotation,
        name=name,
        compression=compression,
    )
    return blockmodel


def vtk_to_blockmodel(
    vtk: pyvista.ImageData | pyvista.StructuredGrid, workspace: Workspace, name: str, *,
    compression: int = DEFAULT_COMPRESSION,
) -> ObjectBase:
    """Convert a PyVista grid to a ``geoh5py.objects.block_model.BlockModel``.

    This is a wrapper for ``vtk_geom_to_blockmodel`` and is intended to be the
    main entry point for geometry and data conversion.

    Parameters
    ----------
    vtk : pyvista.ImageData | pyvista.StructuredGrid
        The VTK object to convert. It must have the required dimensions for a
        block model (nU x nV x nZ). Point arrays must be converted to cell data
        explicitly before export.
    workspace : geoh5py.workspace.Workspace
        The geoh5py workspace to add the new block model to.
    name : str
        The name of the new block model.
    compression : int, optional
        Gzip compression level for geometry and data; default is 2.

    Returns
    -------
    geoh5py.objects.block_model.BlockModel
        The newly created block model.

    Raises
    ------
    TypeError
        If the input is not ImageData or StructuredGrid.
    ValueError
        If geometry or arrays cannot be represented without loss, including
        when point data is present.

    """
    if isinstance(vtk, (pyvista.ImageData, pyvista.StructuredGrid)):
        _validate_blockmodel_point_data(vtk)
    referenced = (
        _referenced_grid_metadata(vtk)
        if isinstance(vtk, (pyvista.ImageData, pyvista.StructuredGrid))
        else {}
    )
    if isinstance(vtk, (pyvista.ImageData, pyvista.StructuredGrid)):
        _validate_export_arrays(vtk, referenced, cell_only=True)
    blockmodel = vtk_geom_to_blockmodel(
        vtk=vtk, workspace=workspace, name=name, compression=compression,
    )
    blockmodel = add_grid_data_to_geoh5(
        blockmodel, vtk, compression=compression, _referenced=referenced,
        _created_from_data=True,
    )
    blockmodel = restore_entity_metadata(
        blockmodel, vtk, name=blockmodel.name if name is not None else None,
    )
    return blockmodel
