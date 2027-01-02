"""Geoh5 file export orchestration and batch preflight.

Known unsupported inputs are checked before the destination is opened.
Conversion itself is not transactional; later failures can leave earlier
entities in the destination.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pyvista
from geoh5py.workspace.workspace import Workspace

from ..converters.arrays import (
    DEFAULT_COMPRESSION,
    _ordinary_referenced_metadata,
    _referenced_grid_metadata,
    _validate_blockmodel_point_data,
    _validate_complex_arrays,
    _validate_export_arrays,
    _validate_grid2d_point_data,
    _validate_points_cell_data,
)
from ..converters.blockmodel import vtk_to_blockmodel
from ..converters.dispatch import (
    _resolve_vtk_converter,
    _validate_mixed_cell_policy,
    vtkwrap,
)
from ..converters.grid2d import vtk_to_grid2d
from ..converters.metadata import _is_drillhole_component, _read_user_dict
from ..converters.points import vtk_to_points
from ..converters.surface import vtk_to_surface

__all__ = ("vtk_to_entities", "write_geoh5")

_LOGGER = logging.getLogger(__name__)


def vtk_to_entities(
    data: list[pyvista.DataSet] | pyvista.MultiBlock | pyvista.DataSet,
) -> list[pyvista.DataSet]:
    """Normalize a dataset, list, or nested MultiBlock to a list of datasets.

    MultiBlocks are flattened using PyVista's recursive iterator. A supplied
    list is returned unchanged; its elements are not validated here.
    Unsupported outer input types raise ``TypeError``.
    """
    if isinstance(data, pyvista.MultiBlock):
        # Iterate blocks: names may repeat, and looking them up is slow.
        return list(data.recursive_iterator())
    elif isinstance(data, pyvista.DataSet):
        return [data]
    elif isinstance(data, list):
        return data
    else:
        raise TypeError("Unsupported data type.")


def _get_entity_name(
    item: pyvista.DataSet, index: int, entity_name: str | None,
) -> str:
    """Determine the name for a geoh5 entity."""
    if entity_name:
        return entity_name
    user_dict = _read_user_dict(item)
    display = user_dict.get("geoh5", {}).get("display", {})
    if "name" in display:
        return display["name"]
    if "gh5_name" in user_dict:
        return user_dict["gh5_name"]
    name = f"{item.__class__.__name__}_{index}"
    _LOGGER.warning("Object name not found. Using default name: %s", name)
    return name


def write_geoh5(
    data: list[pyvista.DataSet] | pyvista.MultiBlock | pyvista.DataSet,
    workspace_path: str | Path,
    entity_name: str | None = None,
    *,
    compression: int = DEFAULT_COMPRESSION,
    mixed_cell_policy: Literal["reject", "first"] = "reject",
) -> None:
    """Add supported PyVista datasets to a new or existing geoh5 workspace.

    Float32 coordinates retain their existing values; lost precision cannot be
    recovered by writing them as float64. Mixed-cell datasets are rejected
    unless ``mixed_cell_policy="first"`` explicitly selects only cells
    matching the first cell's type.

    ``data`` may be a dataset, a list, or a MultiBlock; nested MultiBlocks are
    flattened. A nonempty ``entity_name`` overrides dataset names.
    The input datasets are not modified. Drillhole composites cannot be exported.
    Complex point and cell arrays are rejected instead of losing their imaginary parts.

    ``compression`` is the gzip level for new geometry and data, from 0 (none)
    to 9. Higher levels write more slowly and can give smaller files.
    Known unsupported inputs are preflighted before opening the destination.
    Other conversion failures propagate, and entities written earlier in the
    same call may already have been added to the workspace.

    Parameters
    ----------
    data : pyvista.DataSet, list of pyvista.DataSet, or pyvista.MultiBlock
        Dataset or collection of datasets to export.
    workspace_path : str or pathlib.Path
        Destination geoh5 file. Existing workspaces are appended to; a
        missing workspace is created.
    entity_name : str or None, optional
        A nonempty name overrides the name of each created entity. Otherwise use stored
        display metadata, a legacy name, or a generated fallback.
    compression : int, optional
        Gzip level from 0 to 9; default is 2.
    mixed_cell_policy : {"reject", "first"}, optional
        Reject mixed cell types by default or explicitly retain the first type.

    Raises
    ------
    TypeError
        If the data input or one of its items has an unsupported type, or
        geoh5 metadata is malformed.
    ValueError
        If the compression, policy, or input data cannot be exported safely.
    RuntimeError
        If a dataset or cell type has no registered converter.
    """
    if type(compression) is not int or not 0 <= compression <= 9:
        raise ValueError("compression must be an integer from 0 to 9.")
    _validate_mixed_cell_policy(mixed_cell_policy)
    data_list = vtk_to_entities(data)
    for index, item in enumerate(data_list):
        if not isinstance(item, pyvista.DataSet):
            raise TypeError(
                f"Item {index} is a {type(item).__name__}; expected a PyVista dataset."
            )
    if any(_is_drillhole_component(item) for item in data_list):
        raise ValueError(
            "Drillhole composite export is not supported. Use an explicit merged "
            "representation to export line geometry as curves."
        )
    for item in data_list:
        _validate_complex_arrays(item)
        converter = _resolve_vtk_converter(item, mixed_cell_policy)
        if converter is vtk_to_blockmodel:
            referenced = _referenced_grid_metadata(item)
            _validate_blockmodel_point_data(item)
            _validate_export_arrays(item, referenced, cell_only=True)
        else:
            referenced = _ordinary_referenced_metadata(
                item, surface=converter is vtk_to_surface,
            )
            if converter is vtk_to_points:
                _validate_points_cell_data(item)
            elif converter is vtk_to_grid2d:
                _validate_grid2d_point_data(item)
            _validate_export_arrays(item, referenced)
    workspace_exists = Path(workspace_path).exists()
    status = "exists. Adding data." if workspace_exists else "Creating new workspace."
    _LOGGER.info("Workspace %s %s", workspace_path, status)
    with Workspace(workspace_path) if workspace_exists else Workspace.create(
        workspace_path
    ) as wp:
        for index, item in enumerate(data_list):
            name = _get_entity_name(item, index, entity_name)
            vtkwrap(
                data=item, workspace_path=wp, name=name, compression=compression,
                mixed_cell_policy=mixed_cell_policy,
            )
