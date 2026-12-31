"""Geoh5 file export orchestration."""

from __future__ import annotations

from pathlib import Path

import pyvista
from geoh5py.workspace.workspace import Workspace

from ..converters.arrays import (
    DEFAULT_COMPRESSION,
    _ordinary_referenced_metadata,
    _referenced_grid_metadata,
)
from ..converters.dispatch import vtkwrap
from ..converters.metadata import _read_user_dict

__all__ = ("vtk_to_entities", "write_geoh5")

def vtk_to_entities(
    data: list[pyvista.DataSet] | pyvista.MultiBlock | pyvista.DataSet,
) -> list[pyvista.DataSet]:
    """Ensure that data is a list of pyvista DataSet objects."""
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
    print(f"Object name not found. Using default name: {name}")
    return name


def write_geoh5(
    data: list[pyvista.DataSet] | pyvista.MultiBlock | pyvista.DataSet,
    workspace_path: str | Path,
    entity_name: str | None = None,
    *,
    compression: int = DEFAULT_COMPRESSION,
) -> None:
    """Add supported PyVista datasets to a new or existing geoh5 workspace.

    Float32 coordinates retain their existing values; lost precision cannot be
    recovered by writing them as float64. For mixed-cell datasets, only cells
    matching the first cell's type are exported.

    ``data`` may be a dataset, a list, or a MultiBlock; nested MultiBlocks are
    flattened. ``entity_name`` overrides dataset names when supplied.
    The input datasets are not modified. Drillhole composites cannot be exported.
    Complex point and cell arrays are rejected instead of losing their imaginary parts.

    ``compression`` is the gzip level for new geometry and data, from 0 (none)
    to 9. Higher levels write more slowly and can give smaller files.
    Conversion failures propagate, and entities written earlier in the same
    call may already have been added to the workspace.
    """
    if type(compression) is not int or not 0 <= compression <= 9:
        raise ValueError("compression must be an integer from 0 to 9.")
    data_list = vtk_to_entities(data)
    if any(_read_user_dict(item).get("geoh5", {}).get("drillhole", {}).get("role")
           in ("collar", "trace", "intervals", "points") for item in data_list):
        raise ValueError(
            "Drillhole composite export is not supported. Use an explicit merged "
            "representation to export line geometry as curves."
        )
    for item in data_list:
        cell_type = item.get_cell(0).type.name if item.n_cells else ""
        if cell_type in ("VOXEL", "HEXAHEDRON"):
            _referenced_grid_metadata(item)
        else:
            _ordinary_referenced_metadata(item, surface=cell_type == "TRIANGLE")
    workspace_exists = Path(workspace_path).exists()
    status = "exists. Adding data." if workspace_exists else "Creating new workspace."
    print(f"Workspace {workspace_path} {status}")
    with Workspace(workspace_path) if workspace_exists else Workspace.create(
        workspace_path
    ) as wp:
        for index, item in enumerate(data_list):
            name = _get_entity_name(item, index, entity_name)
            vtkwrap(data=item, workspace_path=wp, name=name, compression=compression)
