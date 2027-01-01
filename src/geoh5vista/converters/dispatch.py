"""Dispatch conversions and assemble visualization blocks.

Read dispatch follows the lightweight registry; write dispatch is a separate
dataset/cell-type table. A registered reader does not imply write support.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Literal

import pyvista
from geoh5py.groups.drillhole import DrillholeGroup
from geoh5py.objects.drillhole import Drillhole
from geoh5py.objects.object_base import ObjectBase
from geoh5py.workspace.workspace import Workspace

from ..io._visibility import entity_visibility, visibility_cache
from .arrays import (
    DEFAULT_COMPRESSION,
    _object_metadata,
    _validate_complex_arrays,
    _validate_object_arrays_preserved,
)
from .blockmodel import vtk_to_blockmodel
from .curve import vtk_to_curve
from .drillholes import drillhole_to_vtk, drillholes_to_vtk
from .grid2d import vtk_to_grid2d
from .metadata import _read_user_dict, _unique_name
from .points import vtk_to_points
from .registry import CONVERTERS
from .surface import vtk_to_surface

__all__ = (
    "GEOH5WRAPPERS",
    "VTKWRAPPERS",
    "entities_to_vtk",
    "geoh5wrap",
    "vtkwrap",
)


def geoh5wrap(
    data: ObjectBase | DrillholeGroup | None,
    *,
    referenced_labels: bool = False,
) -> pyvista.DataSet | pyvista.MultiBlock | None:
    """Wrap a geoh5py data object as a PyVista data object.

    This is the primary function that an end user will harness. It takes
    any supported geoh5py object and returns its PyVista representation with
    supported data transferred. See the conversion reference for limitations.

    Parameters
    ----------
    data : geoh5py.objects.object_base.ObjectBase, DrillholeGroup, or None
        A supported native object or drillhole group. ``None`` passes through.
    referenced_labels : bool, optional
        Expand referenced codes into text arrays for supported objects. Default is False.

    Returns
    -------
    pyvista.DataSet, pyvista.MultiBlock, or None
        The converted representation, or ``None`` for a ``None`` input.

    Raises
    ------
    RuntimeError
        If the data object type is not supported.

    """
    if data is None:
        return None
    else:
        key = data.__class__.__name__  # get the class name
        converter = GEOH5WRAPPERS.get(key)
        if converter is None:
            raise RuntimeError(f"Data of type ({key}) is not  currently supported.")
        if key in {"BlockModel", "Points", "Curve", "Surface", "Grid2D"}:
            return converter(data, referenced_labels=referenced_labels)
        return converter(data)


@visibility_cache()
def entities_to_vtk(
    entity_list: list[ObjectBase | DrillholeGroup], *,
    drillhole_representation: Literal["composite", "merged"] = "composite",
    curve_tolerance: float = 0.01, load_only_visible: bool = False,
    referenced_labels: bool = False,
) -> pyvista.MultiBlock:
    """Convert a list of geoh5py entities to a ``pyvista.MultiBlock`` object.

    Visible-only filtering uses each entity's stored checkbox, with missing
    attributes defaulting to True, independently of view records and ancestors.

    Parameters
    ----------
    entity_list : list
        A list of geoh5py entities to convert.
    drillhole_representation : {"composite", "merged"}, optional
        Preserve individual drillhole components by default, or request a
        merged line visualization subject to its compatibility restrictions.
    curve_tolerance : float, optional
        Maximum drillhole circular-arc chord error in workspace distance units;
        default is 0.01.
    load_only_visible : bool, optional
        Skip entities whose own stored visibility checkbox is false.
    referenced_labels : bool, optional
        Expand referenced codes into text arrays for supported objects. Default is False.

    Returns
    -------
    pyvista.MultiBlock
        Converted entities in input order. Duplicate names are made unique;
        drillhole groups can introduce nested blocks.

    """
    data = pyvista.MultiBlock()
    # MultiBlock.keys() rebuilds the whole name list on every call.
    names = set()
    for item in entity_list:
        if load_only_visible and not entity_visibility(item):
            continue
        if isinstance(item, DrillholeGroup):
            e = drillholes_to_vtk(
                item, representation=drillhole_representation,
                curve_tolerance=curve_tolerance, load_only_visible=load_only_visible,
            )
        elif isinstance(item, Drillhole):
            e = drillhole_to_vtk(
                item, curve_tolerance=curve_tolerance, representation=drillhole_representation,
            )
        else:
            e = geoh5wrap(item, referenced_labels=referenced_labels)
        if e is not None:
            name = _unique_name(names, e.user_dict["geoh5"]["display"]["name"], str(item.uid))
            names.add(name)
            data.append(e, name=name)
    return data


GEOH5WRAPPERS = {
    name: getattr(import_module(f".{module}", __package__), function)
    for name, (module, function) in CONVERTERS.items()
}


def vtkwrap(
        data: pyvista.DataSet | None,
        workspace_path: Workspace,
        name: str | None = None,
        *,
        compression: int = DEFAULT_COMPRESSION,
        mixed_cell_policy: Literal["reject", "first"] = "reject",
) -> ObjectBase | None:
    """Convert a supported PyVista dataset to a geoh5 entity.

    The entity is added to the caller-owned open ``workspace_path`` workspace.
    Use ``write_geoh5`` for file paths. Mixed-cell datasets are rejected by
    default. Set ``mixed_cell_policy="first"`` to retain only cells matching
    the first cell's type.
    ``None`` is returned unchanged after validating the policy. Drillhole
    composites are not supported.

    Unsupported dataset and cell types raise ``RuntimeError``; errors from the
    selected converter propagate to the caller. Complex point and cell arrays
    are rejected before any mixed-cell filtering.

    Parameters
    ----------
    data : pyvista.DataSet or None
        Dataset to convert, or ``None`` to return unchanged.
    workspace_path : geoh5py.workspace.Workspace
        An open, caller-owned workspace; despite the name, not a file path.
    name : str or None, optional
        Name passed to the selected converter.
    compression : int, optional
        Gzip compression level for written geometry and data; default is 2.
    mixed_cell_policy : {"reject", "first"}, optional
        Reject mixed cell types, or explicitly retain only the first type.

    Returns
    -------
    geoh5py.objects.object_base.ObjectBase or None
        The created entity, or ``None`` for a ``None`` input.

    Raises
    ------
    TypeError
        If a non-``None`` input is given without a Workspace object.
    ValueError
        If the policy, input arrays, or selected representation is invalid.
    RuntimeError
        If the dataset or its cell type has no registered converter.
    """
    _validate_mixed_cell_policy(mixed_cell_policy)
    if data is None:
        return None
    if not isinstance(workspace_path, Workspace):
        raise TypeError("vtkwrap requires an open Workspace; use write_geoh5 for file paths.")
    if isinstance(data, pyvista.MultiBlock) or (
        _read_user_dict(data).get("geoh5", {}).get("drillhole", {}).get("role")
        in ("collar", "trace", "intervals", "points")
    ):
        raise ValueError("Drillhole composite export is not supported.")
    _validate_complex_arrays(data)
    object_arrays = _object_metadata(data)
    converter = _resolve_vtk_converter(data, mixed_cell_policy)
    # The resolver already rejects mixed cells under the default policy.
    if (
        mixed_cell_policy == "first"
        and not isinstance(data, pyvista.PointSet)
        and len(data.distinct_cell_types) > 1
    ):
        cell_type = data.get_cell(0).type
        original = data
        # extract_cells_by_type rounds PolyData points to float32.
        is_polydata = isinstance(data, pyvista.PolyData)
        grid = data.cast_to_unstructured_grid()
        data = grid.extract_cells(
            grid.celltypes == cell_type, pass_cell_ids=False, pass_point_ids=False,
        )
        if is_polydata:
            data = data.extract_surface(
                pass_pointid=False, pass_cellid=False, algorithm="dataset_surface",
            )
        _validate_object_arrays_preserved(original, data, object_arrays)
    return converter(data, workspace_path, name=name, compression=compression)


def _validate_mixed_cell_policy(policy: str) -> None:
    if policy not in ("reject", "first"):
        raise ValueError("mixed_cell_policy must be 'reject' or 'first'.")


def _reject_mixed_cell_types(data: pyvista.DataSet, policy: str) -> None:
    if policy == "reject" and len(data.distinct_cell_types) > 1:
        raise ValueError(
            "Mixed-cell datasets cannot be exported without dropping cells; "
            "set mixed_cell_policy='first' to explicitly export only the first cell type."
        )


def _resolve_vtk_converter(
    data: pyvista.DataSet, mixed_cell_policy: str,
) -> Callable[..., ObjectBase | None]:
    _reject_mixed_cell_types(data, mixed_cell_policy)
    if isinstance(data, pyvista.PointSet):
        key = "PointSet"
    else:
        if not data.n_cells:
            raise RuntimeError(f"Data of type ({data.__class__.__name__}) has no cells.")
        key = f"{data.__class__.__name__}_{data.get_cell(0).type.name}"
    try:
        return VTKWRAPPERS[key]
    except KeyError:
        raise RuntimeError(f"Data of type ({key}) is not currently supported.") from None


VTKWRAPPERS = {
    ## key is combination of VTK class and cell type
    ## Basic entities
    "PointSet": vtk_to_points,
    "PolyData_1": vtk_to_points,
    "PolyData_VERTEX": vtk_to_points,
    "PolyData_2": vtk_to_points,
    "PolyData_POLY_VERTEX": vtk_to_points,
    "PolyData_3": vtk_to_curve,
    "PolyData_LINE": vtk_to_curve,
    "UnstructuredGrid_3": vtk_to_curve,
    "UnstructuredGrid_LINE": vtk_to_curve,
    "PolyData_4": vtk_to_curve,
    "PolyData_POLY_LINE": vtk_to_curve,
    "UnstructuredGrid_4": vtk_to_curve,
    "UnstructuredGrid_POLY_LINE": vtk_to_curve,
    "PolyData_5": vtk_to_surface,
    "PolyData_TRIANGLE": vtk_to_surface,
    "UnstructuredGrid_5": vtk_to_surface,
    "UnstructuredGrid_TRIANGLE": vtk_to_surface,
    ## Grid entities
    "ImageData_8": vtk_to_grid2d,
    "ImageData_PIXEL": vtk_to_grid2d,
    ## Volume entities
    "ImageData_12": vtk_to_blockmodel,
    "ImageData_VOXEL": vtk_to_blockmodel,
    "StructuredGrid_12": vtk_to_blockmodel,
    "StructuredGrid_HEXAHEDRON": vtk_to_blockmodel,
}
