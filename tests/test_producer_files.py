"""Opt-in integration checks against locally supplied producer files."""

import os
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import pyvista as pv
from geoh5py.workspace import Workspace
from vtkmodules.vtkCommonDataModel import vtkStaticPointLocator

from geoh5vista import catalog_geoh5, read_geoh5, read_geoh5_entities, write_geoh5
from geoh5vista.converters.dispatch import geoh5wrap
from geoh5vista.io.drillhole_vtm import read_drillholes, save_drillholes

PRODUCER_OBJECTS = [
    ("points/pts_test_a.geoh5", "Points"),
    ("points/pts_test_b.geoh5", "Points"),
    ("surface/surface_a.geoh5", "Surface"),
    ("surface/surface_b.geoh5", "Surface"),
    ("grid2d/grid2d_examples.geoh5", "Grid2D"),
    ("grid2d/grid2d_test_a.geoh5", "Grid2D"),
    ("block_model/rotated_bm_test.geoh5", "BlockModel"),
    ("block_model/bm_reference_values_test.geoh5", "BlockModel"),
    ("workspace/workspace_test_file.geoh5", "Curve"),
]

PRODUCER_CHANNELS = {
    "points/pts_test_a.geoh5": "history",
    "points/pts_test_b.geoh5": "LithoCode3",
    "surface/surface_a.geoh5": "Elevation",
    "surface/surface_b.geoh5": "USGS30m",
    "grid2d/grid2d_examples.geoh5": None,
    "grid2d/grid2d_test_a.geoh5": "Bouguer Gravity",
    "block_model/rotated_bm_test.geoh5": "DENSITY",
    "block_model/bm_reference_values_test.geoh5": "geomodel",
    "workspace/workspace_test_file.geoh5": "holeid",
}


@pytest.fixture(scope="module")
def producer_assets():
    root = os.environ.get("GEOH5VISTA_PRODUCER_ASSETS")
    if not root:
        pytest.skip("Set GEOH5VISTA_PRODUCER_ASSETS to the external producer fixture directory.")
    path = Path(root)
    if not path.is_dir():
        pytest.fail(f"Producer fixture directory does not exist: {path}")
    return path


def _assert_geometry_and_arrays_equal(left, right, *, include_field_data=False):
    np.testing.assert_allclose(left.points, right.points, rtol=0, atol=1e-8)
    original, restored = left.cast_to_unstructured_grid(), right.cast_to_unstructured_grid()
    for name in ("cell_connectivity", "cell_offsets", "celltypes"):
        np.testing.assert_array_equal(getattr(original, name), getattr(restored, name))
    associations = ("point_data", "cell_data", "field_data") if include_field_data else (
        "point_data", "cell_data",
    )
    for association in associations:
        source, result = getattr(left, association), getattr(right, association)
        names = set(source.keys()) - {"_PYVISTA_USER_DICT"}
        assert names == set(result.keys()) - {"_PYVISTA_USER_DICT"}
        for name in sorted(names):
            np.testing.assert_array_equal(
                source[name], result[name], err_msg=f"{association}/{name}",
            )

    def referenced_maps(mesh):
        entries = mesh.user_dict.get("geoh5", {}).get("arrays", {})
        return {
            name: (entry["vtk_association"], entry["value_map"])
            for name, entry in entries.items()
            if entry.get("primitive_type") == "REFERENCED"
        }

    assert referenced_maps(left) == referenced_maps(right)


def _assert_composite_equal(left, right):
    if isinstance(left, pv.MultiBlock):
        assert isinstance(right, pv.MultiBlock)
        assert set(left.keys()) == set(right.keys())
        for name in left.keys():  # noqa: SIM118 - MultiBlock iterates blocks, not keys
            _assert_composite_equal(left[name], right[name])
    else:
        _assert_geometry_and_arrays_equal(left, right, include_field_data=True)


def _native_snapshot(entity, entity_type, channel):
    result = {"type": type(entity)}
    if entity_type in {"Points", "Curve", "Surface"}:
        result["vertices"] = entity.vertices.copy()
        if entity_type != "Points":
            result["cells"] = entity.cells.copy()
    else:
        result["centroids"] = entity.centroids.copy()
    if channel is not None:
        data = entity.get_data(channel)[0]
        result["association"] = data.association.name
        result["primitive"] = data.entity_type.primitive_type.name
        result["values"] = data.values.copy()
        if result["primitive"] == "REFERENCED":
            result["value_map"] = {int(key): str(value) for key, value in data.value_map.map}
    return result


def _assert_native_snapshot(source, target):
    assert target["type"] is source["type"]
    if "vertices" in source:
        np.testing.assert_allclose(target["vertices"], source["vertices"], rtol=0, atol=1e-8)
    if "cells" in source:
        np.testing.assert_array_equal(target["cells"], source["cells"])
    order = None
    if "centroids" in source:
        locator = vtkStaticPointLocator()
        locator.SetDataSet(pv.PolyData(source["centroids"]))
        locator.BuildLocator()
        order = np.fromiter(
            (locator.FindClosestPoint(point) for point in target["centroids"]),
            dtype=np.int64, count=len(target["centroids"]),
        )
        assert len(np.unique(order)) == len(source["centroids"]) == len(target["centroids"])
        np.testing.assert_allclose(
            target["centroids"], source["centroids"][order], rtol=0, atol=1e-8,
        )
    if "values" in source:
        assert target["association"] == source["association"]
        assert target["primitive"] == source["primitive"]
        expected = source["values"]
        if order is not None and source["association"] == "CELL":
            expected = expected[order]
        np.testing.assert_array_equal(target["values"], expected)
        if "value_map" in source:
            assert target["value_map"] == source["value_map"]


@pytest.mark.parametrize(("filename", "entity_type"), PRODUCER_OBJECTS)
def test_producer_object_selective_and_persisted_roundtrip(
    producer_assets, tmp_path, filename, entity_type,
):
    path = producer_assets / filename
    records = [
        item for item in catalog_geoh5(path)
        if item.entity_type == entity_type and item.conversion_supported
    ]
    assert records, f"No supported {entity_type} found in {path}"
    uid = UUID(records[0].uid)
    with Workspace(path, mode="r") as workspace:
        entity = workspace.get_entity(uid)[0]
        expected_native = _native_snapshot(entity, entity_type, PRODUCER_CHANNELS[filename])
    with Workspace(path, mode="r") as workspace:
        original = geoh5wrap(workspace.get_entity(uid)[0])

    selected = read_geoh5_entities(path, uid)[0]
    _assert_geometry_and_arrays_equal(original, selected, include_field_data=True)

    output = tmp_path / "roundtrip.geoh5"
    write_geoh5(original, output, entity_name="roundtrip")
    with Workspace(output, mode="r") as workspace:
        entity = workspace.get_entity("roundtrip")[0]
        _assert_native_snapshot(
            expected_native, _native_snapshot(entity, entity_type, PRODUCER_CHANNELS[filename]),
        )
        display = original.user_dict["geoh5"]["display"]
        assert entity.visible == display["visible"]
        assert list(entity.visual_parameters.colour) == display["colour"]
    restored = read_geoh5(output)["roundtrip"]
    _assert_geometry_and_arrays_equal(original, restored)


@pytest.mark.parametrize("filename", ["drillholes/dh_test_a.geoh5", "drillholes/dh_test_b.geoh5"])
def test_producer_drillhole_selective_and_vtm_roundtrip(producer_assets, tmp_path, filename):
    path = producer_assets / filename
    records = [
        item for item in catalog_geoh5(path)
        if item.entity_type == "ConcatenatedDrillhole" and item.conversion_supported
    ][:3]
    assert len(records) == 3
    with Workspace(path, mode="r") as workspace:
        for record in records:
            uid = UUID(record.uid)
            direct = geoh5wrap(workspace.get_entity(uid)[0])
            selected = read_geoh5_entities(path, uid)[0]
            _assert_composite_equal(direct, selected)
            output = tmp_path / f"{uid}.vtm"
            save_drillholes(direct, output)
            _assert_composite_equal(direct, read_drillholes(output))
