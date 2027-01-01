"""Persisted native-to-PyVista-to-native round trips with independent oracles."""

import numpy as np
import pytest
import pyvista as pv
from geoh5py.groups import ContainerGroup
from geoh5py.objects import BlockModel, Curve, Grid2D, Points, Surface
from geoh5py.workspace import Workspace

from geoh5vista import read_geoh5, read_geoh5_entities, write_geoh5

VERTICES = np.array([
    [650000.125, 5500000.25, 1000.5],
    [650003.25, 5500001.5, 1002.],
    [650001.5, 5500005.75, 1003.25],
    [650007., 5500004.25, 999.5],
])
VALUE_MAP = {0: "Unknown", 1: "Granite", 2: "Schist", 7: "Unused"}


def _create_native(workspace, kind):
    if kind == "points":
        return Points.create(workspace, name="source", vertices=VERTICES.copy())
    if kind == "curve":
        return Curve.create(
            workspace, name="source", vertices=VERTICES.copy(),
            cells=np.array([[0, 2], [2, 1], [1, 3]]),
        )
    if kind == "surface":
        return Surface.create(
            workspace, name="source", vertices=VERTICES.copy(),
            cells=np.array([[0, 2, 1], [1, 2, 3]]),
        )
    if kind == "grid2d":
        return Grid2D.create(
            workspace, name="source", origin=tuple(VERTICES[0]), rotation=31., dip=23.,
            u_count=2, v_count=3, u_cell_size=-3., v_cell_size=5.,
        )
    if kind in {"uniform", "variable"}:
        return BlockModel.create(
            workspace, name="source", origin=tuple(VERTICES[0]), rotation=31.,
            u_cell_delimiters=np.array([9., 7., 5.] if kind == "uniform" else [9., 7., 3.]),
            v_cell_delimiters=np.array([-5., -2., 1., 4.]),
            z_cell_delimiters=np.array([4., 1., -2.]),
        )
    raise ValueError(f"Unknown kind: {kind}")


def _add_observations(entity, kind):
    associations = []
    if kind in {"points", "curve", "surface"}:
        associations.append(("VERTEX", entity.n_vertices))
    if kind != "points":
        associations.append(("CELL", entity.n_cells))
    for association, count in associations:
        prefix = association.lower()
        grade = np.arange(count, dtype=float) * 1.25 + 0.125
        grade[0] = np.nan
        entity.add_data({
            f"{prefix}_id": {
                "association": association, "values": np.arange(count, dtype=np.int32),
            },
            f"{prefix}_grade": {"association": association, "values": grade},
            f"{prefix}_flag": {
                "association": association, "type": "BOOLEAN",
                "values": np.arange(count) % 3 == 1,
            },
            f"{prefix}_rock": {
                "association": association, "type": "REFERENCED",
                "values": np.arange(count, dtype=np.uint32) % 3, "value_map": VALUE_MAP,
            },
        })
        if kind != "surface":
            colours = (np.arange(count * 4).reshape(count, 4) * 3).astype(np.uint8)
            entity.add_data({
                f"{prefix}_colour": {
                    "association": association, "type": "COLOUR", "values": colours,
                },
            })
    entity.add_data({
        "object_value": {
            "association": "OBJECT", "type": "INTEGER", "values": np.array([43, -9]),
        },
    })
    entity.visible = False
    entity.add_default_visual_parameters().colour = [17, 81, 203]


def _snapshot(entity, kind):
    result = {
        "type": type(entity),
        "visible": entity.visible,
        "colour": list(entity.visual_parameters.colour),
        "object_value": entity.get_data("object_value")[0].values.copy(),
        "object_association": entity.get_data("object_value")[0].association.name,
        "object_primitive": entity.get_data("object_value")[0].entity_type.primitive_type.name,
    }
    if kind in {"points", "curve", "surface"}:
        result["vertices"] = entity.vertices.copy()
        if kind != "points":
            result["cells"] = entity.cells.copy()
    else:
        result["centroids"] = entity.centroids.copy()
    for association in ("VERTEX", "CELL"):
        prefix = association.lower()
        if not entity.get_data(f"{prefix}_id"):
            continue
        channels = {}
        suffixes = ["id", "grade", "flag", "rock"]
        if kind != "surface":
            suffixes.append("colour")
        for suffix in suffixes:
            data = entity.get_data(f"{prefix}_{suffix}")[0]
            values = data.values
            channels[suffix] = (
                np.column_stack([values[band] for band in ("r", "g", "b", "a")])
                if suffix == "colour" else values.copy()
            )
            channels[f"{suffix}_association"] = data.association.name
            channels[f"{suffix}_primitive"] = data.entity_type.primitive_type.name
            if suffix == "rock":
                channels["primitive"] = data.entity_type.primitive_type.name
                channels["value_map"] = {int(key): str(value) for key, value in data.value_map.map}
        result[prefix] = channels
    return result


def _assert_snapshot(actual, expected):
    assert actual["type"] is expected["type"]
    assert actual["visible"] == expected["visible"]
    assert actual["colour"] == expected["colour"]
    assert actual["object_association"] == expected["object_association"] == "OBJECT"
    assert actual["object_primitive"] == expected["object_primitive"] == "INTEGER"
    np.testing.assert_array_equal(actual["object_value"], expected["object_value"])
    if "vertices" in expected:
        np.testing.assert_allclose(actual["vertices"], expected["vertices"], rtol=0, atol=1e-8)
    if "cells" in expected:
        np.testing.assert_array_equal(actual["cells"], expected["cells"])
    for prefix in ("vertex", "cell"):
        if prefix not in expected:
            assert prefix not in actual
            continue
        left, right = actual[prefix], expected[prefix]
        left_order, right_order = np.argsort(left["id"]), np.argsort(right["id"])
        np.testing.assert_array_equal(left["id"][left_order], right["id"][right_order])
        suffixes = ["id", "grade", "flag", "rock"]
        if "colour" in right:
            suffixes.append("colour")
        for suffix in suffixes:
            assert left[f"{suffix}_association"] == right[f"{suffix}_association"]
            np.testing.assert_array_equal(left[suffix][left_order], right[suffix][right_order])
        for suffix in ("id", "grade"):
            assert left[f"{suffix}_primitive"] == right[f"{suffix}_primitive"]
        if "colour" in right:
            assert left["colour_primitive"] == right["colour_primitive"] == "COLOUR"
        assert right["flag_primitive"] == "BOOLEAN"
        assert left["flag_primitive"] == "INTEGER"
        assert left["primitive"] == right["primitive"] == "REFERENCED"
        assert left["value_map"] == right["value_map"] == VALUE_MAP
        if prefix == "cell" and "centroids" in expected:
            np.testing.assert_allclose(
                actual["centroids"][left_order], expected["centroids"][right_order],
                rtol=0, atol=1e-8,
            )


def _assert_mesh_matches_source(mesh, expected):
    if "vertices" in expected:
        np.testing.assert_allclose(mesh.points, expected["vertices"], rtol=0, atol=1e-8)
    if "cells" in expected:
        assert mesh.n_cells == len(expected["cells"])
        for index, cell in enumerate(expected["cells"]):
            np.testing.assert_array_equal(mesh.get_cell(index).point_ids, cell)
    for prefix, association in (("vertex", "point_data"), ("cell", "cell_data")):
        if prefix not in expected:
            continue
        arrays = getattr(mesh, association)
        ids = np.asarray(arrays[f"{prefix}_id"])
        order = np.argsort(ids)
        native = expected[prefix]
        native_order = np.argsort(native["id"])
        suffixes = ["id", "grade", "flag", "rock"]
        if "colour" in native:
            suffixes.append("colour")
        for suffix in suffixes:
            np.testing.assert_array_equal(
                arrays[f"{prefix}_{suffix}"][order], native[suffix][native_order],
            )
        assert arrays[f"{prefix}_flag"].dtype == np.bool_
        entry = mesh.user_dict["geoh5"]["arrays"][f"{prefix}_rock"]
        assert entry["association"] == prefix.upper()
        assert entry["value_map"] == {str(key): value for key, value in VALUE_MAP.items()}
        if prefix == "cell" and "centroids" in expected:
            np.testing.assert_allclose(
                mesh.cell_centers().points[order], expected["centroids"][native_order],
                rtol=0, atol=1e-8,
            )


@pytest.mark.parametrize("kind", ["points", "curve", "surface", "grid2d", "uniform", "variable"])
@pytest.mark.parametrize("reader", ["full", "selective"])
def test_native_public_roundtrip_preserves_semantics(tmp_path, kind, reader):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as workspace:
        entity = _create_native(workspace, kind)
        _add_observations(entity, kind)
        uid = entity.uid
    with Workspace(source, mode="r") as workspace:
        expected = _snapshot(workspace.get_entity(uid)[0], kind)

    mesh = (
        read_geoh5(source)["source"]
        if reader == "full" else read_geoh5_entities(source, uid)[0]
    )
    if kind == "uniform":
        assert isinstance(mesh, pv.ImageData)
    if kind == "variable":
        assert isinstance(mesh, pv.StructuredGrid)
    assert mesh.user_dict["geoh5"]["display"] == {
        "name": "source", "visible": False, "colour": [17, 81, 203],
    }
    np.testing.assert_array_equal(mesh.field_data["object_value"], expected["object_value"])
    _assert_mesh_matches_source(mesh, expected)

    target = tmp_path / "target.geoh5"
    write_geoh5(mesh, target, entity_name="copy")
    with Workspace(target, mode="r") as workspace:
        copied = workspace.get_entity("copy")[0]
        assert copied is not None
        _assert_snapshot(_snapshot(copied, kind), expected)


def test_native_workspace_with_duplicate_names_keeps_each_objects_data(tmp_path):
    source = tmp_path / "workspace.geoh5"
    with Workspace.create(source) as workspace:
        first = ContainerGroup.create(workspace, name="first")
        second = ContainerGroup.create(workspace, name="second")
        points = Points.create(
            workspace, parent=first, name="duplicate", vertices=VERTICES[:3].copy(),
        )
        curve = Curve.create(
            workspace, parent=second, name="duplicate", vertices=VERTICES.copy(),
            cells=np.array([[0, 2], [2, 1], [1, 3]]),
        )
        points.add_data({
            "sample": {"association": "VERTEX", "values": np.array([11, 12, 13])},
        })
        curve.add_data({"sample": {"association": "CELL", "values": np.array([21, 22, 23])}})

    mesh = read_geoh5(source)
    target = tmp_path / "copy.geoh5"
    write_geoh5(mesh, target)
    with Workspace(target, mode="r") as workspace:
        objects = [entity for entity in workspace.objects if isinstance(entity, (Points, Curve))]
        assert len(objects) == 2
        point = next(entity for entity in objects if type(entity) is Points)
        line = next(entity for entity in objects if type(entity) is Curve)
        assert len({point.name, line.name}) == 2
        np.testing.assert_array_equal(point.vertices, VERTICES[:3])
        np.testing.assert_array_equal(line.vertices, VERTICES)
        np.testing.assert_array_equal(line.cells, [[0, 2], [2, 1], [1, 3]])
        for entity, association, values in (
            (point, "VERTEX", [11, 12, 13]), (line, "CELL", [21, 22, 23]),
        ):
            data = entity.get_data("sample")[0]
            assert data.association.name == association
            np.testing.assert_array_equal(data.values, values)


@pytest.mark.parametrize("mutation", ["value", "association", "cell-order", "connectivity"])
def test_native_snapshot_comparison_detects_corruption(tmp_path, mutation):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as workspace:
        entity = _create_native(workspace, "surface")
        _add_observations(entity, "surface")
        uid = entity.uid
    with Workspace(source, mode="r") as workspace:
        entity = workspace.get_entity(uid)[0]
        expected = _snapshot(entity, "surface")
    target = tmp_path / "target.geoh5"
    write_geoh5(read_geoh5(source)["source"], target, entity_name="copy")
    with Workspace(target, mode="r") as workspace:
        actual = _snapshot(workspace.get_entity("copy")[0], "surface")
    _assert_snapshot(actual, expected)
    if mutation == "value":
        actual["vertex"]["grade"][1] += 1
    elif mutation == "association":
        actual["vertex"]["rock_association"] = "CELL"
    elif mutation == "cell-order":
        actual["cell"]["rock"] = actual["cell"]["rock"][::-1]
    else:
        actual["cells"][0, 0] = actual["cells"][0, 1]
    with pytest.raises(AssertionError):
        _assert_snapshot(actual, expected)
