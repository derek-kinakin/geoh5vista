"""Tests for the data module."""

from pathlib import Path

import numpy as np
import pytest
import pyvista
from geoh5py.objects.block_model import BlockModel
from geoh5py.objects.curve import Curve
from geoh5py.objects.points import Points
from geoh5py.workspace import Workspace

from geoh5vista.converters.arrays import (
    add_data_to_geoh5,
    add_grid_data_to_geoh5,
    create_value_map,
    get_data_type,
    get_vtk_array_association,
    uncached_data_reads,
)
from geoh5vista.converters.blockmodel import blockmodel_to_vtk
from geoh5vista.converters.dispatch import vtkwrap
from geoh5vista.converters.metadata import (
    add_entity_metadata,
    restore_entity_metadata,
)
from geoh5vista.converters.points import points_to_vtk, vtk_to_points
from geoh5vista.io.readers import read_geoh5
from geoh5vista.io.writers import write_geoh5

VERTICES = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)


def test_generic_blockmodel_writer_rejects_before_mutation(tmp_path):
    path = tmp_path / "block.geoh5"
    mesh = pyvista.ImageData(dimensions=(3, 4, 3))
    mesh.cell_data["values"] = np.arange(mesh.n_cells, dtype=np.int32)
    with Workspace.create(path) as ws:
        target = BlockModel.create(
            ws, name="model", u_cell_delimiters=np.arange(3.),
            v_cell_delimiters=np.arange(4.), z_cell_delimiters=np.arange(3.),
        )
        with pytest.raises(TypeError, match="add_grid_data_to_geoh5"):
            add_data_to_geoh5(target, mesh)
        assert not target.get_data("values")
        add_grid_data_to_geoh5(target, mesh)
    with Workspace(path, mode="r") as ws:
        restored = blockmodel_to_vtk(ws.get_entity("model")[0])
        np.testing.assert_array_equal(restored.cell_data["values"], mesh.cell_data["values"])


@pytest.mark.parametrize("grid", [False, True])
def test_direct_conversion_preserves_in_place_cached_float_edits(tmp_path: Path, grid: bool):
    path = tmp_path / "source.geoh5"
    with Workspace.create(path) as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            count, association = 8, "CELL"
        else:
            target = Points.create(ws, vertices=VERTICES)
            count, association = len(VERTICES), "VERTEX"
        target.add_data({"values": {"association": association, "values": np.full(count, 5.)}})
        uid = target.uid
    with Workspace(path, mode="r") as ws:
        target = ws.get_entity(uid)[0]
        data = target.get_data("values")[0]
        data.values[0] = 42.
        mesh = blockmodel_to_vtk(target) if grid else points_to_vtk(target)
        actual = mesh.cell_data["values"] if grid else mesh.point_data["values"]
        expected = np.full(count, 5.)
        expected[0] = 42.
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("grid", [False, True])
def test_wide_integer_preflight_does_not_modify_existing_entity(tmp_path, grid):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays = mesh.cell_data
            convert = add_grid_data_to_geoh5
            count = mesh.n_cells
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays = mesh.point_data
            convert = add_data_to_geoh5
            count = mesh.n_points
        arrays["good"] = np.ones(count, dtype=np.int32)
        arrays["wide"] = np.full(count, 2**31, dtype=np.int64)
        with pytest.raises(ValueError, match=r"wide.*signed 32-bit"):
            convert(target, mesh)
        assert not target.get_data("good")
        assert not target.get_data("wide")


@pytest.mark.parametrize("grid", [False, True])
def test_text_preflight_does_not_modify_existing_entity(tmp_path, grid):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays, convert, count = mesh.cell_data, add_grid_data_to_geoh5, mesh.n_cells
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays, convert, count = mesh.point_data, add_data_to_geoh5, mesh.n_points
        arrays["good"] = np.ones(count, dtype=np.int32)
        arrays["labels"] = np.resize(["A", "a"], count)

        with pytest.raises(ValueError, match=r"labels.*case-insensitively"):
            convert(target, mesh)

        assert not target.get_data("good")
        assert not target.get_data("labels")


@pytest.mark.parametrize("grid", [False, True])
def test_existing_channel_name_collision_does_not_add_earlier_channels(tmp_path, grid):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays, convert, count, association = (
                mesh.cell_data, add_grid_data_to_geoh5, mesh.n_cells, "CELL"
            )
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays, convert, count, association = (
                mesh.point_data, add_data_to_geoh5, mesh.n_points, "VERTEX"
            )
        original = np.full(count, 7.)
        target.add_data({"vector_0": {"association": association, "values": original}})
        arrays["good"] = np.ones(count)
        arrays["vector"] = np.ones((count, 2))

        with pytest.raises(ValueError, match=r"vector_0.*already exists"):
            convert(target, mesh)

        assert not target.get_data("good")
        np.testing.assert_array_equal(target.get_data("vector_0")[0].values, original)
        assert not target.get_data("vector_1")


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("prevalidated", [False, True])
def test_invalid_object_array_does_not_modify_existing_entity(tmp_path, grid, prevalidated):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays, convert, count = mesh.cell_data, add_grid_data_to_geoh5, mesh.n_cells
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays, convert, count = mesh.point_data, add_data_to_geoh5, mesh.n_points
        arrays["good"] = np.ones(count)
        mesh.field_data["invalid"] = np.array([1e300])
        mesh.user_dict["geoh5"] = {"schema_version": 1, "object_arrays": {"invalid": {
            "name": "invalid", "association": "OBJECT", "primitive_type": "FLOAT",
        }}}

        with pytest.raises(ValueError, match=r"invalid.*cannot be stored"):
            convert(target, mesh, **({"_referenced": {}} if prevalidated else {}))

        assert not target.get_data("good")
        assert not target.get_data("invalid")


@pytest.mark.parametrize("grid", [False, True])
def test_float_preflight_does_not_modify_existing_entity(tmp_path, grid):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays, convert, count = mesh.cell_data, add_grid_data_to_geoh5, mesh.n_cells
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays, convert, count = mesh.point_data, add_data_to_geoh5, mesh.n_points
        arrays["good"] = np.ones(count, dtype=np.int32)
        arrays["invalid"] = np.full(count, 1e300, dtype=np.float64)
        with pytest.raises(ValueError, match=r"invalid.*cannot be stored"):
            convert(target, mesh)
        assert not target.get_data("good")
        assert not target.get_data("invalid")


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("value", [1 + 2j, 1 + 0j])
def test_complex_preflight_does_not_modify_existing_entity(tmp_path, grid, value):
    with Workspace.create(tmp_path / "existing.geoh5") as ws:
        if grid:
            target = BlockModel.create(
                ws, u_cell_delimiters=np.arange(3.0),
                v_cell_delimiters=np.arange(3.0), z_cell_delimiters=np.arange(3.0),
            )
            mesh = pyvista.ImageData(dimensions=(3, 3, 3))
            arrays, convert, count = mesh.cell_data, add_grid_data_to_geoh5, mesh.n_cells
        else:
            target = Points.create(ws, vertices=VERTICES)
            mesh = pyvista.PointSet(VERTICES)
            arrays, convert, count = mesh.point_data, add_data_to_geoh5, mesh.n_points
        arrays["good"] = np.ones(count, dtype=np.int32)
        arrays["complex"] = np.full(count, value, dtype=np.complex128)
        with pytest.raises(ValueError, match=r"complex.*complex"):
            convert(target, mesh)
        assert not target.get_data("good")
        assert not target.get_data("complex")


def test_curve_import_preserves_association_when_point_and_cell_counts_match(tmp_path: Path):
    source = tmp_path / "loop.geoh5"
    with Workspace.create(source) as ws:
        curve = Curve.create(
            ws, name="loop", vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            cells=np.array([[0, 1], [1, 2], [2, 0]]),
        )
        curve.add_data({
            "vertex": {"association": "VERTEX", "values": np.array([1., 2., 3.])},
            "cell": {"association": "CELL", "values": np.array([4., 5., 6.])},
            "rock": {
                "association": "CELL", "type": "REFERENCED",
                "values": np.array([1, 2, 1], dtype=np.uint32),
                "value_map": {0: "Unknown", 1: "A", 2: "B"},
            },
        })
    mesh = read_geoh5(source, mode="r", referenced_labels=True)["loop"]
    np.testing.assert_array_equal(mesh.point_data["vertex"], [1., 2., 3.])
    np.testing.assert_array_equal(mesh.cell_data["cell"], [4., 5., 6.])
    np.testing.assert_array_equal(mesh.cell_data["rock"], [1, 2, 1])
    np.testing.assert_array_equal(mesh.cell_data["rock_names"], ["A", "B", "A"])
    assert "Line Index" in mesh.cell_data
    assert "cell" not in mesh.point_data
    assert "rock" not in mesh.point_data
    destination = tmp_path / "export.geoh5"
    write_geoh5(mesh, destination)
    with Workspace(destination, mode="r") as ws:
        restored = ws.get_entity("loop")[0]
        for name, association, values in (
            ("vertex", "VERTEX", [1., 2., 3.]),
            ("cell", "CELL", [4., 5., 6.]),
            ("rock", "CELL", [1, 2, 1]),
        ):
            channel = restored.get_data(name)[0]
            assert channel.association.name == association
            np.testing.assert_array_equal(channel.values, values)


def test_get_vtk_array_association():
    mesh = pyvista.PolyData(VERTICES, lines=np.array([2, 0, 1]))
    mesh.point_data["shared"] = [1, 2]
    mesh.cell_data["shared"] = [3]
    mesh.cell_data["cell"] = [4]

    assert get_vtk_array_association(mesh, "shared") == "VERTEX"
    assert get_vtk_array_association(mesh, "cell") == "CELL"
    assert get_vtk_array_association(mesh, "missing") is None


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([1.0, 2.0]), "FLOAT"),
        (np.array([1, 2]), "INTEGER"),
        (np.array(["a", "b"]), "REFERENCED"),
        (np.array([True, False]), "FLOAT"),
        (np.array([1 + 2j, 2 + 3j]), "FLOAT"),
    ],
)
def test_get_data_type_compatibility(values, expected):
    mesh = pyvista.PointSet(VERTICES)
    mesh.point_data["values"] = values
    assert get_data_type(mesh, "values") == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["zebra", "apple"], {0: "Unknown", 1: "apple", 2: "zebra"}),
        (["Unknown", "apple"], {0: "Unknown", 1: "apple"}),
    ],
)
def test_create_value_map_strings(values, expected):
    mesh = pyvista.PointSet(VERTICES)
    mesh.point_data["labels"] = values
    assert create_value_map(mesh, "labels") == expected


@pytest.mark.parametrize("values", [["A", "a"], ["unknown", "B"]])
def test_create_value_map_rejects_colliding_strings(values):
    mesh = pyvista.PointSet(VERTICES)
    mesh.point_data["labels"] = values
    with pytest.raises(ValueError, match=r"labels.*case-insensitively"):
        create_value_map(mesh, "labels")


def test_create_value_map_validates_all_components_in_its_single_map():
    mesh = pyvista.PointSet(VERTICES)
    mesh.point_data["labels"] = np.array([["A", "a"], ["B", "b"]])
    with pytest.raises(ValueError, match="case-insensitively"):
        create_value_map(mesh, "labels")


@pytest.mark.parametrize("labels", [["zebra", "apple"], ["Unknown", "apple"]])
def test_export_boolean_and_referenced_arrays(tmp_path: Path, labels):
    mesh = pyvista.PointSet(VERTICES)
    mesh.point_data["flags"] = [True, False]
    mesh.point_data["labels"] = labels
    with Workspace.create(tmp_path / "arrays.geoh5") as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        add_data_to_geoh5(target, mesh)
        flags = target.get_data("flags")[0]
        referenced = target.get_data("labels")[0]
        assert flags.values.dtype.kind in "iu"
        np.testing.assert_array_equal(flags.values, [1, 0])
        np.testing.assert_array_equal(referenced.value_map.map_values(referenced.values), labels)


@pytest.mark.parametrize("operation", ["arrays", "metadata", "converter", "dispatch"])
def test_direct_export_does_not_add_metadata_to_input(tmp_path: Path, operation: str):
    mesh = pyvista.PointSet(VERTICES)
    mesh.field_data["existing"] = np.array([3, 5])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        if operation in ("arrays", "metadata"):
            entity = Points.create(ws, name="target", vertices=VERTICES)
            if operation == "arrays":
                add_data_to_geoh5(entity, mesh)
            else:
                restore_entity_metadata(entity, mesh)
        elif operation == "converter":
            vtk_to_points(mesh, ws, "target")
        else:
            vtkwrap(mesh, ws, "target")

    assert list(mesh.field_data) == ["existing"]
    np.testing.assert_array_equal(mesh.field_data["existing"], [3, 5])


def test_export_referenced_codes_with_unknown_among_sorted_values(tmp_path: Path):
    labels = np.array(["Z", "Unknown", "A", "apple", "A", "Unknown"])
    vertices = np.zeros((len(labels), 3))
    mesh = pyvista.PointSet(vertices)
    mesh.point_data["labels"] = labels
    path = tmp_path / "labels.geoh5"
    with Workspace.create(path) as ws:
        target = Points.create(workspace=ws, name="target", vertices=vertices)
        add_data_to_geoh5(target, mesh)

    with Workspace(path) as ws:
        referenced = ws.get_entity("target")[0].get_data("labels")[0]
        np.testing.assert_array_equal(referenced.values, [2, 0, 1, 3, 1, 0])
        np.testing.assert_array_equal(referenced.value_map.map_values(referenced.values), labels)


@pytest.mark.parametrize("visible", [True, False])
def test_add_entity_metadata_visibility_from_file(tmp_path: Path, visible: bool):
    """Visibility read back from file (np.int8) is recorded as a Python bool."""
    path = tmp_path / "vis.geoh5"
    with Workspace.create(path) as ws:
        pts = Points.create(workspace=ws, name="pts", vertices=VERTICES)
        pts.visible = visible

    with Workspace(path) as ws:
        pts = ws.get_entity("pts")[0]
        result = add_entity_metadata(pyvista.PointSet(VERTICES), pts)

    assert result.user_dict["geoh5"]["display"]["visible"] is visible


@pytest.mark.parametrize("visible", [True, False])
@pytest.mark.parametrize("existing_visual_parameters", [True, False])
def test_restore_entity_metadata_round_trip(
    tmp_path: Path, visible: bool, existing_visual_parameters: bool
):
    source_path = tmp_path / "source.geoh5"
    with Workspace.create(source_path) as ws:
        source = Points.create(workspace=ws, name="source", vertices=VERTICES)
        source.visible = visible
        source.add_default_visual_parameters().colour = [12, 134, 250]
        source_uid = source.uid

    with Workspace(source_path) as ws:
        mesh = add_entity_metadata(pyvista.PointSet(VERTICES), ws.get_entity(source_uid)[0])

    output_path = tmp_path / "output.geoh5"
    with Workspace.create(output_path) as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        target.visible = not visible
        if existing_visual_parameters:
            target.add_default_visual_parameters().colour = [255, 0, 0]
            target.visual_parameters.set_tags(custom="keep")
        target_uid = target.uid
        target_parent = target.parent
        result = restore_entity_metadata(target, mesh)
        assert result is target
        assert target.uid == target_uid
        assert target.uid != source_uid
        assert target.parent is target_parent
        assert len(target.get_data("Visual Parameters")) == 1

    with Workspace(output_path) as ws:
        target = ws.get_entity(target_uid)[0]
        assert target.name == "source"
        assert bool(target.visible) is visible
        assert target.visual_parameters.colour == [12, 134, 250]
        if existing_visual_parameters:
            assert target.visual_parameters.get_tag("Custom").text == "keep"
        np.testing.assert_array_equal(target.vertices, VERTICES)


def test_restore_entity_metadata_explicit_name(tmp_path: Path):
    mesh = pyvista.PointSet(VERTICES)
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "stored"},
    }
    with Workspace.create(tmp_path / "name.geoh5") as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        restore_entity_metadata(target, mesh, name="explicit")
        assert target.name == "explicit"


def test_restore_entity_metadata_preserves_existing_name(tmp_path: Path):
    mesh = pyvista.PointSet(VERTICES)
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "target"},
    }
    with Workspace.create(tmp_path / "same-name.geoh5") as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        restore_entity_metadata(target, mesh)
        assert target.name == "target"


@pytest.mark.parametrize(
    ("metadata", "expected_visible"),
    [
        (None, True),
        ({"schema_version": 1}, True),
        ({"schema_version": 1, "display": {}}, True),
        ({"schema_version": 1, "display": {"visible": False}}, False),
    ],
)
def test_restore_entity_metadata_missing_fields(
    tmp_path: Path, metadata, expected_visible: bool
):
    mesh = pyvista.PointSet(VERTICES)
    if metadata is not None:
        mesh.user_dict["geoh5"] = metadata
    with Workspace.create(tmp_path / "partial.geoh5") as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        target.visible = True
        result = restore_entity_metadata(target, mesh)
        assert result is target
        assert target.name == "target"
        assert target.visible is expected_visible
        assert target.visual_parameters is None


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (None, "dictionary"),
        ({}, "schema_version"),
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": True}, "schema_version"),
        ({"schema_version": 1.0}, "schema_version"),
        ({"schema_version": 1, "display": None}, "display"),
        ({"schema_version": 1, "display": {"name": None}}, "name"),
        ({"schema_version": 1, "display": {"visible": 0}}, "visible"),
        ({"schema_version": 1, "display": {"colour": "black"}}, "colour"),
        ({"schema_version": 1, "display": {"colour": [0, 1]}}, "colour"),
        ({"schema_version": 1, "display": {"colour": [0, -1, 255]}}, "colour"),
        ({"schema_version": 1, "display": {"colour": [0, 1, 256]}}, "colour"),
        ({"schema_version": 1, "display": {"colour": [0, 1, 2.0]}}, "colour"),
        ({"schema_version": 1, "display": {"colour": [0, True, 255]}}, "colour"),
        (
            {"schema_version": 1, "display": {"name": "changed", "visible": False, "colour": []}},
            "colour",
        ),
    ],
)
def test_restore_entity_metadata_invalid_values(tmp_path: Path, metadata, message: str):
    mesh = pyvista.PointSet(VERTICES)
    mesh.user_dict["geoh5"] = metadata
    with Workspace.create(tmp_path / "invalid.geoh5") as ws:
        target = Points.create(workspace=ws, name="target", vertices=VERTICES)
        target.visible = True
        with pytest.raises(TypeError, match=message):
            restore_entity_metadata(target, mesh)
        assert target.name == "target"
        assert target.visible is True
        assert target.visual_parameters is None


def test_uncached_reads_do_not_populate_any_channel_cache(tmp_path: Path):
    path = tmp_path / "channels.geoh5"
    with Workspace.create(path) as ws:
        points = Points.create(ws, name="points", vertices=VERTICES)
        points.add_data({
            "count": {"association": "VERTEX", "values": np.array([1, 2], dtype=np.int32)},
            "grade": {"association": "VERTEX", "values": np.array([0.5, 1.5])},
            "rock": {
                "type": "referenced", "association": "VERTEX",
                "values": np.array([1, 2]), "value_map": {1: "A", 2: "B"},
            },
        })

    with Workspace(path, mode="r") as ws:
        points = ws.get_entity("points")[0]
        with uncached_data_reads():
            mesh = points_to_vtk(points)
        for name in ("count", "grade", "rock"):
            assert points.get_data(name)[0]._values is None
    np.testing.assert_array_equal(mesh.point_data["count"], [1, 2])
    np.testing.assert_array_equal(mesh.point_data["grade"], [0.5, 1.5])
    np.testing.assert_array_equal(mesh.point_data["rock"], [1, 2])
