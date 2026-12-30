"""Referenced value-map round trips for ordinary geoh5 objects."""

import h5py
import numpy as np
import pytest
import pyvista
from geoh5py.objects import Curve, Grid2D, Points, Surface
from geoh5py.workspace import Workspace

from geoh5vista import geoh5wrap, read_geoh5, read_geoh5_entities, write_geoh5
from geoh5vista.converters.arrays import add_data_to_geoh5
from geoh5vista.converters.curve import curve_to_vtk, vtk_to_curve
from geoh5vista.converters.grid2d import grid2d_to_vtk, vtk_to_grid2d
from geoh5vista.converters.points import points_to_vtk, vtk_to_points
from geoh5vista.converters.surface import surface_to_vtk, vtk_to_surface

VERTICES = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
MAP = {0: "Unknown", 3: "A", 10: "B", 25: "Unused"}
VALUES = np.array([0, 3, 7, -2147483648], dtype=np.int32)


def _create_object(ws, kind):
    if kind is Points:
        return kind.create(ws, name="model", vertices=VERTICES)
    if kind is Curve:
        return kind.create(ws, name="model", vertices=VERTICES, cells=np.array([
            [0, 1], [1, 2], [2, 3], [3, 0],
        ]))
    if kind is Surface:
        return kind.create(ws, name="model", vertices=VERTICES, cells=np.array([
            [0, 1, 2], [1, 3, 2], [0, 2, 3], [0, 1, 3],
        ]))
    return kind.create(ws, name="model", u_count=2, v_count=2)


@pytest.mark.parametrize(
    ("kind", "convert", "export", "association"),
    [
        (Points, points_to_vtk, vtk_to_points, "VERTEX"),
        (Curve, curve_to_vtk, vtk_to_curve, "VERTEX"),
        (Curve, curve_to_vtk, vtk_to_curve, "CELL"),
        (Surface, surface_to_vtk, vtk_to_surface, "VERTEX"),
        (Surface, surface_to_vtk, vtk_to_surface, "CELL"),
        (Grid2D, grid2d_to_vtk, vtk_to_grid2d, "CELL"),
    ],
)
@pytest.mark.parametrize("labels", [False, True])
def test_referenced_roundtrip_all_read_paths(tmp_path, kind, convert, export, association, labels):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        obj = _create_object(ws, kind)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": association,
            "values": VALUES, "value_map": MAP,
        }})
        uid = obj.uid
    with Workspace(source, mode="r") as ws:
        obj = ws.get_entity(uid)[0]
        native_values = obj.get_data("rock")[0].values.copy()
        direct = convert(obj, referenced_labels=labels)
        wrapped = geoh5wrap(obj, referenced_labels=labels)
    full = read_geoh5(source, referenced_labels=labels)[0]
    selected = read_geoh5_entities(source, uid, referenced_labels=labels)[0]
    vtk_association = "point" if association == "VERTEX" else "cell"
    for mesh in (direct, wrapped, full, selected):
        arrays = mesh.point_data if vtk_association == "point" else mesh.cell_data
        other = mesh.cell_data if vtk_association == "point" else mesh.point_data
        np.testing.assert_array_equal(arrays["rock"], native_values)
        assert "rock" not in other
        entry = mesh.user_dict["geoh5"]["arrays"]["rock"]
        assert entry["vtk_association"] == vtk_association
        assert entry["association"] == association
        assert entry["value_map"] == {str(key): value for key, value in MAP.items()}
        assert ("rock_names" in arrays) == labels
        if labels:
            np.testing.assert_array_equal(arrays["rock_names"], ["Unknown", "A", "7", "2147483648"])
            assert entry["labels_array"] == "rock_names"
    target = tmp_path / "target.geoh5"
    with Workspace.create(target) as ws:
        exported_uid = export(full, ws, "target").uid
    with Workspace(target, mode="r") as ws:
        exported = ws.get_entity(exported_uid)[0]
        rock = exported.get_data("rock")[0]
        assert rock.association.name == association
        assert rock.entity_type.primitive_type.name == "REFERENCED"
        np.testing.assert_array_equal(rock.values, native_values)
        assert {int(k): str(v) for k, v in rock.value_map.map} == MAP
        assert not exported.get_data("rock_names")


def test_referenced_export_conflicts_preflight_batch(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Points)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([0, 3, 3, 0]), "value_map": MAP,
        }})
        good = points_to_vtk(obj, referenced_labels=True)
    bad = good.copy(deep=True)
    bad.point_data["rock"][0] = 3
    target = tmp_path / "target.geoh5"
    with pytest.raises(ValueError, match="conflict"):
        write_geoh5([good, bad], target)
    assert not target.exists()
    bad = good.copy(deep=True)
    del bad.point_data["rock"]
    with Workspace.create(target) as ws, pytest.raises(ValueError, match="missing"):
        vtk_to_points(bad, ws, "invalid")
    with Workspace(target, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


def test_text_preflight_checks_other_association_of_derived_label_name(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        curve = _create_object(ws, Curve)
        curve.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 10, 3, 10]), "value_map": MAP,
        }})
        mesh = curve_to_vtk(curve, referenced_labels=True)
    mesh.cell_data["rock_names"] = ["A", "a", "A", "a"]

    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match=r"rock_names.*case-insensitively"):
            vtk_to_curve(mesh, ws, "invalid")
        assert ws.get_entity("invalid") == [None]


def test_referenced_labels_collision_and_unicode(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Points)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([1, 1, 1, 1]), "value_map": {0: "Unknown", 1: "A", 2: "Étain"},
        }})
        obj.add_data({"rock_names": {"association": "VERTEX", "values": np.array([1, 2, 3, 4])}})
        mesh = points_to_vtk(obj, referenced_labels=True)
        entry = mesh.user_dict["geoh5"]["arrays"]["rock"]
        assert entry["value_map"]["2"] == "Étain"
        assert entry["labels_array"] != "rock_names"
        np.testing.assert_array_equal(mesh.point_data["rock_names"], [1, 2, 3, 4])
        obj.get_data("rock")[0].values = np.array([2, 2, 2, 2])
        with pytest.raises(ValueError, match="non-ASCII"):
            points_to_vtk(obj, referenced_labels=True)
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        out = vtk_to_points(mesh, ws, "out")
        assert out.get_data("rock")[0].value_map[2] == "Étain"
        assert out.get_data("rock_names")
        assert not out.get_data(entry["labels_array"])


def test_metadata_survives_filter_and_vtk_save(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Surface)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": "CELL",
            "values": np.array([3, 10, 3, 10]), "value_map": MAP,
        }})
        mesh = surface_to_vtk(obj)
    path = tmp_path / "mesh.vtp"
    mesh.save(path)
    expected = mesh.user_dict["geoh5"]["arrays"]
    assert pyvista.read(path).user_dict["geoh5"]["arrays"] == expected
    selected = mesh.threshold([3, 3], scalars="rock", preference="cell")
    assert selected.user_dict["geoh5"]["arrays"] == expected
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        out = vtk_to_surface(selected.extract_surface(algorithm="dataset_surface"), ws, "out")
        assert {int(k): str(v) for k, v in out.get_data("rock")[0].value_map.map} == MAP


@pytest.mark.parametrize("collision", ["same-name", "component", "colour"])
def test_referenced_output_name_collisions(tmp_path, collision):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Surface)
        obj.add_data({"rock_x": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 3, 3, 3]), "value_map": MAP,
        }})
        mesh = surface_to_vtk(obj)
    if collision == "same-name":
        mesh.cell_data["rock_x"] = np.ones(4)
    elif collision == "component":
        mesh.cell_data["rock"] = np.ones((4, 3))
    else:
        mesh.cell_data["rock"] = np.ones((4, 3), dtype=np.uint8)
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match="collides"):
            vtk_to_surface(mesh, ws, "out")
        assert ws.get_entity("out") == [None]


def test_colour_name_preflight_matches_native_colour_export(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Points)
        obj.add_data({"rock_x": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 3, 3, 3]), "value_map": MAP,
        }})
        mesh = points_to_vtk(obj)
    mesh.point_data["rock"] = np.ones((4, 3), dtype=np.uint8)
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        out = vtk_to_points(mesh, ws, "out")
        assert out.get_data("rock_x")
        assert out.get_data("rock")[0].entity_type.primitive_type.name == "COLOUR"


def test_existing_target_collision_is_rejected_before_mutation(tmp_path):
    with Workspace.create(tmp_path / "workspace.geoh5") as ws:
        source = _create_object(ws, Points)
        source.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 3, 3, 3]), "value_map": MAP,
        }})
        mesh = points_to_vtk(source)
        mesh.point_data["additional"] = np.ones(4)
        target = _create_object(ws, Points)
        target.add_data({"rock": {"values": np.zeros(4), "association": "VERTEX"}})
        with pytest.raises(ValueError, match="already exists"):
            add_data_to_geoh5(target, mesh)
        assert not target.get_data("additional")
        np.testing.assert_array_equal(target.get_data("rock")[0].values, np.zeros(4))


def test_unrelated_names_suffix_not_skipped_on_export(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Points)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 3, 3, 3]), "value_map": MAP,
        }})
        mesh = points_to_vtk(obj)
    mesh.point_data["unrelated_names"] = np.array(["a", "b", "a", "b"])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        out = vtk_to_points(mesh, ws, "out")
        assert out.get_data("unrelated_names")


def test_curve_line_index_collision_preserves_source_on_export(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        obj = _create_object(ws, Curve)
        obj.add_data({"Line Index": {
            "type": "REFERENCED", "association": "CELL",
            "values": np.array([3, 10, 3, 10]), "value_map": MAP,
        }})
        mesh = curve_to_vtk(obj)
    entries = mesh.user_dict["geoh5"]["arrays"]
    name = next(iter(entries))
    assert name == "Line Index"
    assert entries[name]["name"] == "Line Index"
    np.testing.assert_array_equal(mesh.cell_data[name], [3, 10, 3, 10])
    derived = mesh.user_dict["geoh5"]["curve"]["line_index"]["name"]
    assert derived != name
    assert derived in mesh.cell_data
    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="out")
    with Workspace(path, mode="r") as ws:
        curve = ws.get_entity("out")[0]
        data = curve.get_data("Line Index")[0]
        np.testing.assert_array_equal(data.values, [3, 10, 3, 10])
        assert {int(k): str(v) for k, v in data.value_map.map} == MAP
        assert not curve.get_data(derived)


def test_same_source_name_on_both_associations_is_not_lost(tmp_path):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        obj = _create_object(ws, Surface)
        obj.add_data({"rock": {
            "type": "REFERENCED", "association": "VERTEX",
            "values": np.array([3, 3, 3, 3]), "value_map": MAP,
        }})
        duplicate = obj.add_data({"other": {
            "type": "REFERENCED", "association": "CELL",
            "values": np.array([10, 10, 10, 10]), "value_map": MAP,
        }})
        uid, duplicate_uid = obj.uid, duplicate.uid
    with h5py.File(source, "r+") as handle:
        handle[f"GEOSCIENCE/Data/{{{duplicate_uid}}}"].attrs["Name"] = "rock"
    for index, mesh in enumerate((read_geoh5(source)[0], read_geoh5_entities(source, uid)[0])):
        entries = mesh.user_dict["geoh5"]["arrays"]
        assert len(entries) == 2
        # geoh5py disambiguates duplicate names while loading both channels.
        assert {entry["name"] for entry in entries.values()} == {"rock", "rock(1)"}
        for name, entry in entries.items():
            arrays = mesh.point_data if entry["vtk_association"] == "point" else mesh.cell_data
            expected = 3 if entry["vtk_association"] == "point" else 10
            np.testing.assert_array_equal(arrays[name], np.full(4, expected))
        with Workspace.create(tmp_path / f"out{index}.geoh5") as ws:
            out = vtk_to_surface(mesh, ws, "out")
            assert out.get_data("rock")
            assert out.get_data("rock(1)")
