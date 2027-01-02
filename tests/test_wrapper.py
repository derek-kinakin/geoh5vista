"""Tests for the wrapper module."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import pyvista
from geoh5py.groups import ContainerGroup
from geoh5py.objects.block_model import BlockModel
from geoh5py.objects.curve import Curve
from geoh5py.objects.grid2d import Grid2D
from geoh5py.objects.points import Points
from geoh5py.objects.surface import Surface
from geoh5py.shared import FLOAT_NDV
from geoh5py.workspace import Workspace

from geoh5vista.converters import arrays, curve, dispatch
from geoh5vista.converters.dispatch import VTKWRAPPERS, entities_to_vtk, geoh5wrap, vtkwrap
from geoh5vista.io.readers import read_geoh5
from geoh5vista.io.selective import read_geoh5_entities
from geoh5vista.io.writers import write_geoh5

VERTICES = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)

UTM_VERTICES = np.array([
    [650000.123456, 5500000.234567, 1200.345678],
    [650001.123456, 5500000.334567, 1200.445678],
    [650001.223456, 5500001.234567, 1200.545678],
    [650000.223456, 5500001.334567, 1200.645678],
    [650002.123456, 5500002.234567, 1200.745678],
], dtype=np.float64)


def _assert_mesh_unchanged(mesh, original):
    np.testing.assert_array_equal(mesh.points, original.points)
    assert mesh.points.dtype == original.points.dtype
    assert mesh.n_cells == original.n_cells
    for i in range(mesh.n_cells):
        assert mesh.get_cell(i).type == original.get_cell(i).type
        assert mesh.get_cell(i).point_ids == original.get_cell(i).point_ids
    for attribute in ("point_data", "cell_data", "field_data"):
        actual = getattr(mesh, attribute)
        expected = getattr(original, attribute)
        assert list(actual) == list(expected)
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert mesh.user_dict == original.user_dict
    assert mesh.active_scalars_info == original.active_scalars_info


def _roundtrip_mesh(kind: str) -> pyvista.DataSet:
    if kind == "points":
        return pyvista.PointSet(UTM_VERTICES[:4].copy())
    if kind == "curve":
        return pyvista.PolyData(
            UTM_VERTICES[:4].copy(), lines=[2, 0, 1, 2, 1, 2, 2, 2, 3],
        )
    if kind == "surface":
        return pyvista.PolyData(
            UTM_VERTICES[:4].copy(), faces=[3, 0, 1, 2, 3, 0, 2, 3],
        )
    if kind == "grid2d":
        return pyvista.ImageData(
            dimensions=(3, 4, 1), origin=(1234., 5678., 90.), spacing=(2., 3., 1.),
        )
    if kind == "blockmodel":
        return pyvista.ImageData(
            dimensions=(3, 4, 3), origin=(1234., 5678., 90.), spacing=(2., 3., 4.),
        )
    if kind == "structured":
        return pyvista.RectilinearGrid(
            np.array([0., 1., 3.]), np.array([0., 2., 5., 9.]), np.array([0., 1., 4.]),
        ).cast_to_structured_grid().rotate_z(30, inplace=False)
    raise ValueError(f"Unknown round-trip mesh: {kind}")


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_object_associated_arrays_persist_across_all_read_paths(tmp_path: Path, kind: str):
    source = tmp_path / "source.geoh5"
    write_geoh5(_roundtrip_mesh(kind), source, entity_name="model")
    values = {
        "float": ("FLOAT", np.array([42.25, 3.5])),
        "int": ("INTEGER", np.array([-3, 5], dtype=np.int32)),
        "flag": ("BOOLEAN", np.array([True, False])),
        "colour": ("COLOUR", np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)),
        "category": ("REFERENCED", np.array([1, 2], dtype=np.uint32)),
    }
    with Workspace(source) as ws:
        obj = ws.get_entity("model")[0]
        for name, (primitive, array) in values.items():
            attributes = {"type": primitive, "association": "OBJECT", "values": array}
            if primitive == "REFERENCED":
                attributes["value_map"] = {0: "Unknown", 1: "A", 2: "B", 3: "Unused"}
            obj.add_data({name: attributes})
        uid = obj.uid
    with Workspace(source, mode="r") as ws:
        direct = geoh5wrap(ws.get_entity(uid)[0])
    meshes = [direct, read_geoh5(source)["model"], read_geoh5_entities(source, uid)[0]]
    for mesh in meshes:
        for name, (primitive, array) in values.items():
            assert name in mesh.field_data
            assert name not in mesh.point_data and name not in mesh.cell_data
            np.testing.assert_array_equal(mesh.field_data[name], array)
            entry = mesh.user_dict["geoh5"]["object_arrays"][name]
            assert entry["association"] == "OBJECT"
            assert entry["primitive_type"] == primitive

    mesh = meshes[-1]
    original = mesh.copy(deep=True)
    target = tmp_path / "target.geoh5"
    write_geoh5(mesh, target, entity_name="copy")
    _assert_mesh_unchanged(mesh, original)
    with Workspace(target, mode="r") as ws:
        obj = ws.get_entity("copy")[0]
        for name, (primitive, array) in values.items():
            data = obj.get_data(name)[0]
            assert data.association.name == "OBJECT"
            assert data.entity_type.primitive_type.name == primitive
            actual = data.values
            if primitive == "COLOUR":
                actual = np.column_stack([actual[band] for band in ("r", "g", "b", "a")])
            np.testing.assert_array_equal(actual, array)
            if primitive == "REFERENCED":
                assert data.value_map.map.tolist() == [
                    (0, "Unknown"), (1, "A"), (2, "B"), (3, "Unused")
                ]
    vtk_mesh = mesh.cast_to_polydata() if isinstance(mesh, pyvista.PointSet) else mesh
    extension = (
        ".vtp" if isinstance(vtk_mesh, pyvista.PolyData)
        else ".vti" if isinstance(vtk_mesh, pyvista.ImageData) else ".vts"
    )
    vtk_path = tmp_path / f"model{extension}"
    vtk_mesh.save(vtk_path)
    persisted = pyvista.read(vtk_path)
    vtk_target = tmp_path / "vtk_copy.geoh5"
    write_geoh5(persisted, vtk_target, entity_name="vtk copy")
    with Workspace(vtk_target, mode="r") as ws:
        obj = ws.get_entity("vtk copy")[0]
        for name, (primitive, array) in values.items():
            data = obj.get_data(name)[0]
            assert data.association.name == "OBJECT"
            assert data.entity_type.primitive_type.name == primitive
            actual = data.values
            if primitive == "COLOUR":
                actual = np.column_stack([actual[band] for band in ("r", "g", "b", "a")])
            np.testing.assert_array_equal(actual, array)


def test_single_point_object_array_is_not_vertex_data(tmp_path: Path):
    path = tmp_path / "single.geoh5"
    with Workspace.create(path) as ws:
        obj = Points.create(ws, name="model", vertices=np.zeros((1, 3)))
        obj.add_data({"value": {"association": "OBJECT", "values": np.array([42.])}})
    mesh = read_geoh5(path)["model"]
    assert "value" in mesh.field_data and "value" not in mesh.point_data
    output = tmp_path / "copy.geoh5"
    write_geoh5(mesh, output, entity_name="copy")
    with Workspace(output, mode="r") as ws:
        assert ws.get_entity("copy")[0].get_data("value")[0].association.name == "OBJECT"


def test_object_array_name_collision_and_unmarked_field_data(tmp_path: Path):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        obj = Points.create(ws, name="model", vertices=np.zeros((3, 3)))
        obj.add_data({"value": {"association": "OBJECT", "values": np.array([42.])}})
    mesh = read_geoh5(source)["model"]
    mesh.point_data["value"] = [1., 2., 3.]
    mesh.field_data["unmarked"] = [7., 8.]
    original = mesh.copy(deep=True)
    target = tmp_path / "target.geoh5"
    write_geoh5(mesh, target, entity_name="copy")
    _assert_mesh_unchanged(mesh, original)
    with Workspace(target, mode="r") as ws:
        obj = ws.get_entity("copy")[0]
        assert obj.get_data("value")[0].association.name == "VERTEX"
        assert obj.get_data("value(1)")[0].association.name == "OBJECT"
        np.testing.assert_array_equal(obj.get_data("value(1)")[0].values, [42.])
        assert not obj.get_data("unmarked")


@pytest.mark.parametrize("kind", ["mixed", "polyline"])
def test_object_arrays_survive_internal_vtk_filtering(tmp_path: Path, kind: str):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    mesh = pyvista.PolyData(points, lines=[3, 0, 1, 2])
    if kind == "mixed":
        mesh.verts = [1, 0]
    mesh.field_data["value"] = [42.]
    mesh.user_dict["geoh5"] = {"schema_version": 1, "object_arrays": {"value": {
        "name": "value", "association": "OBJECT", "primitive_type": "FLOAT",
    }}}
    original = mesh.copy(deep=True)
    target = tmp_path / "target.geoh5"
    write_geoh5(
        mesh, target, entity_name="copy",
        mixed_cell_policy="first" if kind == "mixed" else "reject",
    )
    _assert_mesh_unchanged(mesh, original)
    with Workspace(target, mode="r") as ws:
        data = ws.get_entity("copy")[0].get_data("value")[0]
        assert data.association.name == "OBJECT"
        np.testing.assert_array_equal(data.values, [42.])


@pytest.mark.parametrize("kind", ["mixed", "polyline"])
def test_direct_export_rejects_object_array_changed_by_filter(tmp_path: Path, monkeypatch, kind):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    mesh = pyvista.PolyData(points, lines=[3, 0, 1, 2])
    mesh.field_data["value"] = np.array([42.])
    mesh.user_dict["geoh5"] = {"schema_version": 1, "object_arrays": {"value": {
        "name": "value", "association": "OBJECT", "primitive_type": "FLOAT",
    }}}
    if kind == "mixed":
        mesh.verts = [1, 0]
        extract = pyvista.UnstructuredGrid.extract_cells

        def changed_extract(data, *args, **kwargs):
            result = extract(data, *args, **kwargs).copy(deep=True)
            result.field_data["value"] = np.array([43.])
            return result

        monkeypatch.setattr(pyvista.UnstructuredGrid, "extract_cells", changed_extract)
    else:
        split = curve._line_segments

        def changed_split(data):
            result = split(data).copy(deep=True)
            result.field_data["value"] = np.array([43.])
            return result

        monkeypatch.setattr(curve, "_line_segments", changed_split)

    original = mesh.copy(deep=True)
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match=r"Object field array 'value' changed"):
            if kind == "mixed":
                vtkwrap(mesh, ws, name="model", mixed_cell_policy="first")
            else:
                curve.vtk_to_curve(mesh, ws, "model")
        assert ws.get_entity("model") == [None]
    _assert_mesh_unchanged(mesh, original)


@pytest.mark.parametrize("kind", ["points", "blockmodel"])
def test_object_metadata_validation_is_not_repeated_within_export_stages(
    tmp_path: Path, monkeypatch, kind: str,
):
    mesh = _roundtrip_mesh(kind)
    mesh.field_data["value"] = np.array([42.])
    mesh.user_dict["geoh5"] = {"schema_version": 1, "object_arrays": {"value": {
        "name": "value", "association": "OBJECT", "primitive_type": "FLOAT",
    }}}
    original = mesh.copy(deep=True)
    validate = arrays._object_metadata
    calls = []

    def count_validations(data):
        calls.append(data)
        return validate(data)

    monkeypatch.setattr(arrays, "_object_metadata", count_validations)
    monkeypatch.setattr(dispatch, "_object_metadata", count_validations)

    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="model")

    assert len(calls) <= 4
    _assert_mesh_unchanged(mesh, original)
    with Workspace(path, mode="r") as ws:
        obj = ws.get_entity("model")[0]
        np.testing.assert_array_equal(obj.get_data("value")[0].values, [42.])


@pytest.mark.parametrize("invalid", ["missing", "complex", "overflow"])
def test_invalid_object_array_is_rejected_before_entity_creation(tmp_path: Path, invalid: str):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        obj = Points.create(ws, name="model", vertices=np.zeros((1, 3)))
        obj.add_data({"value": {"association": "OBJECT", "values": np.array([42.])}})
    mesh = read_geoh5(source)["model"]
    if invalid == "missing":
        del mesh.field_data["value"]
    elif invalid == "complex":
        mesh.field_data["value"] = np.array([1 + 2j])
    else:
        mesh.field_data["value"] = np.array([1e300])
    target = tmp_path / "target.geoh5"
    with pytest.raises(ValueError, match="value"):
        write_geoh5(mesh, target, entity_name="copy")
    with Workspace(target, mode="r") as ws:
        assert ws.get_entity("copy") == [None]


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_public_persisted_roundtrips_with_explicit_name(tmp_path: Path, kind):
    mesh = _roundtrip_mesh(kind)
    if kind in ("points", "curve", "surface"):
        mesh.point_data["sample"] = np.arange(mesh.n_points, dtype=float) + 0.25
    if kind != "points":
        mesh.cell_data["grade"] = np.arange(mesh.n_cells, dtype=float) + 10.5
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "original", "visible": False, "colour": [12, 34, 56]},
    }

    source = tmp_path / "source.geoh5"
    write_geoh5(mesh, source, entity_name="renamed")
    loaded = read_geoh5(source, mode="r")["renamed"]
    uid = loaded.user_dict["geoh5"]["source"]["uid"]
    selected = read_geoh5_entities(source, uid)[0]
    destination = tmp_path / "destination.geoh5"
    write_geoh5(loaded, destination, entity_name="copied")
    restored = read_geoh5(destination, mode="r")["copied"]

    for actual, name in ((loaded, "renamed"), (selected, "renamed"), (restored, "copied")):
        np.testing.assert_allclose(actual.points, mesh.points, rtol=0, atol=1e-8)
        if kind in ("points", "curve", "surface"):
            np.testing.assert_array_equal(actual.point_data["sample"], mesh.point_data["sample"])
        if kind != "points":
            np.testing.assert_array_equal(actual.cell_data["grade"], mesh.cell_data["grade"])
            assert actual.n_cells == mesh.n_cells
            for index in range(mesh.n_cells):
                assert actual.get_cell(index).point_ids == mesh.get_cell(index).point_ids
        assert actual.user_dict["geoh5"]["display"] == {
            "name": name, "visible": False, "colour": [12, 34, 56],
        }


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_duplicate_explicit_names_are_normalized_once_with_metadata(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind)
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "original", "visible": False, "colour": [12, 34, 56]},
    }
    path = tmp_path / "duplicate-names.geoh5"
    write_geoh5([mesh, mesh], path, entity_name="same")
    with Workspace(path, mode="r") as ws:
        assert {obj.name for obj in ws.objects} == {"same", "same(1)"}


def test_generated_block_names_avoid_existing_names(tmp_path: Path):
    with Workspace.create(tmp_path / "duplicate-blocks.geoh5") as ws:
        first_group = ContainerGroup.create(ws, name="first")
        second_group = ContainerGroup.create(ws, name="second")
        first = Points.create(ws, parent=first_group, name="same", vertices=VERTICES)
        duplicate = Points.create(ws, parent=second_group, name="same", vertices=VERTICES)
        base = f"same [{duplicate.uid}]"
        third = Points.create(ws, parent=first_group, name=base, vertices=VERTICES)
        fourth = Points.create(ws, parent=first_group, name=f"{base} 2", vertices=VERTICES)
        entities = [first, third, fourth, duplicate]

        blocks = entities_to_vtk(entities)

        assert blocks.keys() == ["same", base, f"{base} 2", f"{base} 3"]
        for name, entity in zip(blocks.keys(), entities):
            metadata = blocks[name].user_dict["geoh5"]
            assert metadata["source"]["uid"] == str(entity.uid)
            assert metadata["display"]["name"] == entity.name


def test_vtkwrap_propagates_converter_keyerror(monkeypatch, tmp_path: Path):
    def fail(*args, **kwargs):
        raise KeyError("missing channel")

    monkeypatch.setitem(VTKWRAPPERS, "PointSet", fail)
    with (
        Workspace.create(tmp_path / "out.geoh5") as ws,
        pytest.raises(KeyError, match="missing channel"),
    ):
        vtkwrap(pyvista.PointSet(VERTICES), ws)


@pytest.mark.parametrize("as_string", [False, True])
def test_vtkwrap_requires_workspace_instead_of_path(tmp_path: Path, as_string: bool):
    path = tmp_path / "out.geoh5"
    mesh = pyvista.PointSet(VERTICES)

    with pytest.raises(TypeError, match=r"Workspace.*write_geoh5"):
        vtkwrap(mesh, str(path) if as_string else path)

    assert not path.exists()


def test_vtkwrap_returns_entity_in_caller_owned_workspace(tmp_path: Path):
    path = tmp_path / "out.geoh5"
    with Workspace.create(path) as ws:
        entity = vtkwrap(pyvista.PointSet(VERTICES), ws, name="points")
        assert entity.workspace is ws
        np.testing.assert_array_equal(entity.vertices, VERTICES)
        assert ws.geoh5.id.valid

    with Workspace(path, mode="r") as ws:
        np.testing.assert_array_equal(ws.get_entity("points")[0].vertices, VERTICES)


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
@pytest.mark.parametrize("explicit_name", [False, True])
def test_write_without_metadata_does_not_modify_input(
    tmp_path: Path, kind: str, explicit_name: bool,
):
    mesh = _roundtrip_mesh(kind)
    mesh.field_data["existing"] = np.array([3, 5])
    original = mesh.copy(deep=True)
    kwargs = {"entity_name": "exported"} if explicit_name else {}

    write_geoh5(mesh, tmp_path / "out.geoh5", **kwargs)

    _assert_mesh_unchanged(mesh, original)


def test_write_preserves_serialized_user_metadata_without_modifying_input(tmp_path: Path):
    mesh = _roundtrip_mesh("curve")
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "serialized", "visible": False, "colour": [12, 34, 56]},
    }
    vtk_path = tmp_path / "source.vtp"
    mesh.save(vtk_path)
    loaded = pyvista.read(vtk_path)
    original = loaded.copy(deep=True)

    path = tmp_path / "out.geoh5"
    write_geoh5(loaded, path)

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("serialized")[0]
        assert not entity.visible
        assert list(entity.visual_parameters.colour) == [12, 34, 56]
    _assert_mesh_unchanged(loaded, original)


def test_failed_write_does_not_modify_input(tmp_path: Path):
    mesh = pyvista.PolyData(UTM_VERTICES[:4], faces=[4, 0, 1, 2, 3])
    original = mesh.copy(deep=True)
    path = tmp_path / "out.geoh5"

    with pytest.raises(RuntimeError, match="not currently supported"):
        write_geoh5(mesh, path)

    _assert_mesh_unchanged(mesh, original)
    assert not path.exists()


def test_write_geoh5_preflights_unsupported_type_before_batch_writes(tmp_path: Path):
    valid = pyvista.PointSet(np.array([[0., 0., 0.]]))
    valid.user_dict["gh5_name"] = "valid"
    unsupported = pyvista.PolyData(
        np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]),
        faces=[4, 0, 1, 2, 3],
    )
    path = tmp_path / "batch.geoh5"

    with pytest.raises(RuntimeError, match="PolyData_QUAD"):
        write_geoh5([valid, unsupported], path)

    assert not path.exists()


@pytest.mark.parametrize("kind", ["points", "grid2d", "blockmodel", "structured"])
@pytest.mark.parametrize("existing", [False, True])
def test_write_geoh5_preflights_unsupported_array_association_in_batch(
    tmp_path: Path, kind: str, existing: bool,
):
    valid = pyvista.PointSet(np.array([[0., 0., 0.]]))
    valid.user_dict["gh5_name"] = "valid"
    invalid = (
        pyvista.PolyData(
            np.array([[0., 0., 0.]]), verts=np.array([1, 0]),
        )
        if kind == "points"
        else pyvista.ImageData(dimensions=(2, 2, 1) if kind == "grid2d" else (2, 2, 2))
    )
    if kind == "structured":
        invalid = invalid.cast_to_structured_grid()
    if kind == "points":
        invalid.cell_data["invalid"] = [1]
        message = "Points cannot preserve cell data"
    else:
        invalid.point_data["invalid"] = np.ones(invalid.n_points)
        message = "cannot store point data"
    path = tmp_path / f"{kind}.geoh5"
    if existing:
        with Workspace.create(path) as ws:
            Points.create(ws, name="seed", vertices=[[0., 0., 0.]])

    with pytest.raises(ValueError, match=message):
        write_geoh5([valid, invalid], path)

    if existing:
        with Workspace(path, mode="r") as ws:
            assert ws.get_entity("seed")[0] is not None
            assert ws.get_entity("valid") == [None]
    else:
        assert not path.exists()


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("inf"), float("nan")])
def test_full_reader_rejects_invalid_curve_tolerance(tmp_path: Path, tolerance: float):
    path = tmp_path / "points.geoh5"
    with Workspace.create(path) as ws:
        Points.create(ws, vertices=VERTICES)
    with pytest.raises(ValueError, match="curve_tolerance"):
        read_geoh5(path, curve_tolerance=tolerance)


@pytest.mark.parametrize("kind", ["points", "curve", "surface", "grid2d", "blockmodel"])
def test_native_persisted_roundtrip_geometry_and_data(tmp_path: Path, kind):
    source = tmp_path / "native.geoh5"
    with Workspace.create(source) as ws:
        if kind == "points":
            entity = Points.create(ws, name="native", vertices=UTM_VERTICES[:4].copy())
        elif kind == "curve":
            entity = Curve.create(
                ws, name="native", vertices=UTM_VERTICES[:4].copy(),
                cells=np.array([[0, 1], [1, 2], [2, 3]]),
            )
        elif kind == "surface":
            entity = Surface.create(
                ws, name="native", vertices=UTM_VERTICES[:4].copy(),
                cells=np.array([[0, 1, 2], [0, 2, 3]]),
            )
        elif kind == "grid2d":
            entity = Grid2D.create(
                ws, name="native", origin=(1234., 5678., 90.), rotation=30., dip=20.,
                u_count=2, v_count=3, u_cell_size=2., v_cell_size=3.,
            )
        else:
            entity = BlockModel.create(
                ws, name="native", origin=(1234., 5678., 90.), rotation=30.,
                u_cell_delimiters=np.array([0., 1., 3.]),
                v_cell_delimiters=np.array([0., 2., 5., 9.]),
                z_cell_delimiters=np.array([0., 1., 4.]),
            )
        association = "VERTEX" if kind == "points" else "CELL"
        count = entity.n_vertices if kind == "points" else entity.n_cells
        values = np.arange(count, dtype=np.int32)
        entity.add_data({"sample": {"association": association, "values": values}})
        entity.visible = False
        entity.add_default_visual_parameters()
        entity.visual_parameters.colour = [12, 34, 56]
        if kind in ("points", "curve", "surface"):
            expected_vertices = entity.vertices.copy()
            expected_cells = None if kind == "points" else entity.cells.copy()
        else:
            expected_centroids = entity.centroids.copy()

    mesh = read_geoh5(source, mode="r")["native"]
    destination = tmp_path / "copied.geoh5"
    write_geoh5(mesh, destination, entity_name="copied")
    with Workspace(destination, mode="r") as ws:
        copied = ws.get_entity("copied")[0]
        data = copied.get_data("sample")[0]
        assert data.association.name == association
        assert not copied.visible
        assert list(copied.visual_parameters.colour) == [12, 34, 56]
        if kind in ("points", "curve", "surface"):
            np.testing.assert_array_equal(copied.vertices, expected_vertices)
            if expected_cells is not None:
                np.testing.assert_array_equal(copied.cells, expected_cells)
            np.testing.assert_array_equal(data.values, values)
        else:
            np.testing.assert_array_equal(np.sort(data.values), values)
            np.testing.assert_allclose(
                copied.centroids[np.argsort(data.values)], expected_centroids, rtol=0, atol=1e-8,
            )


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize("components", [3, 4])
def test_colour_persists_through_public_readers_and_writers(
    tmp_path: Path, kind: str, association: str, components: int,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    colours = (np.arange(count * components).reshape(count, components) * 7).astype(np.uint8)
    getattr(mesh, association)["colour"] = colours
    expected = colours if components == 4 else np.column_stack(
        (colours, np.full(count, 255, dtype=np.uint8)),
    )
    source = tmp_path / "source.geoh5"
    write_geoh5(mesh, source, entity_name="coloured")
    full = read_geoh5(source, mode="r")["coloured"]
    uid = full.user_dict["geoh5"]["source"]["uid"]
    selected = read_geoh5_entities(source, uid)[0]
    for result in (full, selected):
        np.testing.assert_array_equal(getattr(result, association)["colour"], expected)

    destination = tmp_path / "roundtrip.geoh5"
    write_geoh5(full, destination, entity_name="copied")
    restored = read_geoh5(destination, mode="r")["copied"]
    np.testing.assert_array_equal(getattr(restored, association)["colour"], expected)


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize("referenced_labels", [False, True])
def test_colour_and_referenced_values_roundtrip_together(
    tmp_path: Path, kind: str, association: str, referenced_labels: bool,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    labels = np.where(np.arange(count) % 2, "B", "A")
    colours = (np.arange(count * 4).reshape(count, 4) * 7).astype(np.uint8)
    arrays = getattr(mesh, association)
    arrays["rock"] = labels
    arrays["colour"] = colours
    source = tmp_path / "source.geoh5"
    write_geoh5(mesh, source, entity_name="combined")
    full = read_geoh5(source, referenced_labels=referenced_labels)["combined"]
    uid = full.user_dict["geoh5"]["source"]["uid"]
    selected = read_geoh5_entities(source, uid, referenced_labels=referenced_labels)[0]
    target = tmp_path / "target.geoh5"
    write_geoh5(full, target, entity_name="copied")
    restored = read_geoh5(target, referenced_labels=referenced_labels)["copied"]

    for result in (full, selected, restored):
        data = getattr(result, association)
        np.testing.assert_array_equal(data["colour"], colours)
        np.testing.assert_array_equal(data["rock"], np.where(labels == "A", 1, 2))
        assert result.user_dict["geoh5"]["arrays"]["rock"]["value_map"] == {
            "0": "Unknown", "1": "A", "2": "B",
        }
        assert ("rock_names" in data) == referenced_labels
        if referenced_labels:
            np.testing.assert_array_equal(data["rock_names"], labels)


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
def test_missing_float_and_integer_values_survive_persisted_roundtrip(
    tmp_path: Path, kind: str, association: str,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    values = np.arange(count, dtype=float) + 0.25
    values[::2] = np.nan
    identifiers = np.arange(count, dtype=np.int32) - 2
    arrays = getattr(mesh, association)
    arrays["measure"] = values
    arrays["identifier"] = identifiers

    source = tmp_path / "source.geoh5"
    write_geoh5(mesh, source, entity_name="values")
    full = read_geoh5(source, mode="r")["values"]
    uid = full.user_dict["geoh5"]["source"]["uid"]
    selected = read_geoh5_entities(source, uid)[0]
    destination = tmp_path / "destination.geoh5"
    write_geoh5(full, destination, entity_name="copied")
    restored = read_geoh5(destination, mode="r")["copied"]
    for result in (full, selected, restored):
        np.testing.assert_array_equal(getattr(result, association)["measure"], values)
        np.testing.assert_array_equal(getattr(result, association)["identifier"], identifiers)


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
def test_observation_names_are_not_treated_as_bookkeeping(
    tmp_path: Path, kind: str, association: str,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    names = (
        "Azimuth", "Dip", "DEPTH (Static-Survey)", "Maxwell plate", "Loop radius", "ioGAS Points",
    )
    for index, name in enumerate(names):
        getattr(mesh, association)[name] = np.arange(count, dtype=float) + index
    source = tmp_path / "source.geoh5"
    write_geoh5(mesh, source, entity_name="measurements")
    full = read_geoh5(source)["measurements"]
    uid = full.user_dict["geoh5"]["source"]["uid"]
    selected = read_geoh5_entities(source, uid)[0]
    target = tmp_path / "target.geoh5"
    write_geoh5(full, target, entity_name="copied")
    restored = read_geoh5(target)["copied"]

    for actual in (full, selected, restored):
        for name in names:
            np.testing.assert_array_equal(
                getattr(actual, association)[name], getattr(mesh, association)[name]
            )


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (2**31, np.int64),
        (-(2**31) - 1, np.int64),
        (2**64 - 1, np.uint64),
    ],
)
def test_export_rejects_wide_integer_values_before_creating_entity(
    tmp_path: Path, kind: str, association: str, value: int, dtype,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    values = np.zeros((count, 2), dtype=dtype)
    values[-1, 1] = value
    getattr(mesh, association)["wide"] = values
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"wide.*signed 32-bit"):
        write_geoh5(mesh, path, entity_name="invalid")

    with Workspace(path, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        1e300, -1e300, 1e-300, -1e-300, FLOAT_NDV,
        np.nextafter(np.float64(np.float32(FLOAT_NDV)), np.inf),
    ],
)
def test_export_rejects_destructive_float_cast_before_creating_entity(
    tmp_path: Path, kind: str, association: str, value: float,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    values = np.ones((count, 2), dtype=np.float64)
    values[-1, 1] = value
    getattr(mesh, association)["measurements"] = values
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"measurements.*cannot be stored"):
        write_geoh5(mesh, path, entity_name="invalid")

    with Workspace(path, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_export_rejects_complex_observations_before_creating_entity(
    tmp_path: Path, kind: str, association: str, dtype,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    getattr(mesh, association)["complex"] = np.full(count, 1 + 2j, dtype=dtype)
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"complex.*complex"):
        write_geoh5(mesh, path, entity_name="invalid")

    if path.exists():
        with Workspace(path, mode="r") as ws:
            assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize("association", ["point_data", "cell_data"])
@pytest.mark.parametrize("policy", ["reject", "first"])
@pytest.mark.parametrize("pathway", ["writer", "dispatch"])
def test_mixed_cells_reject_complex_data_before_filtering(
    tmp_path, association, policy, pathway,
):
    mesh = pyvista.PolyData(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]))
    mesh.lines = np.array([3, 0, 1, 2])
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    getattr(mesh, association)["complex"] = np.full(count, 1 + 2j)
    path = tmp_path / "mixed.geoh5"
    if pathway == "writer":
        with pytest.raises(ValueError, match=r"complex.*complex"):
            write_geoh5(mesh, path, entity_name="invalid", mixed_cell_policy=policy)
        assert not path.exists()
    else:
        with Workspace.create(path) as ws:
            with pytest.raises(ValueError, match=r"complex.*complex"):
                vtkwrap(mesh, ws, name="invalid", mixed_cell_policy=policy)
            assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize("policy", ["reject", "first"])
def test_vtkwrap_checks_distinct_cell_types_once(tmp_path: Path, monkeypatch, policy):
    mesh = pyvista.ImageData(dimensions=(2, 2, 2))
    getter = pyvista.DataSet.distinct_cell_types.fget
    calls = []

    def count_cell_types(data):
        if data is mesh:
            calls.append(data)
        return getter(data)

    def convert(data, workspace, *, name, compression):
        assert data is mesh
        return None

    monkeypatch.setattr(pyvista.DataSet, "distinct_cell_types", property(count_cell_types))
    monkeypatch.setitem(VTKWRAPPERS, "ImageData_VOXEL", convert)
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        vtkwrap(mesh, ws, name="model", mixed_cell_policy=policy)

    assert len(calls) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_write_geoh5_preflights_complex_arrays_before_batch_writes(tmp_path, existing):
    path = tmp_path / "complex.geoh5"
    if existing:
        with Workspace.create(path) as ws:
            Points.create(ws, name="seed", vertices=[[0., 0., 0.]])
    valid = pyvista.PointSet(np.array([[0., 0., 0.]]))
    valid.user_dict["gh5_name"] = "valid"
    mixed = pyvista.PolyData(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]))
    mixed.lines = np.array([3, 0, 1, 2])
    mixed.point_data["complex"] = np.full(mixed.n_points, 1 + 2j)

    with pytest.raises(ValueError, match=r"complex.*complex"):
        write_geoh5([valid, mixed], path, mixed_cell_policy="first")

    if existing:
        with Workspace(path, mode="r") as ws:
            assert ws.get_entity("seed")[0] is not None
            assert ws.get_entity("valid") == [None]
    else:
        assert not path.exists()


def test_vtkwrap_rejects_mixed_cells_without_creating_entity(tmp_path: Path):
    mesh = pyvista.PolyData(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]))
    mesh.lines = np.array([3, 0, 1, 2])
    mesh.user_dict["gh5_name"] = "mixed"

    with Workspace.create(tmp_path / "direct.geoh5") as ws:
        with pytest.raises(ValueError, match="Mixed-cell datasets"):
            vtkwrap(mesh, ws)
        assert ws.get_entity("mixed") == [None]
        selected = vtkwrap(mesh, ws, name="mixed", mixed_cell_policy="first")
        assert selected is not None
        assert selected.name == "mixed"


@pytest.mark.parametrize("existing", [False, True])
def test_write_geoh5_preflights_mixed_cells_before_workspace_changes(
    tmp_path: Path, existing: bool,
):
    path = tmp_path / "mixed.geoh5"
    if existing:
        with Workspace.create(path) as ws:
            Points.create(ws, name="seed", vertices=[[0., 0., 0.]])
    valid = pyvista.PointSet(np.array([[5., 0., 0.]]))
    valid.user_dict["gh5_name"] = "valid"
    mixed = pyvista.PolyData(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]))
    mixed.lines = np.array([3, 0, 1, 2])
    mixed.user_dict["gh5_name"] = "mixed"

    with pytest.raises(ValueError, match="Mixed-cell datasets"):
        write_geoh5([valid, mixed], path)

    if not existing:
        assert not path.exists()
    else:
        with Workspace(path, mode="r") as ws:
            assert ws.get_entity("seed")[0] is not None
            assert ws.get_entity("valid") == [None]
            assert ws.get_entity("mixed") == [None]


def test_float_validation_checks_large_arrays_after_first_chunk(tmp_path: Path):
    count = 262_145
    mesh = pyvista.PointSet(np.zeros((count, 3)))
    values = np.ones(count, dtype=np.float64)
    values[-1] = 1e300
    mesh.point_data["values"] = values
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"values.*cannot be stored"):
        write_geoh5(mesh, path, entity_name="invalid")

    with Workspace(path, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_float_values_roundtrip_at_geoh5_float_precision(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind)
    association = "point_data" if kind in ("points", "curve", "surface") else "cell_data"
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    sentinel = np.float32(FLOAT_NDV)
    values = np.resize(
        np.array([
            1.123456789012345, np.nan, np.inf, -np.inf, 0,
            np.nextafter(sentinel, np.float32(0)),
            np.nextafter(sentinel, np.float32(np.inf)),
            np.nextafter(np.float32(0), np.float32(1)),
        ], dtype=np.float64),
        count,
    )
    getattr(mesh, association)["values"] = values
    path = tmp_path / "out.geoh5"

    write_geoh5(mesh, path, entity_name="model")
    restored = getattr(read_geoh5(path)["model"], association)["values"]
    np.testing.assert_array_equal(restored, values.astype(np.float32))


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_read_float64_native_channel_preserves_precision(
    tmp_path: Path, kind: str, byteorder: str,
):
    mesh = _roundtrip_mesh(kind)
    association = "point_data" if kind in ("points", "curve", "surface") else "cell_data"
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    source_values = np.resize(np.array([
        1.123456789012345, 1e300, 1e-300, np.float64(np.float32(FLOAT_NDV)),
        FLOAT_NDV, np.nan,
    ]), count)
    expected = source_values.copy()
    expected[expected == FLOAT_NDV] = np.nan
    getattr(mesh, association)["values"] = np.ones(count)
    path = tmp_path / "source.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("model")[0]
        entity_uid = entity.uid
        data_uid = entity.get_data("values")[0].uid
        if kind in ("blockmodel", "structured"):
            n_u, n_v, n_z = entity.shape
            native_values = source_values.reshape((n_u, n_v, n_z), order="F")
            native_values = native_values.transpose(1, 0, 2).flatten(order="C")
        else:
            native_values = source_values
    with h5py.File(path, "r+") as file:
        group = file["GEOSCIENCE"]["Data"][f"{{{data_uid}}}"]
        del group["Data"]
        group.create_dataset("Data", data=native_values.astype(f"{byteorder}f8"))

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("model")[0]
        data = entity.get_data("values")[0]
        assert data._values is None
        direct = geoh5wrap(entity)
        assert data._values is None
    full = read_geoh5(path)["model"]
    selected = read_geoh5_entities(path, entity_uid)[0]
    for restored in (direct, full, selected):
        np.testing.assert_array_equal(getattr(restored, association)["values"], expected)
        assert getattr(restored, association)["values"].dtype == np.float64
    with h5py.File(path, "r") as file:
        actual = file["GEOSCIENCE"]["Data"][f"{{{data_uid}}}"]["Data"][:]
    np.testing.assert_array_equal(actual, native_values)


def test_short_float64_channel_is_padded_without_losing_precision(tmp_path: Path):
    mesh = _roundtrip_mesh("points")
    mesh.point_data["values"] = np.ones(mesh.n_points)
    path = tmp_path / "source.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("model")[0]
        entity_uid = entity.uid
        data_uid = entity.get_data("values")[0].uid
    values = np.array([1.123456789012345, 1e300])
    with h5py.File(path, "r+") as file:
        group = file["GEOSCIENCE"]["Data"][f"{{{data_uid}}}"]
        del group["Data"]
        group.create_dataset("Data", data=values)
    expected = np.r_[values, np.full(mesh.n_points - len(values), np.nan)]

    for restored in (read_geoh5(path)["model"], read_geoh5_entities(path, entity_uid)[0]):
        np.testing.assert_array_equal(restored.point_data["values"], expected)


def test_big_endian_float32_nodata_is_decoded_by_all_read_paths(tmp_path: Path):
    mesh = _roundtrip_mesh("points")
    mesh.point_data["values"] = np.ones(mesh.n_points)
    path = tmp_path / "source.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("model")[0]
        entity_uid = entity.uid
        data_uid = entity.get_data("values")[0].uid
    values = np.resize(np.array([FLOAT_NDV, 1.5], dtype=">f4"), mesh.n_points)
    with h5py.File(path, "r+") as file:
        group = file["GEOSCIENCE"]["Data"][f"{{{data_uid}}}"]
        del group["Data"]
        group.create_dataset("Data", data=values)
    with Workspace(path, mode="r") as ws:
        direct = geoh5wrap(ws.get_entity(entity_uid)[0])
    expected = values.astype(np.float32)
    expected[expected == np.float32(FLOAT_NDV)] = np.nan

    for restored in (direct, read_geoh5(path)["model"], read_geoh5_entities(path, entity_uid)[0]):
        np.testing.assert_array_equal(restored.point_data["values"], expected)


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("surface", "cell_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
@pytest.mark.parametrize("labels", [["A", "a"], ["Unknown", "unknown"], ["unknown", "B"]])
def test_export_rejects_case_colliding_labels_before_creating_entity(
    tmp_path: Path, kind: str, association: str, labels: list[str],
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    getattr(mesh, association)["labels"] = np.resize(labels, count)
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"labels.*case-insensitively"):
        write_geoh5(mesh, path, entity_name="invalid")

    with Workspace(path, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_text_components_roundtrip_with_case_differences_between_components(
    tmp_path: Path, kind: str,
):
    mesh = _roundtrip_mesh(kind)
    association = "point_data" if kind in ("points", "curve", "surface") else "cell_data"
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    values = np.resize(np.array(["A", "a", "B", "b"]), (count, 2))
    getattr(mesh, association)["labels"] = values
    path = tmp_path / "out.geoh5"

    write_geoh5(mesh, path, entity_name="model")
    restored = read_geoh5(path, referenced_labels=True)["model"]

    arrays = getattr(restored, association)
    np.testing.assert_array_equal(arrays["labels_0_names"], values[:, 0])
    np.testing.assert_array_equal(arrays["labels_1_names"], values[:, 1])


@pytest.mark.parametrize(
    "kind", ["points", "curve", "surface", "grid2d", "blockmodel", "structured"]
)
def test_split_component_name_collision_fails_before_batch_writes(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind)
    association = "point_data" if kind in ("points", "curve", "surface") else "cell_data"
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    arrays = getattr(mesh, association)
    arrays["vector"] = np.ones((count, 2))
    arrays["vector_0"] = np.arange(count, dtype=float)
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"vector_0.*collides"):
        write_geoh5(mesh, path, entity_name="invalid")

    assert not path.exists()


@pytest.mark.parametrize("kind", ["curve", "surface"])
def test_shared_name_across_associations_preserves_existing_export_behavior(
    tmp_path: Path, kind: str,
):
    mesh = _roundtrip_mesh(kind)
    mesh.point_data["sample"] = np.arange(mesh.n_points)
    mesh.cell_data["sample"] = np.arange(mesh.n_cells)
    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    restored = read_geoh5(path)["model"]
    np.testing.assert_array_equal(restored.point_data["sample"], mesh.point_data["sample"])
    np.testing.assert_array_equal(restored.cell_data["sample(1)"], mesh.cell_data["sample"])


def test_generated_cross_association_name_does_not_consume_another_channel(tmp_path: Path):
    mesh = _roundtrip_mesh("curve")
    mesh.point_data["sample"] = np.arange(mesh.n_points)
    mesh.cell_data["sample"] = np.arange(mesh.n_cells)
    mesh.cell_data["sample(1)"] = np.arange(mesh.n_cells) + 10
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"sample\(1\).*collides"):
        write_geoh5(mesh, path)

    assert not path.exists()


@pytest.mark.parametrize("kind", ["curve", "surface"])
def test_distinct_case_ordinary_channel_names_remain_distinct(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind)
    mesh.point_data["Rock"] = np.arange(mesh.n_points)
    mesh.cell_data["rock"] = np.arange(mesh.n_cells)
    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    restored = read_geoh5(path)["model"]
    np.testing.assert_array_equal(restored.point_data["Rock"], mesh.point_data["Rock"])
    np.testing.assert_array_equal(restored.cell_data["rock"], mesh.cell_data["rock"])


@pytest.mark.parametrize("kind", ["points", "grid2d", "blockmodel"])
def test_native_colour_does_not_collide_with_component_suffix_name(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind)
    association = "point_data" if kind == "points" else "cell_data"
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    arrays = getattr(mesh, association)
    arrays["colour"] = np.ones((count, 3), dtype=np.uint8)
    arrays["colour_x"] = np.arange(count, dtype=np.int32)
    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="model")
    restored = getattr(read_geoh5(path)["model"], association)
    np.testing.assert_array_equal(restored["colour"][:, :3], arrays["colour"])
    np.testing.assert_array_equal(restored["colour_x"], arrays["colour_x"])


def test_surface_colour_components_are_checked_for_collisions(tmp_path: Path):
    mesh = _roundtrip_mesh("surface")
    mesh.point_data["colour"] = np.ones((mesh.n_points, 3), dtype=np.uint8)
    mesh.point_data["colour_x"] = np.arange(mesh.n_points)
    path = tmp_path / "out.geoh5"
    with pytest.raises(ValueError, match=r"colour_x.*collides"):
        write_geoh5(mesh, path)
    assert not path.exists()


def test_export_rejects_case_collision_in_one_text_component(tmp_path: Path):
    mesh = _roundtrip_mesh("points")
    mesh.point_data["labels"] = np.array([["ok", "A"], ["ok", "a"]] * 2)
    path = tmp_path / "out.geoh5"

    with pytest.raises(ValueError, match=r"labels_1.*case-insensitively"):
        write_geoh5(mesh, path, entity_name="invalid")

    with Workspace(path, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize(
    ("kind", "association"),
    [
        ("points", "point_data"),
        ("curve", "cell_data"),
        ("surface", "point_data"),
        ("grid2d", "cell_data"),
        ("blockmodel", "cell_data"),
        ("structured", "cell_data"),
    ],
)
def test_signed_integer_boundaries_survive_persisted_roundtrip(
    tmp_path: Path, kind: str, association: str,
):
    mesh = _roundtrip_mesh(kind)
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    values = np.resize(np.array([-(2**31), 2**31 - 1], dtype=np.int64), count)
    getattr(mesh, association)["boundary"] = values
    path = tmp_path / "out.geoh5"

    write_geoh5(mesh, path, entity_name="boundary")
    restored = read_geoh5(path)["boundary"]

    np.testing.assert_array_equal(getattr(restored, association)["boundary"], values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["surface", "curve", "vertices", "pointset"])
def test_write_geoh5_preserves_utm_vertices(tmp_path: Path, dtype, kind):
    points = UTM_VERTICES[:4].astype(dtype)
    if kind == "surface":
        mesh = pyvista.PolyData(points, faces=[3, 0, 1, 2, 3, 0, 2, 3])
        entity_type = Surface
        cells = np.array([[0, 1, 2], [0, 2, 3]])
    elif kind == "curve":
        mesh = pyvista.PolyData(points, lines=[2, 0, 1, 2, 1, 2, 2, 2, 3])
        entity_type = Curve
        cells = np.array([[0, 1], [1, 2], [2, 3]])
    else:
        mesh = pyvista.PointSet(points) if kind == "pointset" else pyvista.PolyData(points)
        entity_type = Points
        cells = None
    mesh.point_data["sample"] = np.arange(mesh.n_points, dtype=float)
    if cells is not None:
        mesh.cell_data["grade"] = np.arange(mesh.n_cells, dtype=float) + 10
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "utm", "visible": False, "colour": [12, 34, 56]},
    }
    original = mesh.copy(deep=True)
    path = tmp_path / "utm.geoh5"

    write_geoh5(mesh, path)

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("utm")[0]
        assert isinstance(entity, entity_type)
        np.testing.assert_array_equal(entity.vertices, points)
        if cells is not None:
            np.testing.assert_array_equal(entity.cells, cells)
        np.testing.assert_array_equal(entity.get_data("sample")[0].values, mesh["sample"])
        if cells is not None:
            np.testing.assert_array_equal(entity.get_data("grade")[0].values, mesh["grade"])
        assert not entity.visible
        assert list(entity.visual_parameters.colour) == [12, 34, 56]
        assert set(entity.get_data_list()) == (
            {"sample", "grade", "Visual Parameters"}
            if cells is not None else {"sample", "Visual Parameters"}
        )
    restored = read_geoh5(path)["utm"]
    np.testing.assert_array_equal(restored.points, points)
    _assert_mesh_unchanged(mesh, original)
    assert mesh.points.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["surface", "curve", "vertices"])
def test_write_geoh5_mixed_cells_preserve_precision_and_selection(tmp_path: Path, dtype, kind):
    points = UTM_VERTICES.astype(dtype)
    if kind == "surface":
        mesh = pyvista.PolyData(points, faces=[3, 1, 3, 4, 4, 0, 1, 2, 3])
        expected_indices = [1, 3, 4]
        expected_cells = [[0, 1, 2]]
        entity_type = Surface
    elif kind == "curve":
        mesh = pyvista.PolyData(points, lines=[2, 1, 4, 3, 0, 2, 3])
        expected_indices = [1, 4]
        expected_cells = [[0, 1]]
        entity_type = Curve
    else:
        mesh = pyvista.PolyData(points, verts=[1, 4], faces=[3, 0, 1, 2])
        expected_indices = [4]
        expected_cells = None
        entity_type = Points
    mesh.point_data["sample"] = np.arange(mesh.n_points, dtype=float)
    if expected_cells is not None:
        mesh.cell_data["grade"] = np.array([10., 20.])
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "display": {"name": "selected", "visible": False, "colour": [12, 34, 56]},
    }
    original = mesh.copy(deep=True)
    path = tmp_path / "mixed.geoh5"

    write_geoh5(mesh, path, mixed_cell_policy="first")

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("selected")[0]
        assert isinstance(entity, entity_type)
        np.testing.assert_array_equal(entity.vertices, points[expected_indices])
        if expected_cells is not None:
            np.testing.assert_array_equal(entity.cells, expected_cells)
        np.testing.assert_array_equal(
            entity.get_data("sample")[0].values, mesh["sample"][expected_indices],
        )
        if expected_cells is not None:
            np.testing.assert_array_equal(entity.get_data("grade")[0].values, [10.])
        assert set(entity.get_data_list()) == (
            {"sample", "grade", "Visual Parameters"} if expected_cells is not None
            else {"sample", "Visual Parameters"}
        )
        assert not entity.visible
        assert list(entity.visual_parameters.colour) == [12, 34, 56]
    restored = read_geoh5(path)["selected"]
    np.testing.assert_array_equal(restored.points, points[expected_indices])
    _assert_mesh_unchanged(mesh, original)
    assert mesh.points.dtype == dtype


@pytest.mark.parametrize("unstructured", [False, True])
def test_polyline_export_preserves_segments_and_cell_data(tmp_path: Path, unstructured: bool):
    mesh = pyvista.PolyData(UTM_VERTICES.copy(), lines=[3, 0, 1, 2, 4, 1, 2, 3, 4])
    mesh.point_data["sample"] = np.arange(5, dtype=float)
    mesh.cell_data["rock"] = np.array([3, 10], dtype=np.int32)
    mesh.cell_data["rock_names"] = np.array(["A", "B"])
    mesh.user_dict["geoh5"] = {
        "schema_version": 1,
        "arrays": {"rock": {
            "name": "rock", "association": "CELL", "vtk_association": "cell",
            "primitive_type": "REFERENCED",
            "value_map": {"0": "Unknown", "3": "A", "10": "B"},
            "labels_array": "rock_names",
        }},
    }
    if unstructured:
        mesh = mesh.cast_to_unstructured_grid()
    original = mesh.copy(deep=True)
    path = tmp_path / "polyline.geoh5"

    write_geoh5(mesh, path, entity_name="polyline")

    with Workspace(path, mode="r") as ws:
        curve = ws.get_entity("polyline")[0]
        np.testing.assert_array_equal(curve.vertices, UTM_VERTICES)
        np.testing.assert_array_equal(curve.cells, [[0, 1], [1, 2], [1, 2], [2, 3], [3, 4]])
        np.testing.assert_array_equal(curve.get_data("sample")[0].values, np.arange(5))
        rock = curve.get_data("rock")[0]
        np.testing.assert_array_equal(rock.values, [3, 3, 10, 10, 10])
        assert rock.association.name == "CELL"
        assert rock.entity_type.primitive_type.name == "REFERENCED"
        assert not curve.get_data("rock_names")
    restored = read_geoh5(path, referenced_labels=True)["polyline"]
    np.testing.assert_array_equal(restored.cell_data["rock_names"], ["A", "A", "B", "B", "B"])
    _assert_mesh_unchanged(mesh, original)


@pytest.mark.parametrize("kind", ["curve", "surface"])
def test_unstructured_grid_export_preserves_geometry_and_data(tmp_path: Path, kind: str):
    mesh = _roundtrip_mesh(kind).cast_to_unstructured_grid()
    mesh.point_data["sample"] = np.arange(mesh.n_points)
    mesh.cell_data["grade"] = np.arange(mesh.n_cells) + 10
    mesh.user_dict["geoh5"] = {"schema_version": 1}
    original = mesh.copy(deep=True)
    path = tmp_path / "unstructured.geoh5"

    write_geoh5(mesh, path, entity_name=kind)

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity(kind)[0]
        np.testing.assert_array_equal(entity.vertices, mesh.points)
        np.testing.assert_array_equal(
            entity.cells, [mesh.get_cell(i).point_ids for i in range(mesh.n_cells)],
        )
        np.testing.assert_array_equal(
            entity.get_data("sample")[0].values, mesh.point_data["sample"],
        )
        np.testing.assert_array_equal(entity.get_data("grade")[0].values, mesh.cell_data["grade"])
    _assert_mesh_unchanged(mesh, original)


@pytest.mark.parametrize("container", ["single", "list", "multiblock"])
def test_write_geoh5_preserves_ten_centimetre_gap(tmp_path: Path, container):
    lower = pyvista.PolyData(UTM_VERTICES[:3].copy(), faces=[3, 0, 1, 2])
    upper = pyvista.PolyData(
        UTM_VERTICES[:3] + np.array([0., 0.1, 0.]), faces=[3, 0, 1, 2],
    )
    lower.user_dict["gh5_name"] = "lower"
    upper.user_dict["gh5_name"] = "upper"
    path = tmp_path / "gap.geoh5"
    if container == "single":
        write_geoh5(lower, path)
        write_geoh5(upper, path)
    elif container == "list":
        write_geoh5([lower, upper], path)
    else:
        write_geoh5(pyvista.MultiBlock([lower, upper]), path)
    with Workspace(path, mode="r") as ws:
        lower_vertices = ws.get_entity("lower")[0].vertices
        upper_vertices = ws.get_entity("upper")[0].vertices
        np.testing.assert_array_equal(lower_vertices, lower.points)
        np.testing.assert_array_equal(upper_vertices, upper.points)
        np.testing.assert_allclose(
            upper_vertices[:, 1] - lower_vertices[:, 1], 0.1, rtol=0, atol=1e-9,
        )


@pytest.mark.parametrize("nested", [False, True])
def test_write_geoh5_keeps_blocks_with_duplicate_names(tmp_path: Path, nested):
    data = pyvista.MultiBlock()
    data.append(pyvista.PolyData(VERTICES), name="same")
    data.append(pyvista.PolyData(VERTICES + 5), name="same")
    if nested:
        data = pyvista.MultiBlock({"outer": data})
    path = tmp_path / "duplicates.geoh5"

    write_geoh5(data, path, entity_name="pts")

    with Workspace(path, mode="r") as ws:
        # geoh5py renames the second entity to "pts(1)".
        written = sorted(
            entity.vertices[0, 0] for entity in ws.objects if entity.name.startswith("pts")
        )
    assert written == [0.0, 5.0]


def test_write_geoh5_numbers_identical_unnamed_objects_by_position(
    tmp_path: Path, caplog, capsys,
):
    path = tmp_path / "unnamed.geoh5"

    with caplog.at_level("INFO"):
        write_geoh5([pyvista.PolyData(VERTICES), pyvista.PolyData(VERTICES)], path)

    assert capsys.readouterr().out == ""
    assert "Creating new workspace" in caplog.text
    assert "Using default name: PolyData_0" in caplog.text
    assert "Using default name: PolyData_1" in caplog.text

    with Workspace(path, mode="r") as ws:
        assert {entity.name for entity in ws.objects} == {"PolyData_0", "PolyData_1"}


@pytest.mark.parametrize("compression", [None, 0, 9])
def test_write_geoh5_applies_compression_to_every_array(tmp_path: Path, compression):
    surface = pyvista.PolyData(UTM_VERTICES[:3].copy(), faces=[3, 0, 1, 2])
    curve = pyvista.PolyData(UTM_VERTICES[:3].copy(), lines=[2, 0, 1, 2, 1, 2])
    for mesh in (surface, curve):
        mesh.point_data["sample"] = np.arange(3.0)
        mesh.cell_data["label"] = np.array(["ore"] * mesh.n_cells)
    grid = pyvista.ImageData(dimensions=(3, 3, 1))
    grid.cell_data["grade"] = np.arange(4.0)
    volume = pyvista.ImageData(dimensions=(3, 3, 3))
    volume.cell_data["grade"] = np.arange(8.0)
    structured = volume.cast_to_structured_grid()
    data = [surface, curve, pyvista.PointSet(VERTICES), grid, volume, structured]
    path = tmp_path / "compressed.geoh5"
    options = {} if compression is None else {"compression": compression}

    write_geoh5(data, path, **options)

    levels = {}

    def record(name, item):
        # geoh5py always writes label dictionaries ("Value map") at level 9.
        is_array = isinstance(item, h5py.Dataset) and not name.endswith("Value map")
        if is_array and item.compression == "gzip":
            levels[name] = item.compression_opts

    with h5py.File(path, "r") as file:
        file.visititems(record)
    written = {name.rsplit("/", 1)[-1] for name in levels}
    assert {"Vertices", "Cells", "Data", "U cell delimiters"} <= written
    assert set(levels.values()) == {2 if compression is None else compression}


@pytest.mark.parametrize("compression", [-1, 10, 2.0])
def test_write_geoh5_rejects_invalid_compression(tmp_path: Path, compression):
    path = tmp_path / "invalid.geoh5"

    with pytest.raises(ValueError, match="compression"):
        write_geoh5(pyvista.PointSet(VERTICES), path, compression=compression)

    assert not path.exists()


def test_vtkwrap_preserves_precision_and_existing_id_arrays(tmp_path: Path):
    mesh = pyvista.PolyData(
        UTM_VERTICES.copy(), faces=[3, 1, 3, 4, 4, 0, 1, 2, 3],
    )
    mesh.point_data["vtkOriginalPointIds"] = np.arange(5) + 100
    mesh.cell_data["vtkOriginalCellIds"] = np.array([200, 201])
    mesh.set_active_scalars("vtkOriginalPointIds")
    mesh.user_dict["gh5_name"] = "direct"
    original = mesh.copy(deep=True)
    path = tmp_path / "direct.geoh5"

    with Workspace.create(path) as ws:
        vtkwrap(mesh, ws, name="direct", mixed_cell_policy="first")

    with Workspace(path, mode="r") as ws:
        entity = ws.get_entity("direct")[0]
        np.testing.assert_array_equal(entity.vertices, UTM_VERTICES[[1, 3, 4]])
        np.testing.assert_array_equal(entity.cells, [[0, 1, 2]])
        np.testing.assert_array_equal(
            entity.get_data("vtkOriginalPointIds")[0].values, [101, 103, 104],
        )
        np.testing.assert_array_equal(
            entity.get_data("vtkOriginalCellIds")[0].values, [200],
        )
        assert set(entity.get_data_list()) == {"vtkOriginalPointIds", "vtkOriginalCellIds"}
    _assert_mesh_unchanged(mesh, original)


@pytest.fixture
def mixed_visibility_workspace(tmp_path: Path) -> Path:
    path = tmp_path / "mixed.geoh5"
    with Workspace.create(path) as ws:
        Points.create(workspace=ws, name="shown", vertices=VERTICES)
        hidden = Points.create(workspace=ws, name="hidden", vertices=VERTICES)
        hidden.visible = False
    return path


def _names(blocks) -> set[str]:
    return {
        blocks[i].user_dict["geoh5"]["display"]["name"]
        for i in range(blocks.n_blocks)
    }


def test_read_geoh5_loads_all_by_default(mixed_visibility_workspace: Path):
    blocks = read_geoh5(mixed_visibility_workspace)
    assert _names(blocks) == {"shown", "hidden"}


@pytest.mark.parametrize("mode", ["w", "w-", "x", "a", "invalid"])
def test_read_geoh5_rejects_creating_modes_without_changing_source(
    mixed_visibility_workspace: Path, mode: str,
):
    before = mixed_visibility_workspace.read_bytes()
    with pytest.raises(ValueError, match="mode must be"):
        read_geoh5(mixed_visibility_workspace, mode=mode)
    assert mixed_visibility_workspace.read_bytes() == before
    assert _names(read_geoh5(mixed_visibility_workspace)) == {"shown", "hidden"}


def test_read_geoh5_accepts_existing_read_write_mode(mixed_visibility_workspace: Path):
    assert _names(read_geoh5(mixed_visibility_workspace, mode="r+")) == {"shown", "hidden"}


def test_read_geoh5_load_only_visible(mixed_visibility_workspace: Path):
    blocks = read_geoh5(mixed_visibility_workspace, load_only_visible=True)
    assert _names(blocks) == {"shown"}
    assert blocks[0].user_dict["geoh5"]["display"]["visible"] is True


def test_read_geoh5_variable_spacing_returns_structured_grid(tmp_path: Path):
    path = tmp_path / "variable.geoh5"
    with Workspace.create(path) as ws:
        BlockModel.create(
            ws, name="variable",
            u_cell_delimiters=np.array([0.0, 1.0, 3.0]),
            v_cell_delimiters=np.array([0.0, 1.0, 2.0]),
            z_cell_delimiters=np.array([0.0, 1.0, 2.0]),
        )
    assert isinstance(read_geoh5(path)["variable"], pyvista.StructuredGrid)


def test_write_geoh5_structured_grid(tmp_path: Path):
    grid = pyvista.RectilinearGrid(
        np.array([0.0, 1.0, 3.0]),
        np.array([0.0, 2.0, 5.0, 9.0]),
        np.array([0.0, 1.0, 4.0]),
    ).cast_to_structured_grid().rotate_z(30, inplace=False)
    grid.cell_data["grade"] = np.arange(grid.n_cells, dtype=float)
    path = tmp_path / "structured.geoh5"
    write_geoh5(grid, path, entity_name="structured")
    restored = read_geoh5(path)["structured"]
    assert isinstance(restored, pyvista.StructuredGrid)
    np.testing.assert_allclose(restored.points, grid.points, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(restored["grade"], grid["grade"])


@pytest.mark.parametrize("rotation", [0.0, 30.0, -90.0])
def test_rotated_descending_blockmodel_write_read(tmp_path: Path, rotation: float):
    from geoh5vista.converters.blockmodel import blockmodel_to_vtk

    with Workspace.create(tmp_path / "source.geoh5") as ws:
        bm = BlockModel.create(
            ws, name="model", rotation=rotation,
            origin=(650000.123456, 5500000.234567, 1200.345678),
            u_cell_delimiters=np.array([100., 110., 120.]),
            v_cell_delimiters=np.array([-40., -20., 0., 20.]),
            z_cell_delimiters=np.array([-50., -55., -60., -65., -70.]),
        )
        bm.add_data({
            "density": {
                "association": "CELL", "values": np.arange(bm.n_cells, dtype=float),
            },
        })
        mesh = blockmodel_to_vtk(bm)
    destination = tmp_path / "roundtrip.geoh5"
    write_geoh5(mesh, destination)
    restored = read_geoh5(destination)["model"]
    np.testing.assert_allclose(
        restored.cell_centers().points, mesh.cell_centers().points,
        rtol=0, atol=1e-8,
    )
    np.testing.assert_array_equal(restored["density"], mesh["density"])


def test_vtk_dispatch_keys_use_cell_type_names():
    names = {cell_type.name for cell_type in pyvista.CellType}
    suffixes = {key.split("_", 1)[1] for key in VTKWRAPPERS if key != "PointSet"}

    assert suffixes <= names


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ("invalid", "geoh5 metadata must be a dictionary"),
        ({"schema_version": 1, "drillhole": "invalid"}, "geoh5.drillhole must be a dictionary"),
    ],
)
def test_malformed_export_metadata_is_rejected_before_writing(tmp_path, metadata, message):
    mesh = pyvista.PointSet(VERTICES)
    mesh.user_dict["geoh5"] = metadata
    path = tmp_path / "out.geoh5"

    with pytest.raises(TypeError, match=message):
        write_geoh5(mesh, path, entity_name="points")
    assert not path.exists()
    with Workspace() as ws:
        with pytest.raises(TypeError, match=message):
            vtkwrap(mesh, ws)
        assert not ws.objects


@pytest.mark.parametrize("container", [list, pyvista.MultiBlock])
def test_write_geoh5_rejects_items_that_are_not_datasets(tmp_path, container):
    path = tmp_path / "out.geoh5"

    with pytest.raises(TypeError, match="Item 1 is a NoneType"):
        write_geoh5(container([pyvista.PointSet(VERTICES), None]), path)
    assert not path.exists()


def test_vtkwrap_directs_multiblock_to_write_geoh5():
    with Workspace() as ws, pytest.raises(ValueError, match="use write_geoh5 for a MultiBlock"):
        vtkwrap(pyvista.MultiBlock([pyvista.PointSet(VERTICES)]), ws)
