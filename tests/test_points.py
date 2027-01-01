"""Tests for the points module."""

from pathlib import Path

import numpy as np
import pytest
import pyvista
from geoh5py.objects.points import Points
from geoh5py.workspace import Workspace

from geoh5vista import read_geoh5, read_geoh5_entities, write_geoh5
from geoh5vista.converters.arrays import add_data_to_geoh5
from geoh5vista.converters.points import (
    points_geom_to_vtk,
    points_to_vtk,
    vtk_geom_to_points,
    vtk_to_points,
)

# ---------------------------------------------------------------------------
# Known geometry shared across all tests
# ---------------------------------------------------------------------------
VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
    dtype=float,
)
FLOAT_VALUES = np.array([1.1, 2.2, 3.3, 4.4], dtype=float)
INT_VALUES = np.array([10, 20, 30, 40], dtype=int)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def geoh5_points(tmp_path: Path):
    """Create and open a test Points object in a temporary .geoh5 workspace."""
    path = tmp_path / "test_points.geoh5"
    with Workspace.create(path) as ws:
        pts = Points.create(workspace=ws, name="test_points", vertices=VERTICES)
        pts.add_data({
            "elevation": {"type": "float", "association": "VERTEX", "values": FLOAT_VALUES},
            "zone": {"type": "integer", "association": "VERTEX", "values": INT_VALUES},
        })
    with Workspace(path) as ws:
        yield ws.get_entity("test_points")[0]


@pytest.fixture
def vtk_points() -> pyvista.PointSet:
    """Create a PyVista PointSet with the same known geometry."""
    mesh = pyvista.PointSet(VERTICES)
    mesh["elevation"] = FLOAT_VALUES
    return mesh


# ---------------------------------------------------------------------------
# points_geom_to_vtk — geometry conversion (read direction)
# ---------------------------------------------------------------------------

def test_points_geom_to_vtk_point_count(geoh5_points: Points):
    result = points_geom_to_vtk(geoh5_points)
    assert result.n_points == len(VERTICES)


def test_points_geom_to_vtk_positions(geoh5_points: Points):
    result = points_geom_to_vtk(geoh5_points)
    np.testing.assert_allclose(result.points, VERTICES)


def test_points_geom_to_vtk_returns_pointset(geoh5_points: Points):
    result = points_geom_to_vtk(geoh5_points)
    assert isinstance(result, pyvista.PointSet)


# ---------------------------------------------------------------------------
# points_to_vtk — data and metadata transfer (read direction)
# ---------------------------------------------------------------------------

def test_points_to_vtk_transfers_float_data(geoh5_points: Points):
    result = points_to_vtk(geoh5_points)
    assert "elevation" in result.array_names
    np.testing.assert_allclose(result["elevation"], FLOAT_VALUES)


def test_points_to_vtk_transfers_int_data(geoh5_points: Points):
    result = points_to_vtk(geoh5_points)
    assert "zone" in result.array_names
    np.testing.assert_array_equal(result["zone"], INT_VALUES)


def test_points_to_vtk_metadata_name(geoh5_points: Points):
    result = points_to_vtk(geoh5_points)
    assert result.user_dict["geoh5"]["display"]["name"] == "test_points"


def test_points_to_vtk_metadata_entity_type(geoh5_points: Points):
    result = points_to_vtk(geoh5_points)
    assert result.user_dict["geoh5"]["source"]["entity_type"] == "Points"


def test_points_to_vtk_no_data_does_not_raise(tmp_path: Path):
    """A Points object with no data should convert without error."""
    path = tmp_path / "bare.geoh5"
    with Workspace.create(path) as ws:
        Points.create(workspace=ws, name="bare", vertices=VERTICES)
    with Workspace(path) as ws:
        pts = ws.get_entity("bare")[0]
        result = points_to_vtk(pts)
    assert result.n_points == len(VERTICES)


# ---------------------------------------------------------------------------
# vtk_geom_to_points — geometry write (VTK → geoh5 direction)
# ---------------------------------------------------------------------------

def test_vtk_geom_to_points_vertices(vtk_points: pyvista.PointSet, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_points(vtk_points, ws, "out_points")
        np.testing.assert_allclose(result.vertices, VERTICES)


def test_vtk_geom_to_points_name(vtk_points: pyvista.PointSet, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_points(vtk_points, ws, "my_points")
        assert result.name == "my_points"


# ---------------------------------------------------------------------------
# Round-trip — write and read back end-to-end
# ---------------------------------------------------------------------------

def test_round_trip_geometry(tmp_path: Path):
    """geoh5 → VTK → geoh5 → assert vertex positions are preserved."""
    src = tmp_path / "source.geoh5"
    dst = tmp_path / "dest.geoh5"

    with Workspace.create(src) as ws:
        Points.create(workspace=ws, name="pts", vertices=VERTICES)

    with Workspace(src) as ws:
        pts = ws.get_entity("pts")[0]
        vtk = points_geom_to_vtk(pts)

    with Workspace.create(dst) as ws:
        result = vtk_geom_to_points(vtk, ws, "pts_rt")
        np.testing.assert_allclose(result.vertices, VERTICES)


def test_vtk_to_points_writes_uint8_rgb_as_colour_and_splits_vectors(tmp_path: Path):
    mesh = pyvista.PolyData(VERTICES)
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]], dtype=np.uint8)
    normals = np.eye(4, 3)
    mesh.point_data["RGB"] = rgb
    mesh.point_data["Normals"] = normals

    with Workspace.create(tmp_path / "colour.geoh5") as ws:
        result = vtk_to_points(mesh, ws, "colour")
        colour = result.get_data("RGB")[0].values
        np.testing.assert_array_equal(np.c_[colour["r"], colour["g"], colour["b"]], rgb)
        assert not result.get_data("Normals")
        for i, axis in enumerate("xyz"):
            np.testing.assert_allclose(result.get_data(f"Normals_{axis}")[0].values, normals[:, i])


@pytest.mark.parametrize("topology", ["vertices", "polyvertex", "mixed"])
def test_points_export_rejects_vertex_cell_data_without_mutation(tmp_path: Path, topology: str):
    if topology == "polyvertex":
        mesh = pyvista.PolyData(VERTICES.copy(), verts=[4, 0, 1, 2, 3])
    else:
        mesh = pyvista.PolyData(VERTICES.copy())
        if topology == "mixed":
            mesh.lines = [2, 0, 1]
    mesh.point_data["point_values"] = np.arange(mesh.n_points)
    mesh.cell_data["cell_values"] = np.arange(mesh.n_cells) + 10
    before = mesh.copy(deep=True)
    target = tmp_path / "target.geoh5"

    with pytest.raises(ValueError, match="Points cannot preserve cell data"):
        write_geoh5(
            mesh, target, entity_name="invalid",
            mixed_cell_policy="first" if topology == "mixed" else "reject",
        )

    with Workspace(target, mode="r") as ws:
        assert ws.get_entity("invalid") == [None]
    np.testing.assert_array_equal(mesh.points, before.points)
    np.testing.assert_array_equal(
        mesh.point_data["point_values"], before.point_data["point_values"],
    )
    np.testing.assert_array_equal(mesh.cell_data["cell_values"], before.cell_data["cell_values"])
    assert list(mesh.field_data) == list(before.field_data)

    if topology != "mixed":
        converted = mesh.cell_data_to_point_data()
        write_geoh5(converted, target, entity_name="valid")
        restored = read_geoh5(target)["valid"]
        np.testing.assert_array_equal(
            restored.point_data["cell_values"], converted.point_data["cell_values"],
        )


@pytest.mark.parametrize("writer", ["converter", "existing"])
def test_points_cell_data_rejection_precedes_entity_mutation(tmp_path: Path, writer: str):
    mesh = pyvista.PolyData(VERTICES.copy())
    mesh.point_data["point_values"] = np.arange(mesh.n_points)
    mesh.cell_data["cell_values"] = np.arange(mesh.n_cells)
    with Workspace.create(tmp_path / "target.geoh5") as ws:
        existing = Points.create(ws, name="existing", vertices=VERTICES)
        existing.add_data({"original": {"association": "VERTEX", "values": INT_VALUES}})
        with pytest.raises(ValueError, match="Points cannot preserve cell data"):
            if writer == "converter":
                vtk_to_points(mesh, ws, "invalid")
            else:
                add_data_to_geoh5(existing, mesh)
        assert ws.get_entity("invalid") == [None]
        assert "point_values" not in existing.get_data_list()
        np.testing.assert_array_equal(existing.get_data("original")[0].values, INT_VALUES)


def test_points_cell_channel_is_rejected_by_all_read_paths(tmp_path: Path):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        obj = Points.create(ws, name="model", vertices=VERTICES)
        obj.add_data({"cell_values": {"association": "CELL", "values": FLOAT_VALUES}})
        uid = obj.uid

    with (
        Workspace(source, mode="r") as ws,
        pytest.raises(ValueError, match="Points cell-associated channel 'cell_values'"),
    ):
        points_to_vtk(ws.get_entity(uid)[0])
    with pytest.raises(ValueError, match="Points cell-associated channel 'cell_values'"):
        read_geoh5(source)
    with pytest.raises(ValueError, match="Points cell-associated channel 'cell_values'"):
        read_geoh5_entities(source, uid)
