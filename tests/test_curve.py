"""Tests for the curve module."""

from pathlib import Path

import numpy as np
import pytest
import pyvista
from geoh5py.objects.curve import Curve
from geoh5py.workspace.workspace import Workspace

from geoh5vista.converters.curve import (
    curve_geom_to_vtk,
    curve_to_vtk,
    vtk_geom_to_curve,
    vtk_to_curve,
)
from geoh5vista.io.readers import read_geoh5
from geoh5vista.io.writers import write_geoh5

# ---------------------------------------------------------------------------
# Known geometry shared across all tests
# ---------------------------------------------------------------------------
VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
    dtype=float,
)
CELLS = np.array([[0, 1], [1, 2], [2, 3]], dtype=int)
FLOAT_VALUES = np.array([0.1, 0.2, 0.3, 0.4], dtype=float)
INT_VALUES = np.array([10, 20, 30, 40], dtype=int)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def geoh5_curve(tmp_path: Path):
    """Create and open a test Curve in a temporary .geoh5 workspace."""
    path = tmp_path / "test_curve.geoh5"
    with Workspace.create(path) as ws:
        crv = Curve.create(
            workspace=ws, name="test_curve", vertices=VERTICES, cells=CELLS
        )
        crv.add_data({
            "elevation": {"type": "float", "association": "VERTEX", "values": FLOAT_VALUES},
            "zone": {"type": "integer", "association": "VERTEX", "values": INT_VALUES},
        })
    # Re-open read-only; yield keeps the workspace alive for the duration of the test
    with Workspace(path) as ws:
        yield ws.get_entity("test_curve")[0]


@pytest.fixture
def vtk_curve() -> pyvista.PolyData:
    """Create a PyVista PolyData with the same known geometry."""
    lines = np.c_[np.full(len(CELLS), 2, dtype=int), CELLS].ravel()
    mesh = pyvista.PolyData()
    mesh.points = VERTICES
    mesh.lines = lines
    mesh["elevation"] = FLOAT_VALUES
    mesh["zone"] = INT_VALUES
    return mesh


# ---------------------------------------------------------------------------
# curve_geom_to_vtk — geometry conversion (read direction)
# ---------------------------------------------------------------------------

def test_curve_geom_to_vtk_point_count(geoh5_curve: Curve):
    result = curve_geom_to_vtk(geoh5_curve)
    assert result.n_points == len(VERTICES)


def test_curve_geom_to_vtk_cell_count(geoh5_curve: Curve):
    result = curve_geom_to_vtk(geoh5_curve)
    assert result.n_cells == len(CELLS)


def test_curve_geom_to_vtk_vertices(geoh5_curve: Curve):
    result = curve_geom_to_vtk(geoh5_curve)
    np.testing.assert_allclose(result.points, VERTICES)


def test_curve_geom_to_vtk_adds_line_index_array(geoh5_curve: Curve):
    # curve_geom_to_vtk derives a "Line Index" from connectivity() —
    # assert the array exists and has one value per cell
    result = curve_geom_to_vtk(geoh5_curve)
    assert "Line Index" in result.array_names
    assert len(result["Line Index"]) == len(CELLS)


# ---------------------------------------------------------------------------
# curve_to_vtk — data and metadata transfer (read direction)
# ---------------------------------------------------------------------------

def test_curve_to_vtk_transfers_float_data(geoh5_curve: Curve):
    result = curve_to_vtk(geoh5_curve)
    assert "elevation" in result.array_names
    np.testing.assert_allclose(result["elevation"], FLOAT_VALUES)


def test_curve_to_vtk_transfers_int_data(geoh5_curve: Curve):
    result = curve_to_vtk(geoh5_curve)
    assert "zone" in result.array_names
    np.testing.assert_array_equal(result["zone"], INT_VALUES)


def test_curve_to_vtk_metadata_name(geoh5_curve: Curve):
    result = curve_to_vtk(geoh5_curve)
    assert result.user_dict["geoh5"]["display"]["name"] == "test_curve"


def test_curve_to_vtk_metadata_entity_type(geoh5_curve: Curve):
    result = curve_to_vtk(geoh5_curve)
    assert result.user_dict["geoh5"]["source"]["entity_type"] == "Curve"


@pytest.mark.parametrize("association", ["point_data", "cell_data"])
def test_polyline_rejects_complex_data_before_triangulation(tmp_path, association):
    mesh = pyvista.PolyData(VERTICES, lines=np.array([4, 0, 1, 2, 3]))
    count = mesh.n_points if association == "point_data" else mesh.n_cells
    getattr(mesh, association)["complex"] = np.full(count, 1 + 2j)
    with Workspace.create(tmp_path / "polyline.geoh5") as ws:
        with pytest.raises(ValueError, match=r"complex.*complex"):
            vtk_to_curve(mesh, ws, name="invalid")
        assert ws.get_entity("invalid") == [None]


def test_curve_to_vtk_no_data_does_not_raise(tmp_path: Path):
    """A curve with no data arrays should convert without error."""
    path = tmp_path / "empty.geoh5"
    with Workspace.create(path) as ws:
        crv = Curve.create(
            workspace=ws, name="bare", vertices=VERTICES, cells=CELLS
        )
    with Workspace(path) as ws:
        crv = ws.get_entity("bare")[0]
        result = curve_to_vtk(crv)
    assert result.n_points == len(VERTICES)


# ---------------------------------------------------------------------------
# vtk_geom_to_curve — geometry write (VTK → geoh5 direction)
# ---------------------------------------------------------------------------

def test_vtk_geom_to_curve_vertices(vtk_curve: pyvista.PolyData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_curve(vtk_curve, ws, "out_curve")
        np.testing.assert_allclose(result.vertices, VERTICES)


def test_vtk_geom_to_curve_cells(vtk_curve: pyvista.PolyData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_curve(vtk_curve, ws, "out_curve")
        np.testing.assert_array_equal(result.cells, CELLS)


@pytest.mark.parametrize("unstructured", [False, True])
def test_vtk_geom_to_curve_expands_polyline(tmp_path: Path, unstructured: bool):
    mesh = pyvista.PolyData(VERTICES, lines=[4, 0, 1, 2, 3])
    if unstructured:
        mesh = mesh.cast_to_unstructured_grid()
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_curve(mesh, ws, "curve")
        np.testing.assert_array_equal(result.cells, CELLS)
        np.testing.assert_array_equal(result.vertices, VERTICES)


def test_vtk_geom_to_curve_rejects_non_line_cells(tmp_path: Path):
    mesh = pyvista.PolyData(VERTICES, faces=[3, 0, 1, 2])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match="only lines or polylines"):
            vtk_geom_to_curve(mesh, ws, "curve")
        assert ws.get_entity("curve") == [None]


def test_vtk_geom_to_curve_rejects_degenerate_polyline(tmp_path: Path):
    mesh = pyvista.PolyData(VERTICES, lines=[1, 0, 3, 1, 2, 3])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match="at least two points"):
            vtk_geom_to_curve(mesh, ws, "curve")
        assert ws.get_entity("curve") == [None]


# ---------------------------------------------------------------------------
# Round-trip — write and read back end-to-end
# ---------------------------------------------------------------------------

def test_round_trip_geometry(tmp_path: Path):
    """geoh5 → VTK → geoh5 → assert vertices and cells are preserved."""
    src = tmp_path / "source.geoh5"
    dst = tmp_path / "dest.geoh5"

    with Workspace.create(src) as ws:
        Curve.create(workspace=ws, name="crv", vertices=VERTICES, cells=CELLS)

    with Workspace(src) as ws:
        crv = ws.get_entity("crv")[0]
        vtk = curve_geom_to_vtk(crv)

    with Workspace.create(dst) as ws:
        result = vtk_geom_to_curve(vtk, ws, "crv_rt")
        np.testing.assert_allclose(result.vertices, VERTICES)
        np.testing.assert_array_equal(result.cells, CELLS)


def test_generated_line_index_does_not_accumulate_across_persisted_roundtrips(tmp_path: Path):
    source = tmp_path / "source.geoh5"
    with Workspace.create(source) as ws:
        Curve.create(ws, name="curve", vertices=VERTICES, cells=CELLS)

    for iteration in range(3):
        mesh = read_geoh5(source)["curve"]
        before = mesh.cell_data["Line Index"].copy()
        if iteration == 0:
            path = tmp_path / "curve.vtp"
            mesh.save(path)
            mesh = pyvista.read(path)
        metadata = dict(mesh.user_dict["geoh5"])
        active_scalars = mesh.active_scalars_info
        destination = tmp_path / f"roundtrip-{iteration}.geoh5"
        write_geoh5(mesh, destination, entity_name="curve")
        np.testing.assert_array_equal(mesh.cell_data["Line Index"], before)
        assert mesh.user_dict["geoh5"] == metadata
        assert mesh.active_scalars_info == active_scalars
        with Workspace(destination, mode="r") as ws:
            assert not ws.get_entity("curve")[0].get_data("Line Index")
        source = destination


@pytest.mark.parametrize("change", ["edit", "remove_metadata"])
def test_edited_or_unmarked_line_index_is_exported(tmp_path: Path, change: str):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        curve = Curve.create(ws, vertices=VERTICES, cells=CELLS)
        mesh = curve_to_vtk(curve)
    if change == "edit":
        mesh.cell_data["Line Index"][:] = [4, 5, 6]
    else:
        metadata = mesh.user_dict["geoh5"]
        del metadata["curve"]
        mesh.user_dict["geoh5"] = metadata
    expected = mesh.cell_data["Line Index"].copy()
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        curve = vtk_to_curve(mesh, ws, "out")
        np.testing.assert_array_equal(curve.get_data("Line Index")[0].values, expected)


def test_source_line_index_names_are_preserved_without_derived_collision(tmp_path: Path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        curve = Curve.create(ws, name="curve", vertices=VERTICES, cells=CELLS)
        curve.add_data({
            "line index": {"association": "CELL", "values": np.array([4, 5, 6])},
            "Line Index [derived]": {"association": "CELL", "values": np.array([7, 8, 9])},
        })
        mesh = curve_to_vtk(curve)
    derived = mesh.user_dict["geoh5"]["curve"]["line_index"]["name"]
    assert derived == "Line Index [derived] 2"
    path = tmp_path / "out.geoh5"
    write_geoh5(mesh, path, entity_name="curve")
    with Workspace(path, mode="r") as ws:
        curve = ws.get_entity("curve")[0]
        np.testing.assert_array_equal(curve.get_data("line index")[0].values, [4, 5, 6])
        np.testing.assert_array_equal(curve.get_data("Line Index [derived]")[0].values, [7, 8, 9])
        assert not curve.get_data(derived)


def test_invalid_line_index_provenance_fails_before_entity_creation(tmp_path: Path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        curve = Curve.create(ws, vertices=VERTICES, cells=CELLS)
        mesh = curve_to_vtk(curve)
    metadata = mesh.user_dict["geoh5"]
    metadata["curve"]["line_index"]["digest"] = None
    mesh.user_dict["geoh5"] = metadata
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(TypeError, match="Line Index metadata"):
            vtk_to_curve(mesh, ws, "invalid")
        assert ws.get_entity("invalid") == [None]
