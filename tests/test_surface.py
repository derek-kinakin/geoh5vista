"""Tests for the surface module."""

from pathlib import Path

import numpy as np
import pytest
import pyvista
from geoh5py.objects.surface import Surface
from geoh5py.workspace import Workspace

from geoh5vista import read_geoh5_entities
from geoh5vista.converters.surface import (
    surface_geom_to_vtk,
    surface_to_vtk,
    vtk_geom_to_surface,
    vtk_to_surface,
)

# ---------------------------------------------------------------------------
# Known geometry shared across all tests — a simple tetrahedron base
# ---------------------------------------------------------------------------
VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 1.0]],
    dtype=float,
)
# Two triangular faces
CELLS = np.array([[0, 1, 2], [0, 1, 3]], dtype=int)
FLOAT_VALUES = np.array([0.5, 1.5, 2.5, 3.5], dtype=float)
INT_VALUES = np.array([1, 2, 3, 4], dtype=int)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def geoh5_surface(tmp_path: Path):
    """Create and open a test Surface in a temporary .geoh5 workspace."""
    path = tmp_path / "test_surface.geoh5"
    with Workspace.create(path) as ws:
        surf = Surface.create(
            workspace=ws, name="test_surface", vertices=VERTICES, cells=CELLS
        )
        surf.add_data({
            "elevation": {"type": "float", "association": "VERTEX", "values": FLOAT_VALUES},
            "zone": {"type": "integer", "association": "VERTEX", "values": INT_VALUES},
        })
    with Workspace(path) as ws:
        yield ws.get_entity("test_surface")[0]


@pytest.fixture
def vtk_surface() -> pyvista.PolyData:
    """Create a PyVista triangular PolyData with the same known geometry."""
    # pyvista.make_tri_mesh is the same helper used by surface_geom_to_vtk
    mesh = pyvista.make_tri_mesh(VERTICES, CELLS)
    mesh["elevation"] = FLOAT_VALUES
    return mesh


# ---------------------------------------------------------------------------
# surface_geom_to_vtk — geometry conversion (read direction)
# ---------------------------------------------------------------------------

def test_surface_geom_to_vtk_point_count(geoh5_surface: Surface):
    result = surface_geom_to_vtk(geoh5_surface)
    assert result.n_points == len(VERTICES)


def test_surface_geom_to_vtk_cell_count(geoh5_surface: Surface):
    result = surface_geom_to_vtk(geoh5_surface)
    assert result.n_cells == len(CELLS)


def test_surface_geom_to_vtk_vertices(geoh5_surface: Surface):
    result = surface_geom_to_vtk(geoh5_surface)
    np.testing.assert_allclose(result.points, VERTICES)


def test_surface_geom_to_vtk_faces(geoh5_surface: Surface):
    # VTK stores faces with a leading count per face: [3, v0, v1, v2, ...]
    result = surface_geom_to_vtk(geoh5_surface)
    recovered_cells = result.faces.reshape((result.n_cells, 4))[:, 1:]
    np.testing.assert_array_equal(recovered_cells, CELLS)


def test_surface_geom_to_vtk_raises_on_missing_geometry(tmp_path: Path):
    """surface_geom_to_vtk should raise ValueError when vertices or cells are absent."""
    path = tmp_path / "empty.geoh5"
    with Workspace.create(path) as ws:
        surf = Surface.create(workspace=ws, name="empty")
    with Workspace(path) as ws:
        surf = ws.get_entity("empty")[0]
        with pytest.raises(ValueError):
            surface_geom_to_vtk(surf)


def test_surface_geom_to_vtk_raises_on_degenerate_placeholder_geometry(tmp_path: Path):
    path = tmp_path / "degenerate.geoh5"
    vertices = np.zeros((3, 3), dtype=float)
    cells = np.array([[0, 1, 2]], dtype=int)

    with Workspace.create(path) as ws:
        Surface.create(workspace=ws, name="degenerate", vertices=vertices, cells=cells)

    with Workspace(path) as ws:
        surf = ws.get_entity("degenerate")[0]
        with pytest.raises(ValueError):
            surface_geom_to_vtk(surf)


def test_surface_validation_checks_later_chunks(geoh5_surface: Surface, monkeypatch):
    monkeypatch.setattr("geoh5vista.converters.surface._VALIDATION_CHUNK", 1)
    geoh5_surface._cells = np.array([[0, 0, 0], [0, 1, 2]], dtype=np.int32)

    assert surface_geom_to_vtk(geoh5_surface).n_cells == 2

# ---------------------------------------------------------------------------
# surface_to_vtk — data and metadata transfer (read direction)
# ---------------------------------------------------------------------------

def test_surface_to_vtk_transfers_float_data(geoh5_surface: Surface):
    result = surface_to_vtk(geoh5_surface)
    assert "elevation" in result.array_names
    np.testing.assert_allclose(result["elevation"], FLOAT_VALUES)


def test_surface_to_vtk_transfers_int_data(geoh5_surface: Surface):
    result = surface_to_vtk(geoh5_surface)
    assert "zone" in result.array_names
    np.testing.assert_array_equal(result["zone"], INT_VALUES)


def test_surface_to_vtk_metadata_name(geoh5_surface: Surface):
    result = surface_to_vtk(geoh5_surface)
    assert result.user_dict["geoh5"]["display"]["name"] == "test_surface"


def test_surface_to_vtk_metadata_entity_type(geoh5_surface: Surface):
    result = surface_to_vtk(geoh5_surface)
    assert result.user_dict["geoh5"]["source"]["entity_type"] == "Surface"


def test_surface_to_vtk_no_data_does_not_raise(tmp_path: Path):
    """A Surface with no data should convert without error."""
    path = tmp_path / "bare.geoh5"
    with Workspace.create(path) as ws:
        Surface.create(workspace=ws, name="bare", vertices=VERTICES, cells=CELLS)
    with Workspace(path) as ws:
        surf = ws.get_entity("bare")[0]
        result = surface_to_vtk(surf)
    assert result.n_points == len(VERTICES)


def test_referenced_cell_labels_full_selective_and_export(tmp_path: Path):
    source = tmp_path / "referenced.geoh5"
    output = tmp_path / "export.geoh5"
    labels = ["A label longer than twenty-five characters", "Second category"]
    codes = np.array([2, 1])
    with Workspace.create(source) as ws:
        surface = Surface.create(ws, vertices=VERTICES, cells=CELLS)
        surface.add_data({
            "rock": {
                "type": "referenced", "association": "CELL", "values": codes,
                "value_map": {0: "Unknown", 1: labels[0], 2: labels[1]},
            }
        })
        uid = surface.uid

    with Workspace(source) as ws:
        full = surface_to_vtk(ws.get_entity(uid)[0], referenced_labels=True)
    selected = read_geoh5_entities(source, uid, referenced_labels=True)[0]
    for mesh in (full, selected):
        np.testing.assert_array_equal(mesh.cell_data["rock"], codes)
        np.testing.assert_array_equal(mesh.cell_data["rock_names"], labels[::-1])
    with Workspace.create(output) as ws:
        exported = vtk_to_surface(full, ws, "exported")
        exported_uid = exported.uid
    with Workspace(output) as ws:
        exported = ws.get_entity(exported_uid)[0]
        assert exported.get_data("rock")[0].association.name == "CELL"
        np.testing.assert_array_equal(exported.get_data("rock")[0].values, codes)
        assert not exported.get_data("rock_names")
        rock = exported.get_data("rock")[0]
        np.testing.assert_array_equal(rock.value_map.map_values(rock.values), labels[::-1])


@pytest.mark.parametrize("selective", [False, True])
def test_referenced_cell_unicode_labels_raise(tmp_path: Path, selective: bool):
    path = tmp_path / "unicode.geoh5"
    with Workspace.create(path) as ws:
        surface = Surface.create(ws, vertices=VERTICES, cells=CELLS)
        surface.add_data({
            "rock": {
                "type": "referenced", "association": "CELL", "values": np.array([1, 1]),
                "value_map": {0: "Unknown", 1: "caf\u00e9"},
            }
        })
        uid = surface.uid
    with pytest.raises(ValueError, match="non-ASCII"):
        if selective:
            read_geoh5_entities(path, uid, referenced_labels=True)
        else:
            with Workspace(path) as ws:
                surface_to_vtk(ws.get_entity(uid)[0], referenced_labels=True)


# ---------------------------------------------------------------------------
# vtk_geom_to_surface — geometry write (VTK → geoh5 direction)
# ---------------------------------------------------------------------------

def test_vtk_geom_to_surface_vertices(vtk_surface: pyvista.PolyData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_surface(vtk_surface, ws, "out_surface")
        np.testing.assert_allclose(result.vertices, VERTICES)


def test_vtk_geom_to_surface_cells(vtk_surface: pyvista.PolyData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_surface(vtk_surface, ws, "out_surface")
        np.testing.assert_array_equal(result.cells, CELLS)


def test_vtk_geom_to_surface_rejects_non_triangles(tmp_path: Path):
    mesh = pyvista.PolyData(VERTICES, faces=[4, 0, 1, 2, 3])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        with pytest.raises(ValueError, match="only triangles"):
            vtk_geom_to_surface(mesh, ws, "surface")
        assert ws.get_entity("surface") == [None]


@pytest.mark.parametrize("kind", ["degenerate", "nonfinite", "out-of-range"])
@pytest.mark.parametrize("unstructured", [False, True])
@pytest.mark.parametrize("converter", [vtk_geom_to_surface, vtk_to_surface])
def test_surface_export_rejects_unreadable_geometry(tmp_path, kind, unstructured, converter):
    vertices = VERTICES[:3].copy()
    faces = [3, 0, 1, 2]
    if kind == "degenerate":
        vertices[2] = vertices[1]
    elif kind == "nonfinite":
        vertices[2, 0] = np.nan
    else:
        faces[-1] = len(vertices)
    mesh = pyvista.PolyData(vertices, faces=faces)
    if unstructured:
        mesh = mesh.cast_to_unstructured_grid()

    with Workspace.create(tmp_path / "invalid.geoh5") as ws:
        with pytest.raises(ValueError):
            converter(mesh, ws, "invalid")
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize("unstructured", [False, True])
def test_surface_export_retains_degenerate_cells_when_some_have_area(tmp_path, unstructured):
    mesh = pyvista.PolyData(VERTICES, faces=[3, 0, 0, 1, 3, 0, 1, 2])
    mesh.cell_data["grade"] = [5.0, 9.0]
    if unstructured:
        mesh = mesh.cast_to_unstructured_grid()
    path = tmp_path / "mixed.geoh5"
    with Workspace.create(path) as ws:
        uid = vtk_to_surface(mesh, ws, "mixed").uid
    with Workspace(path, mode="r") as ws:
        result = surface_to_vtk(ws.get_entity(uid)[0])
        np.testing.assert_array_equal(result.faces, mesh.cells if unstructured else mesh.faces)
        np.testing.assert_array_equal(result.cell_data["grade"], [5.0, 9.0])


def test_vtk_geom_to_surface_name(vtk_surface: pyvista.PolyData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_surface(vtk_surface, ws, "my_surface")
        assert result.name == "my_surface"


# ---------------------------------------------------------------------------
# Round-trip — write and read back end-to-end
# ---------------------------------------------------------------------------

def test_round_trip_geometry(tmp_path: Path):
    """geoh5 → VTK → geoh5 → assert vertices and faces are preserved."""
    src = tmp_path / "source.geoh5"
    dst = tmp_path / "dest.geoh5"

    with Workspace.create(src) as ws:
        Surface.create(workspace=ws, name="surf", vertices=VERTICES, cells=CELLS)

    with Workspace(src) as ws:
        surf = ws.get_entity("surf")[0]
        vtk = surface_geom_to_vtk(surf)

    with Workspace.create(dst) as ws:
        result = vtk_geom_to_surface(vtk, ws, "surf_rt")
        np.testing.assert_allclose(result.vertices, VERTICES)
        np.testing.assert_array_equal(result.cells, CELLS)


# ---------------------------------------------------------------------------
# Multi-component arrays (e.g. Normals) — VTK → geoh5 data transfer
# ---------------------------------------------------------------------------

def test_vtk_to_surface_splits_normals_into_components(tmp_path: Path):
    mesh = pyvista.make_tri_mesh(VERTICES, CELLS).compute_normals()
    point_normals = np.asarray(mesh.point_data["Normals"])
    cell_normals = np.asarray(mesh.cell_data["Normals"])

    with Workspace.create(tmp_path / "normals.geoh5") as ws:
        result = vtk_to_surface(mesh, ws, "normals")
        data = {
            (child.name, child.association.name): child.values for child in result.children
        }

    assert "Normals" not in {name for name, _ in data}
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(data[(f"Normals_{axis}", "VERTEX")], point_normals[:, i])
    cell_entries = {name: values for (name, assoc), values in data.items() if assoc == "CELL"}
    assert len(cell_entries) == 3
    for i, axis in enumerate("xyz"):
        matches = [v for n, v in cell_entries.items() if n.startswith(f"Normals_{axis}")]
        np.testing.assert_allclose(matches[0], cell_normals[:, i])


def test_vtk_to_surface_splits_uint8_rgb_into_components(tmp_path: Path):
    """Preserve the established Surface RGB component export."""
    mesh = pyvista.make_tri_mesh(VERTICES, CELLS)
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]], dtype=np.uint8)
    mesh.point_data["RGB"] = rgb

    with Workspace.create(tmp_path / "colour.geoh5") as ws:
        result = vtk_to_surface(mesh, ws, "colour")
        for i, axis in enumerate("xyz"):
            data = result.get_data(f"RGB_{axis}")[0]
            assert data.association.name == "VERTEX"
            np.testing.assert_array_equal(data.values, rgb[:, i])


def test_vtk_to_surface_exports_boolean_arrays_as_integers(tmp_path: Path):
    mesh = pyvista.make_tri_mesh(VERTICES, CELLS)
    mesh.cell_data["valid"] = np.array([True, False])
    with Workspace.create(tmp_path / "boolean.geoh5") as ws:
        result = vtk_to_surface(mesh, ws, "boolean")
        data = result.get_data("valid")[0]
        assert data.association.name == "CELL"
        np.testing.assert_array_equal(data.values, [1, 0])


def test_vtk_to_surface_splits_generic_multicomponent_array(tmp_path: Path):
    mesh = pyvista.make_tri_mesh(VERTICES, CELLS)
    uv = np.arange(8, dtype=float).reshape(4, 2)
    mesh.point_data["uv"] = uv

    with Workspace.create(tmp_path / "uv.geoh5") as ws:
        result = vtk_to_surface(mesh, ws, "uv")
        np.testing.assert_allclose(result.get_data("uv_0")[0].values, uv[:, 0])
        np.testing.assert_allclose(result.get_data("uv_1")[0].values, uv[:, 1])
