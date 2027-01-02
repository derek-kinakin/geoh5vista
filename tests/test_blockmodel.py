"""Tests for the blockmodel module."""

import gc
import weakref
from pathlib import Path

import numpy as np
import pytest
import pyvista
from geoh5py.data.numeric_data import NumericData
from geoh5py.objects.block_model import BlockModel
from geoh5py.workspace import Workspace

from geoh5vista import geoh5wrap, read_geoh5, read_geoh5_entities, vtkwrap, write_geoh5
from geoh5vista.converters.arrays import _blockmodel_axis_flips, add_grid_data_to_geoh5
from geoh5vista.converters.blockmodel import (
    blockmodel_grid_geom_to_image_vtk,
    blockmodel_grid_geom_to_structured_vtk,
    blockmodel_to_vtk,
    get_blockmodel_shape,
    vtk_geom_to_blockmodel,
    vtk_to_blockmodel,
)

# ---------------------------------------------------------------------------
# Known geometry shared across all tests
# 2 (U) x 3 (V) x 4 (Z) block model with 1m uniform cells
# Total cells = 24
# ---------------------------------------------------------------------------
N_U, N_V, N_Z = 2, 3, 4
N_CELLS = N_U * N_V * N_Z          # 24
CELL_SIZE = 1.0
ORIGIN = (0.0, 0.0, 0.0)

U_DELIMITERS = np.arange(N_U + 1, dtype=float) * CELL_SIZE  # [0, 1, 2]
V_DELIMITERS = np.arange(N_V + 1, dtype=float) * CELL_SIZE  # [0, 1, 2, 3]
Z_DELIMITERS = np.arange(N_Z + 1, dtype=float) * CELL_SIZE  # [0, 1, 2, 3, 4]

# Sequential float values matching geoh5 flat cell ordering (v, u, z) C-order
FLOAT_VALUES = np.arange(N_CELLS, dtype=float)


@pytest.mark.parametrize("kind", ["image", "structured"])
@pytest.mark.parametrize("pathway", ["direct", "dispatch", "writer", "existing"])
def test_blockmodel_export_rejects_point_data_without_writing(tmp_path, kind, pathway):
    if kind == "image":
        mesh = pyvista.ImageData(dimensions=(3, 3, 3))
    else:
        mesh = pyvista.RectilinearGrid(
            np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 1.0, 2.0]),
        ).cast_to_structured_grid()
    mesh.point_data["sample"] = np.arange(mesh.n_points)
    mesh.cell_data["grade"] = np.arange(mesh.n_cells)
    path = tmp_path / "out.geoh5"

    if pathway == "writer":
        with pytest.raises(ValueError, match="point data"):
            write_geoh5(mesh, path, entity_name="invalid")
        with Workspace(path, mode="r") as ws:
            assert ws.get_entity("invalid") == [None]
        return
    with Workspace.create(path) as ws:
        if pathway == "existing":
            target = vtk_geom_to_blockmodel(mesh, ws, "target")
            with pytest.raises(ValueError, match="point data"):
                add_grid_data_to_geoh5(target, mesh)
            assert not target.get_data("grade")
        else:
            convert = vtk_to_blockmodel if pathway == "direct" else vtkwrap
            with pytest.raises(ValueError, match="point data"):
                convert(mesh, ws, "invalid")
            assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize("kind", ["image", "structured"])
def test_explicit_point_to_cell_conversion_can_be_exported(tmp_path, kind):
    mesh = pyvista.ImageData(dimensions=(3, 3, 3))
    if kind == "structured":
        mesh = mesh.cast_to_structured_grid()
    mesh.point_data["sample"] = np.arange(mesh.n_points, dtype=float)
    cells = mesh.point_data_to_cell_data()
    path = tmp_path / "converted.geoh5"

    write_geoh5(cells, path, entity_name="converted")
    restored = read_geoh5(path)["converted"]

    np.testing.assert_array_equal(restored.cell_data["sample"], cells.cell_data["sample"])


@pytest.mark.parametrize(
    "signs",
    [(u, v, z) for u in (-1, 1) for v in (-1, 1) for z in (-1, 1)],
)
def test_existing_variable_blockmodel_preserves_reversed_grid_arrays(tmp_path, signs):
    path = tmp_path / "existing.geoh5"
    with Workspace.create(path) as ws:
        target = BlockModel.create(
            ws, name="model", origin=(650000., 5500000., 1200.), rotation=37.,
            u_cell_delimiters=signs[0] * np.array([0., 1., 3.]),
            v_cell_delimiters=signs[1] * np.array([0., 2., 5., 9.]),
            z_cell_delimiters=signs[2] * np.array([0., 1., 4., 8., 15.]),
        )
        mesh = blockmodel_to_vtk(target)
        assert isinstance(mesh, pyvista.StructuredGrid)
        values = np.arange(mesh.n_cells, dtype=np.int32)
        mesh.cell_data["grade"] = values + 0.5
        mesh.cell_data["vector"] = np.column_stack((values, values + 100))
        colours = np.column_stack((values, values + 1, values + 2, values + 3)).astype(np.uint8)
        mesh.cell_data["colour"] = colours
        mesh.cell_data["rock"] = values % 3
        metadata = mesh.user_dict["geoh5"]
        metadata["arrays"] = {"rock": {
            "name": "rock", "association": "CELL", "vtk_association": "cell",
            "primitive_type": "REFERENCED", "value_map": {"0": "Unknown", "1": "A", "2": "B"},
        }}
        mesh.user_dict["geoh5"] = metadata
        add_grid_data_to_geoh5(target, mesh)
        uid = target.uid
    for restored in (read_geoh5(path)["model"], read_geoh5_entities(path, uid)[0]):
        np.testing.assert_array_equal(restored.cell_data["grade"], values + 0.5)
        np.testing.assert_array_equal(restored.cell_data["vector_0"], values)
        np.testing.assert_array_equal(restored.cell_data["vector_1"], values + 100)
        np.testing.assert_array_equal(restored.cell_data["colour"], colours)
        np.testing.assert_array_equal(restored.cell_data["rock"], values % 3)
        assert restored.user_dict["geoh5"]["arrays"]["rock"]["value_map"] == {
            "0": "Unknown", "1": "A", "2": "B",
        }


def test_existing_uniform_blockmodel_preserves_reversed_image_arrays(tmp_path):
    path = tmp_path / "image.geoh5"
    mesh = pyvista.ImageData(
        dimensions=(3, 4, 3), origin=(2., 3., 0.),
        direction_matrix=np.diag([-1., -1., 1.]),
    )
    values = np.arange(mesh.n_cells, dtype=np.int32)
    mesh.cell_data["values"] = values
    mesh.cell_data["vector"] = np.column_stack((values, values + 100))
    colours = np.column_stack((values, values + 20, values + 40, values + 60)).astype(np.uint8)
    mesh.cell_data["colour"] = colours
    mesh.cell_data["rock"] = values % 3
    mesh.user_dict["geoh5"] = {"schema_version": 1, "arrays": {"rock": {
        "name": "rock", "association": "CELL", "vtk_association": "cell",
        "primitive_type": "REFERENCED", "value_map": {"0": "Unknown", "1": "A", "2": "B"},
    }}}
    with Workspace.create(path) as ws:
        target = BlockModel.create(
            ws, name="model", u_cell_delimiters=np.arange(3.),
            v_cell_delimiters=np.arange(4.), z_cell_delimiters=np.arange(3.),
        )
        add_grid_data_to_geoh5(target, mesh)
    restored = read_geoh5(path)["model"]
    expected = values.reshape((2, 3, 2), order="F")[::-1, ::-1, :].flatten(order="F")
    np.testing.assert_array_equal(restored.cell_data["values"], expected)
    np.testing.assert_array_equal(restored.cell_data["vector_0"], expected)
    np.testing.assert_array_equal(restored.cell_data["vector_1"], expected + 100)
    np.testing.assert_array_equal(restored.cell_data["colour"], colours[expected])
    np.testing.assert_array_equal(restored.cell_data["rock"], expected % 3)
    assert restored.user_dict["geoh5"]["arrays"]["rock"]["value_map"] == {
        "0": "Unknown", "1": "A", "2": "B",
    }


@pytest.mark.parametrize(
    "kind", ["dimensions", "shift", "interior", "roundoff", "nonuniform_image"],
)
def test_existing_blockmodel_rejects_mismatched_geometry_before_writing(
    tmp_path, monkeypatch, kind,
):
    path = tmp_path / "existing.geoh5"
    with Workspace.create(path) as ws:
        target = BlockModel.create(
            ws, name="model", u_cell_delimiters=np.array([0., 1., 3.]),
            v_cell_delimiters=np.arange(4.), z_cell_delimiters=np.arange(3.),
        )
        target.add_data({"original": {"association": "CELL", "values": np.ones(target.n_cells)}})
        mesh = blockmodel_to_vtk(target)
        if kind == "dimensions":
            mesh = pyvista.ImageData(dimensions=(2, 2, 2))
        elif kind == "shift":
            mesh.points += np.array([10., 0., 0.])
        elif kind == "interior":
            monkeypatch.setattr("geoh5vista.converters.arrays._FLOAT_VALIDATION_CHUNK", 5)
            mesh.points[16] += np.array([0.1, 0., 0.])
        elif kind == "roundoff":
            mesh.points[16] += np.array([1e-10, 0., 0.])
        else:
            mesh = pyvista.ImageData(dimensions=(3, 4, 3), spacing=(1.5, 1., 1.))
        mesh.cell_data["new"] = np.arange(mesh.n_cells)
        with pytest.raises(ValueError, match=r"dimensions|alignment|geometry"):
            add_grid_data_to_geoh5(target, mesh)
        assert not target.get_data("new")
        np.testing.assert_array_equal(
            target.get_data("original")[0].values, np.ones(target.n_cells),
        )


def test_image_blockmodel_alignment_avoids_materializing_points(tmp_path, monkeypatch):
    angle = np.deg2rad(27.)
    direction = np.array([
        [np.cos(angle), -np.sin(angle), 0.],
        [np.sin(angle), np.cos(angle), 0.],
        [0., 0., 1.],
    ])
    mesh = pyvista.ImageData(
        dimensions=(501, 201, 2), origin=(650000.123456, 5500000.234567, 1200.345678),
        spacing=(0.3, 0.2, 0.5), direction_matrix=direction,
    )
    mesh.cell_data["values"] = np.arange(mesh.n_cells, dtype=np.int32)
    with Workspace.create(tmp_path / "image.geoh5") as ws:
        target = vtk_geom_to_blockmodel(mesh, ws, "model")
        def unexpected_points(_):
            raise AssertionError("ImageData points should not be materialized")
        monkeypatch.setattr(pyvista.ImageData, "points", property(unexpected_points))
        add_grid_data_to_geoh5(target, mesh)
        assert len(target.get_data("values")[0].values) == mesh.n_cells


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def geoh5_blockmodel(tmp_path: Path):
    """Create and open a test BlockModel in a temporary .geoh5 workspace."""
    path = tmp_path / "test_bm.geoh5"
    with Workspace.create(path) as ws:
        bm = BlockModel.create(
            ws,
            name="test_bm",
            origin=ORIGIN,
            u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
            rotation=0.0,
        )
        bm.add_data({
            "density": {"type": "float", "association": "CELL", "values": FLOAT_VALUES},
        })
    with Workspace(path) as ws:
        yield ws.get_entity("test_bm")[0]


@pytest.fixture
def geoh5_blockmodel_rotated(tmp_path: Path):
    """Create a BlockModel with a 45° rotation."""
    path = tmp_path / "rotated_bm.geoh5"
    with Workspace.create(path) as ws:
        BlockModel.create(
            ws,
            name="rotated_bm",
            origin=ORIGIN,
            u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
            rotation=45.0,
        )
    with Workspace(path) as ws:
        yield ws.get_entity("rotated_bm")[0]


@pytest.fixture
def vtk_image_data() -> pyvista.ImageData:
    """A pyvista.ImageData matching the known block model geometry."""
    mesh = pyvista.ImageData()
    mesh.origin = ORIGIN
    mesh.spacing = (CELL_SIZE, CELL_SIZE, CELL_SIZE)
    mesh.dimensions = (N_U + 1, N_V + 1, N_Z + 1)   # node count, not cell count
    return mesh


# ---------------------------------------------------------------------------
# get_blockmodel_shape
# ---------------------------------------------------------------------------

def test_get_blockmodel_shape(geoh5_blockmodel: BlockModel):
    shape = get_blockmodel_shape(geoh5_blockmodel)
    assert shape == (N_U, N_V, N_Z)


# ---------------------------------------------------------------------------
# Variable-spacing geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("axis", ["u", "v", "z"])
@pytest.mark.parametrize("reopen", [False, True])
def test_image_helper_rejects_variable_spacing(
    tmp_path: Path, axis: str, reopen: bool
):
    path = tmp_path / "variable.geoh5"
    delimiters = {
        "u_cell_delimiters": U_DELIMITERS.copy(),
        "v_cell_delimiters": V_DELIMITERS.copy(),
        "z_cell_delimiters": Z_DELIMITERS.copy(),
    }
    delimiters[f"{axis}_cell_delimiters"][-1] += 1.0
    with Workspace.create(path) as ws:
        bm = BlockModel.create(
            ws, name="variable", origin=(650000.123, 5500000.234, 1000.0),
            **delimiters,
        )
        if not reopen:
            with pytest.raises(ValueError, match=f"variable cell spacing along the {axis} axis"):
                blockmodel_grid_geom_to_image_vtk(bm)
            assert isinstance(blockmodel_to_vtk(bm), pyvista.StructuredGrid)
    if reopen:
        with Workspace(path) as ws:
            bm = ws.get_entity("variable")[0]
            with pytest.raises(ValueError, match=f"variable cell spacing along the {axis} axis"):
                blockmodel_grid_geom_to_image_vtk(bm)
            assert isinstance(blockmodel_to_vtk(bm), pyvista.StructuredGrid)


VARIABLE_U = np.array([100.0, 101.0, 104.0])
VARIABLE_V = np.array([-40.0, -38.0, -33.0, -25.0])
VARIABLE_Z = np.array([-50.0, -51.0, -54.0, -59.0, -66.0])


@pytest.mark.parametrize("rotation", [0.0, 30.0, -90.0])
@pytest.mark.parametrize(
    "signs",
    [(1, 1, 1), (1, 1, -1), (-1, 1, 1), (1, -1, 1), (-1, -1, -1)],
)
def test_variable_spacing_structured_geometry_data_and_roundtrip(
    tmp_path: Path, rotation: float, signs: tuple
):
    origin = (650000.123456, 5500000.234567, 1200.345678)
    path = tmp_path / "variable_geometry.geoh5"
    with Workspace.create(path) as ws:
        bm = BlockModel.create(
            ws, name="variable", origin=origin, rotation=rotation,
            u_cell_delimiters=VARIABLE_U[0] + (VARIABLE_U - VARIABLE_U[0]) * signs[0],
            v_cell_delimiters=VARIABLE_V[0] + (VARIABLE_V - VARIABLE_V[0]) * signs[1],
            z_cell_delimiters=VARIABLE_Z[0] - (VARIABLE_Z - VARIABLE_Z[0]) * signs[2],
        )
        bm.add_data({
            "cell_id": {
                "association": "CELL",
                "values": np.arange(bm.n_cells, dtype=np.int32),
            },
        })

    with Workspace(path) as ws:
        model = ws.get_entity("variable")[0]
        mesh = blockmodel_to_vtk(model)
        assert isinstance(mesh, pyvista.StructuredGrid)
        assert mesh.dimensions == (3, 4, 5)
        assert mesh.user_dict["geoh5"]["source"]["entity_type"] == "BlockModel"
        ids = mesh.cell_data["cell_id"]
        np.testing.assert_array_equal(np.sort(ids), np.arange(model.n_cells))
        np.testing.assert_allclose(
            mesh.cell_centers().points, model.centroids[ids], rtol=0, atol=1e-8
        )
        volumes = mesh.compute_cell_sizes().cell_data["Volume"]
        expected_volumes = np.einsum(
            "i,j,k->ijk",
            np.abs(model.u_cells), np.abs(model.v_cells), np.abs(model.z_cells),
        )
        assert np.all(volumes > 0)
        np.testing.assert_allclose(np.sort(volumes), np.sort(expected_volumes.ravel()))
        model_centroids = model.centroids.copy()

    export_path = tmp_path / "variable_export.geoh5"
    with Workspace.create(export_path) as ws:
        exported = vtk_to_blockmodel(mesh, ws, "exported")
        exported_ids = exported.get_data("cell_id")[0].values
        np.testing.assert_allclose(
            exported.centroids, model_centroids[exported_ids], rtol=0, atol=1e-8
        )
    with Workspace(export_path) as ws:
        restored = blockmodel_to_vtk(ws.get_entity("exported")[0])
        assert isinstance(restored, pyvista.StructuredGrid)
        np.testing.assert_allclose(
            restored.points, mesh.points, rtol=0, atol=1e-8
        )
        np.testing.assert_array_equal(restored["cell_id"], mesh["cell_id"])


def test_structured_helper_optional_rotation(tmp_path: Path):
    from geoh5py.shared.utils import xy_rotation_matrix

    origin = np.array([650000.0, 5500000.0, 1200.0])
    with Workspace.create(tmp_path / "structured_helper.geoh5") as ws:
        bm = BlockModel.create(
            ws, origin=origin, rotation=30.0,
            u_cell_delimiters=VARIABLE_U,
            v_cell_delimiters=VARIABLE_V,
            z_cell_delimiters=VARIABLE_Z,
        )
        unrotated = blockmodel_grid_geom_to_structured_vtk(bm)
        rotation = xy_rotation_matrix(np.deg2rad(30.0))
        rotated = blockmodel_grid_geom_to_structured_vtk(bm, rotation_matrix=rotation)
        np.testing.assert_allclose(
            rotated.points - origin, (unrotated.points - origin) @ rotation.T,
            rtol=0, atol=1e-8,
        )


def test_structured_grid_supports_common_filters(tmp_path: Path):
    with Workspace.create(tmp_path / "filters.geoh5") as ws:
        bm = BlockModel.create(
            ws, rotation=30.0,
            u_cell_delimiters=VARIABLE_U,
            v_cell_delimiters=VARIABLE_V,
            z_cell_delimiters=VARIABLE_Z,
        )
        bm.add_data({
            "grade": {
                "association": "CELL", "values": np.arange(bm.n_cells, dtype=float),
            },
        })
        mesh = blockmodel_to_vtk(bm)
    assert mesh.threshold([2, 8], scalars="grade").n_cells == 7
    assert mesh.slice(normal="z", origin=mesh.center).n_cells > 0
    assert mesh.clip(normal="x", origin=mesh.center).n_cells > 0
    assert mesh.cell_centers().n_points == mesh.n_cells
    subset = mesh.extract_subset((0, 1, 0, 2, 0, 3))
    assert isinstance(subset, pyvista.StructuredGrid)
    with Workspace.create(tmp_path / "subset.geoh5") as ws:
        exported = vtk_to_blockmodel(subset, ws, "subset")
        assert exported.shape == (1, 2, 3)


def test_uniform_spacing_can_differ_between_axes(tmp_path: Path):
    with Workspace.create(tmp_path / "anisotropic.geoh5") as ws:
        bm = BlockModel.create(
            ws, origin=ORIGIN,
            u_cell_delimiters=U_DELIMITERS * 10,
            v_cell_delimiters=V_DELIMITERS * 20,
            z_cell_delimiters=Z_DELIMITERS * 5,
        )
        result = blockmodel_to_vtk(bm)
        assert isinstance(result, pyvista.ImageData)
        assert result.spacing == (10.0, 20.0, 5.0)
        assert result.n_cells == N_CELLS


@pytest.mark.parametrize(
    "delimiters",
    [
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, np.nan, 2.0]),
        np.array([0.0, 1.0, np.inf]),
    ],
)
def test_invalid_spacing_rejected(tmp_path: Path, delimiters: np.ndarray):
    with Workspace.create(tmp_path / "invalid.geoh5") as ws:
        bm = BlockModel.create(
            ws, u_cell_delimiters=delimiters,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
        )
        with pytest.raises(ValueError, match="finite, nonzero cell spacing along the u axis"):
            blockmodel_to_vtk(bm)


def test_small_but_real_spacing_variation_uses_structured_grid(tmp_path: Path):
    with Workspace.create(tmp_path / "near_uniform.geoh5") as ws:
        bm = BlockModel.create(
            ws, u_cell_delimiters=np.array([0.0, 10.0, 20.00005]),
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
        )
        assert isinstance(blockmodel_to_vtk(bm), pyvista.StructuredGrid)


def test_non_monotonic_delimiters_rejected(tmp_path: Path):
    with Workspace.create(tmp_path / "non_monotonic.geoh5") as ws:
        bm = BlockModel.create(
            ws, u_cell_delimiters=np.array([0.0, 2.0, 1.0]),
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
        )
        with pytest.raises(ValueError, match="monotonic cell delimiters along the u axis"):
            blockmodel_to_vtk(bm)


@pytest.mark.parametrize(
    "modify",
    ["tilt", "shear", "warp", "duplicate", "non_finite"],
)
def test_structured_grid_export_rejects_non_block_geometry(
    tmp_path: Path, modify: str
):
    grid = pyvista.RectilinearGrid(VARIABLE_U, VARIABLE_V, VARIABLE_Z)
    grid = grid.cast_to_structured_grid()
    points = grid.points.copy()
    if modify == "tilt":
        grid = grid.rotate_x(10, inplace=False)
        points = grid.points.copy()
    elif modify == "shear":
        points[:, 0] += 0.1 * points[:, 1]
    elif modify == "warp":
        points[7, 2] += 0.1
    elif modify == "duplicate":
        nodes = points.reshape((*grid.dimensions, 3), order="F")
        nodes[1, :, :, 0] = nodes[0, :, :, 0]
        points = nodes.reshape((-1, 3), order="F")
    else:
        points[0, 0] = np.nan
    grid.points = points
    with Workspace.create(tmp_path / "unsupported.geoh5") as ws:
        with pytest.raises(ValueError):
            vtk_geom_to_blockmodel(grid, ws, "unsupported")
        assert ws.get_entity("unsupported") == [None]


@pytest.mark.parametrize("converter", [vtk_geom_to_blockmodel, vtk_to_blockmodel])
def test_structured_grid_export_rejects_small_warp_at_utm_coordinates(tmp_path: Path, converter):
    grid = pyvista.RectilinearGrid(
        650000.0 + np.arange(3.0),
        5500000.0 + np.arange(3.0),
        1200.0 + np.arange(3.0),
    ).cast_to_structured_grid()
    grid.points[13, 2] += 0.0001
    with Workspace.create(tmp_path / "warped.geoh5") as ws:
        with pytest.raises(ValueError, match="rectilinear"):
            converter(grid, ws, "warped")
        assert ws.get_entity("warped") == [None]


@pytest.mark.parametrize("rotation", [0.0, 45.0])
def test_structured_grid_export_accepts_geometry_within_rounding_tolerance(
    tmp_path: Path, rotation: float,
):
    grid = pyvista.ImageData(dimensions=(3, 3, 3)).cast_to_structured_grid()
    grid = grid.rotate_z(rotation, inplace=False)
    angle = np.deg2rad(rotation)
    grid.points[13] += 1.5e-10 * np.array(
        [np.cos(angle) - np.sin(angle), np.sin(angle) + np.cos(angle), 0.0],
    )
    grid.cell_data["values"] = np.arange(grid.n_cells)
    path = tmp_path / "rounded.geoh5"

    with Workspace.create(path) as ws:
        vtk_to_blockmodel(grid, ws, "rounded")

    restored = read_geoh5(path)["rounded"]
    np.testing.assert_allclose(restored.points, grid.points, rtol=0, atol=3e-10)
    np.testing.assert_array_equal(restored.cell_data["values"], grid.cell_data["values"])


def test_structured_grid_export_keeps_thin_axis_alignment_unambiguous(tmp_path: Path):
    grid = pyvista.RectilinearGrid(
        np.array([0., 1.2]), np.array([0., 1e10]), np.array([0., 2.]),
    ).cast_to_structured_grid()
    grid.cell_data["values"] = np.array([7])
    path = tmp_path / "thin.geoh5"

    with Workspace.create(path) as ws:
        vtk_to_blockmodel(grid, ws, "thin")

    restored = read_geoh5(path)["thin"]
    np.testing.assert_allclose(restored.points, grid.points, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(restored.cell_data["values"], [7])


@pytest.mark.parametrize("rotation", [0.0, 30.0])
@pytest.mark.parametrize("origin", [(0., 0., 0.), (650000., 5500000., 1200.)])
def test_structured_grid_export_preserves_small_cells(
    tmp_path: Path, rotation: float, origin: tuple[float, float, float],
):
    grid = pyvista.RectilinearGrid(
        origin[0] + np.array([0., 0.0002, 0.0005]),
        origin[1] + np.array([0., 0.0003, 0.0008]),
        origin[2] + np.array([0., 0.0004, 0.0010]),
    ).cast_to_structured_grid()
    grid = grid.rotate_z(rotation, point=origin, inplace=False)
    grid.cell_data["values"] = np.arange(grid.n_cells)
    with Workspace.create(tmp_path / "small.geoh5") as ws:
        model = vtk_to_blockmodel(grid, ws, "small")
        restored = blockmodel_to_vtk(model)
        np.testing.assert_allclose(restored.points, grid.points, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(restored.cell_data["values"], grid.cell_data["values"])


@pytest.mark.parametrize("converter", [vtk_geom_to_blockmodel, vtk_to_blockmodel])
def test_unsupported_export_type_rejected(tmp_path: Path, converter):
    grid = pyvista.RectilinearGrid(U_DELIMITERS, V_DELIMITERS, Z_DELIMITERS)
    with Workspace.create(tmp_path / "unsupported.geoh5") as ws:
        with pytest.raises(TypeError, match=r"ImageData or pyvista\.StructuredGrid"):
            converter(grid, ws, "unsupported")
        assert ws.get_entity("unsupported") == [None]


# ---------------------------------------------------------------------------
# blockmodel_to_vtk — ImageData path (the primary read function)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rotation", [0.0, 30.0, 90.0, -30.0])
@pytest.mark.parametrize("origin", [ORIGIN, (650000.123456, 5500000.234567, 1200.345678)])
@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (100.0, -40.0, -50.0)])
@pytest.mark.parametrize(
    "signs",
    [(1, 1, 1), (1, 1, -1), (-1, 1, 1), (1, -1, 1), (-1, -1, -1)],
)
def test_blockmodel_centers_match_geoh5py(
    tmp_path: Path, rotation: float, origin: tuple, offset: tuple, signs: tuple
):
    path = tmp_path / "geometry.geoh5"
    with Workspace.create(path) as ws:
        bm = BlockModel.create(
            ws, name="geometry", origin=origin, rotation=rotation,
            u_cell_delimiters=offset[0] + U_DELIMITERS * 10 * signs[0],
            v_cell_delimiters=offset[1] + V_DELIMITERS * 20 * signs[1],
            z_cell_delimiters=offset[2] + Z_DELIMITERS * 5 * signs[2],
        )
        bm.add_data({
            "cell_id": {
                "association": "CELL",
                "values": np.arange(N_CELLS, dtype=np.int32),
            },
        })

        def assert_geometry(model, label):
            mesh = blockmodel_to_vtk(model)
            assert isinstance(mesh, pyvista.ImageData)
            assert mesh.dimensions == (N_U + 1, N_V + 1, N_Z + 1)
            assert mesh.spacing == (10.0, 20.0, 5.0)
            ids = mesh.cell_data["cell_id"]
            np.testing.assert_array_equal(np.sort(ids), np.arange(N_CELLS))
            np.testing.assert_allclose(
                mesh.cell_centers().points, model.centroids[ids],
                rtol=0, atol=1e-8,
            )
            np.testing.assert_allclose(
                mesh.points[0], model.uvw_to_xyz(np.array([offset]))[0],
                rtol=0, atol=1e-8,
            )
            export_path = tmp_path / f"export_{label}.geoh5"
            with Workspace.create(export_path) as export_ws:
                exported = vtk_to_blockmodel(mesh, export_ws, "exported")
                np.testing.assert_allclose(
                    exported.centroids, model.centroids, rtol=0, atol=1e-8
                )
                np.testing.assert_array_equal(
                    exported.get_data("cell_id")[0].values, np.arange(N_CELLS)
                )
                exported_centroids = exported.centroids.copy()
            with Workspace(export_path) as export_ws:
                exported = export_ws.get_entity("exported")[0]
                np.testing.assert_allclose(
                    exported.centroids, exported_centroids, rtol=0, atol=1e-8
                )
                restored = blockmodel_to_vtk(exported)
                np.testing.assert_allclose(
                    restored.cell_centers().points, mesh.cell_centers().points,
                    rtol=0, atol=1e-8,
                )
                np.testing.assert_array_equal(
                    restored.cell_data["cell_id"], mesh.cell_data["cell_id"]
                )

        assert_geometry(bm, "created")
    with Workspace(path) as ws:
        assert_geometry(ws.get_entity("geometry")[0], "reopened")


@pytest.mark.parametrize("apply_rotation", [False, True])
def test_geometry_helper_optional_rotation(tmp_path: Path, apply_rotation: bool):
    from geoh5py.shared.utils import xy_rotation_matrix

    origin = (650000.123456, 5500000.234567, 1200.345678)
    with Workspace.create(tmp_path / "helper.geoh5") as ws:
        bm = BlockModel.create(
            ws, origin=origin, rotation=30.0,
            u_cell_delimiters=100.0 + U_DELIMITERS * 10,
            v_cell_delimiters=-40.0 + V_DELIMITERS * 20,
            z_cell_delimiters=-50.0 - Z_DELIMITERS * 5,
        )
        rotation = xy_rotation_matrix(np.deg2rad(30.0))
        mesh = blockmodel_grid_geom_to_image_vtk(
            bm, rotation_matrix=rotation if apply_rotation else None
        )
        u, v, z = np.meshgrid(
            bm.local_axis_centers("u"),
            bm.local_axis_centers("v"),
            bm.local_axis_centers("z"),
            indexing="ij",
        )
        local = np.column_stack([axis.ravel(order="F") for axis in (u, v, z)])
        expected = local @ rotation.T if apply_rotation else local
        np.testing.assert_allclose(
            mesh.cell_centers().points, expected + np.array(origin),
            rtol=0, atol=1e-8,
        )
        np.testing.assert_allclose(
            mesh.direction_matrix,
            (rotation if apply_rotation else np.eye(3)) @ np.diag([1, 1, -1]),
            rtol=0, atol=1e-15,
        )


def test_blockmodel_to_vtk_returns_image_data(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert isinstance(result, pyvista.ImageData)


def test_blockmodel_to_vtk_cell_count(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert result.n_cells == N_CELLS


def test_blockmodel_to_vtk_spacing(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    np.testing.assert_allclose(result.spacing, (CELL_SIZE, CELL_SIZE, CELL_SIZE), atol=1e-6)


def test_blockmodel_to_vtk_dimensions(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert result.dimensions == (N_U + 1, N_V + 1, N_Z + 1)


def test_blockmodel_to_vtk_transfers_float_data(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert "density" in result.array_names


def test_blockmodel_to_vtk_data_length(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert len(result["density"]) == N_CELLS


def test_blockmodel_to_vtk_data_all_values_present(geoh5_blockmodel: BlockModel):
    """All original values should survive the reshape/transpose, just reordered."""
    result = blockmodel_to_vtk(geoh5_blockmodel)
    np.testing.assert_array_equal(
        np.sort(result["density"]),
        np.sort(FLOAT_VALUES),
    )


def test_blockmodel_to_vtk_data_reindex_specific_cells(geoh5_blockmodel: BlockModel):
    """Verify the (v,u,z) → VTK reindexing for a handful of known cells.

    geoh5 stores data in (v, u, z) C-order, so flat index = v*N_U*N_Z + u*N_Z + z.
    After reshape+transpose+flatten('F'), VTK cell j corresponds to
    (u = j % N_U,  v = (j // N_U) % N_V,  z = j // (N_U * N_V)).
    With FLOAT_VALUES = arange(N_CELLS), each value equals its geoh5 flat index.
    """
    result = blockmodel_to_vtk(geoh5_blockmodel)
    vtk_values = result["density"]

    def geoh5_index(u, v, z):
        return v * N_U * N_Z + u * N_Z + z

    def vtk_cell(u, v, z):
        return u + v * N_U + z * N_U * N_V

    # spot-check several (u, v, z) triples
    for u, v, z in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 3)]:
        expected = float(geoh5_index(u, v, z))
        actual = vtk_values[vtk_cell(u, v, z)]
        assert actual == expected, (
            f"Cell (u={u}, v={v}, z={z}): expected {expected}, got {actual}"
        )


def test_blockmodel_to_vtk_metadata_name(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert result.user_dict["geoh5"]["display"]["name"] == "test_bm"


def test_blockmodel_to_vtk_metadata_entity_type(geoh5_blockmodel: BlockModel):
    result = blockmodel_to_vtk(geoh5_blockmodel)
    assert result.user_dict["geoh5"]["source"]["entity_type"] == "BlockModel"


def test_blockmodel_to_vtk_no_data_does_not_raise(tmp_path: Path):
    """A BlockModel with no data arrays should convert without error."""
    path = tmp_path / "bare_bm.geoh5"
    with Workspace.create(path) as ws:
        BlockModel.create(
            ws,
            name="bare",
            origin=ORIGIN,
            u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
            rotation=0.0,
        )
    with Workspace(path) as ws:
        bm = ws.get_entity("bare")[0]
        result = blockmodel_to_vtk(bm)
    assert result.n_cells == N_CELLS


def test_read_geoh5_releases_source_values(tmp_path: Path, monkeypatch):
    """read_geoh5 must not keep source arrays alive beside the converted ones."""
    path = tmp_path / "typed.geoh5"
    floats = FLOAT_VALUES.copy()
    floats[5] = np.nan
    codes = np.arange(N_CELLS) % 3
    with Workspace.create(path) as ws:
        bm = BlockModel.create(
            ws,
            name="typed",
            u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=-Z_DELIMITERS**2,
        )
        bm.add_data({
            "float": {"association": "CELL", "values": floats},
            "int": {"type": "integer", "association": "CELL", "values": codes},
            "bool": {"type": "boolean", "association": "CELL", "values": codes == 0},
            "rock": {
                "type": "referenced", "association": "CELL", "values": codes,
                "value_map": {0: "Unknown", 1: "a", 2: "b"},
            },
        })
    with Workspace(path, mode="r") as ws:
        expected = blockmodel_to_vtk(ws.get_entity("typed")[0])

    sources = []
    original = NumericData.validate_values

    def track(self, values):
        result = original(self, values)
        sources.append(weakref.ref(result))
        return result

    monkeypatch.setattr(NumericData, "validate_values", track)
    # The entities sit in reference cycles, so keep the collector out of the way.
    gc.disable()
    try:
        result = read_geoh5(path)[0]
        assert len(sources) == 4
        assert all(source() is None for source in sources)
    finally:
        gc.enable()

    np.testing.assert_array_equal(result.points, expected.points)
    assert set(result.cell_data.keys()) == {"float", "int", "bool", "rock"}
    for name in result.cell_data:
        assert result.cell_data[name].dtype == expected.cell_data[name].dtype
        np.testing.assert_array_equal(result.cell_data[name], expected.cell_data[name])


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("labels", [False, True])
def test_referenced_blockmodel_roundtrip(tmp_path, variable, labels):
    path = tmp_path / "source.geoh5"
    values = np.resize(np.array([0, 3, 10, 7, -2147483648], dtype=np.int32), N_CELLS)
    with Workspace.create(path) as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=-U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=-(Z_DELIMITERS**2 if variable else Z_DELIMITERS),
        )
        model.add_data({"rock": {
            "type": "referenced", "association": "CELL", "values": values,
            "value_map": {0: "Unknown", 3: "A", 10: "B", 25: "Unused"},
        }})
        uid = model.uid
    with Workspace(path, mode="r") as ws:
        direct = blockmodel_to_vtk(ws.get_entity(uid)[0], referenced_labels=labels)
        wrapped = geoh5wrap(ws.get_entity(uid)[0], referenced_labels=labels)
    full = read_geoh5(path, referenced_labels=labels)[0]
    selected = read_geoh5_entities(path, uid, referenced_labels=labels)[0]
    for mesh in (direct, wrapped, full, selected):
        entry = mesh.user_dict["geoh5"]["arrays"]["rock"]
        assert entry["value_map"] == {"0": "Unknown", "3": "A", "10": "B", "25": "Unused"}
        assert entry["association"] == "CELL"
        assert ("rock_names" in mesh.cell_data) is labels
        if labels:
            assert entry["labels_array"] == "rock_names"
            assert set(mesh["rock_names"]) == {"Unknown", "A", "B", "7", "2147483648"}
        np.testing.assert_array_equal(mesh["rock"], direct["rock"])
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_to_blockmodel(full, ws, "out")
        restored = blockmodel_to_vtk(result, referenced_labels=labels)
        np.testing.assert_array_equal(restored["rock"], full["rock"])
        assert restored.user_dict["geoh5"]["arrays"]["rock"]["value_map"] == entry["value_map"]
        assert result.get_data_list().count("rock") == 1
        assert "rock_names" not in result.get_data_list()


def test_native_text_blockmodel_cell_data_is_still_imported(tmp_path):
    path = tmp_path / "source.geoh5"
    values = np.resize(np.array(["A", "B", "C"]), N_CELLS)
    with Workspace.create(path) as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS, z_cell_delimiters=Z_DELIMITERS,
        )
        model.add_data({"labels": {"type": "TEXT", "association": "CELL", "values": values}})
        uid = model.uid
    expected = values.reshape((len(V_DELIMITERS) - 1, len(U_DELIMITERS) - 1, -1))
    expected = expected.transpose(1, 0, 2).flatten(order="F")
    for mesh in (read_geoh5(path)[0], read_geoh5_entities(path, uid)[0]):
        np.testing.assert_array_equal(mesh.cell_data["labels"], expected)


def test_referenced_blockmodel_edits_and_metadata_validation(tmp_path):
    path = tmp_path / "source.geoh5"
    with Workspace.create(path) as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS, z_cell_delimiters=Z_DELIMITERS,
        )
        model.add_data({"rock": {
            "type": "referenced", "association": "CELL",
            "values": np.ones(N_CELLS, dtype=np.int32),
            "value_map": {0: "Unknown", 1: "A", 5: "B"},
        }})
        mesh = blockmodel_to_vtk(model, referenced_labels=True)
    mesh.cell_data["rock"][0] = 5
    with Workspace.create(tmp_path / "conflict.geoh5") as ws, pytest.raises(
        ValueError, match="conflict"
    ):
        vtk_to_blockmodel(mesh, ws, "out")
    with Workspace(tmp_path / "conflict.geoh5") as ws:
        assert ws.get_entity("out") == [None]
    edited_labels = np.array(mesh.cell_data["rock_names"])
    edited_labels[0] = "B"
    mesh.cell_data["rock_names"] = edited_labels
    with Workspace.create(tmp_path / "modified.geoh5") as ws:
        out = vtk_to_blockmodel(mesh, ws, "out")
        restored = blockmodel_to_vtk(out)
        np.testing.assert_array_equal(restored["rock"], mesh["rock"])
    metadata = mesh.user_dict["geoh5"]
    metadata["arrays"]["rock"]["value_map"] = {"bad": "A"}
    mesh.user_dict["geoh5"] = metadata
    with Workspace.create(tmp_path / "invalid.geoh5") as ws, pytest.raises(
        ValueError, match="value map"
    ):
        vtk_to_blockmodel(mesh, ws, "out")


def test_referenced_unicode_and_name_collision(tmp_path):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS, z_cell_delimiters=Z_DELIMITERS,
        )
        model.add_data({"rock": {
            "type": "referenced", "association": "CELL",
            "values": np.ones(N_CELLS, dtype=np.int32),
            "value_map": {0: "Unknown", 1: "Étain", 9: "unused"},
        }})
        mesh = blockmodel_to_vtk(model)
        assert mesh.user_dict["geoh5"]["arrays"]["rock"]["value_map"]["1"] == "Étain"
        with pytest.raises(ValueError, match="non-ASCII"):
            blockmodel_to_vtk(model, referenced_labels=True)
        model.add_data({"rock_names": {"association": "CELL", "values": FLOAT_VALUES}})
        with pytest.raises(ValueError, match="collides"):
            blockmodel_to_vtk(model, referenced_labels=True)
    with Workspace.create(tmp_path / "unicode.geoh5") as ws:
        out = vtk_to_blockmodel(mesh, ws, "out")
        value_map = blockmodel_to_vtk(out).user_dict["geoh5"]["arrays"]["rock"]["value_map"]
        assert value_map["1"] == "Étain"


@pytest.mark.parametrize("damage", ["missing_map", "missing_codes", "missing_labels", "bad_codes"])
def test_referenced_malformed_metadata_and_arrays_raise(tmp_path, damage):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS, z_cell_delimiters=Z_DELIMITERS,
        )
        model.add_data({"rock": {
            "type": "referenced", "association": "CELL",
            "values": np.ones(N_CELLS, dtype=np.int32),
            "value_map": {0: "Unknown", 1: "A"},
        }})
        mesh = blockmodel_to_vtk(model, referenced_labels=True)
    if damage == "missing_map":
        metadata = mesh.user_dict["geoh5"]
        del metadata["arrays"]["rock"]["value_map"]
        mesh.user_dict["geoh5"] = metadata
    elif damage == "missing_codes":
        del mesh.cell_data["rock"]
    elif damage == "missing_labels":
        del mesh.cell_data["rock_names"]
    else:
        mesh.cell_data["rock"] = np.ones(N_CELLS, dtype=float)
    with Workspace.create(tmp_path / "out.geoh5") as ws, pytest.raises(ValueError):
        vtk_to_blockmodel(mesh, ws, "out")


def test_independent_names_array_not_inferred(tmp_path):
    mesh = pyvista.ImageData(dimensions=(3, 4, 5))
    mesh.cell_data["rock"] = np.ones(N_CELLS, dtype=np.int32)
    mesh.cell_data["rock_names"] = np.full(N_CELLS, "A")
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        out = vtk_to_blockmodel(mesh, ws, "out")
        assert set(out.get_data_list()) >= {"rock", "rock_names"}
        assert out.get_data("rock")[0].entity_type.primitive_type.name == "INTEGER"
        assert out.get_data("rock_names")[0].entity_type.primitive_type.name == "REFERENCED"


@pytest.mark.parametrize("variable", [False, True])
def test_referenced_metadata_survives_vtk_and_filter(tmp_path, variable):
    with Workspace.create(tmp_path / "source.geoh5") as ws:
        model = BlockModel.create(
            ws, name="model", u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS**2 if variable else Z_DELIMITERS,
        )
        model.add_data({"rock": {
            "type": "referenced", "association": "CELL",
            "values": np.ones(N_CELLS, dtype=np.int32),
            "value_map": {0: "Unknown", 1: "A", 8: "Unused"},
        }})
        mesh = blockmodel_to_vtk(model)
    path = tmp_path / ("mesh.vts" if variable else "mesh.vti")
    mesh.save(path)
    expected = mesh.user_dict["geoh5"]["arrays"]
    assert pyvista.read(path).user_dict["geoh5"]["arrays"] == expected
    cropped = mesh.extract_subset((0, 1, 0, 2, 0, 2))
    assert cropped.user_dict["geoh5"]["arrays"] == expected
    selected = mesh.threshold([1, 1], scalars="rock", preference="cell")
    assert selected.user_dict["geoh5"]["arrays"] == expected
    with Workspace.create(tmp_path / "crop.geoh5") as ws:
        out = vtk_to_blockmodel(cropped, ws, "crop")
        assert (
            blockmodel_to_vtk(out).user_dict["geoh5"]["arrays"]["rock"]["value_map"]
            == expected["rock"]["value_map"]
        )


# ---------------------------------------------------------------------------
# vtk_geom_to_blockmodel — write direction (VTK → geoh5)
# NOTE: vtk_geom_to_blockmodel expects pyvista.ImageData with uniform cell sizes.
# ---------------------------------------------------------------------------

def test_vtk_geom_to_blockmodel_cell_count(vtk_image_data: pyvista.ImageData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_blockmodel(vtk_image_data, ws, "out_bm")
        assert result.n_cells == N_CELLS


def test_vtk_geom_to_blockmodel_shape(vtk_image_data: pyvista.ImageData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_blockmodel(vtk_image_data, ws, "out_bm")
        assert result.shape == (N_U, N_V, N_Z)


def test_vtk_geom_to_blockmodel_name(vtk_image_data: pyvista.ImageData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_blockmodel(vtk_image_data, ws, "my_bm")
        assert result.name == "my_bm"


def test_vtk_geom_to_blockmodel_cell_sizes(vtk_image_data: pyvista.ImageData, tmp_path: Path):
    with Workspace.create(tmp_path / "out.geoh5") as ws:
        result = vtk_geom_to_blockmodel(vtk_image_data, ws, "out_bm")
        np.testing.assert_allclose(result.u_cells, np.full(N_U, CELL_SIZE), atol=1e-6)
        np.testing.assert_allclose(result.v_cells, np.full(N_V, CELL_SIZE), atol=1e-6)
        np.testing.assert_allclose(np.abs(result.z_cells), np.full(N_Z, CELL_SIZE), atol=1e-6)


@pytest.mark.parametrize(
    "direction",
    [
        np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]),
        np.array([[1., 0.2, 0.], [0., 1., 0.], [0., 0., 1.]]),
        np.diag([2., 1., 1.]),
        np.diag([1., 0., 0.]),
        np.diag([1., 1., np.nan]),
    ],
)
def test_export_rejects_unsupported_directions(tmp_path: Path, direction: np.ndarray):
    mesh = pyvista.ImageData(dimensions=(3, 4, 5))
    mesh.SetDirectionMatrix(direction.ravel().tolist())
    with Workspace.create(tmp_path / "invalid_direction.geoh5") as ws:
        with pytest.raises(ValueError):
            vtk_geom_to_blockmodel(mesh, ws, "invalid")
        assert ws.get_entity("invalid") == [None]


@pytest.mark.parametrize("dimensions", [(1, 4, 5), (3, 1, 5), (3, 4, 1)])
def test_export_requires_3d_cells(tmp_path: Path, dimensions: tuple):
    mesh = pyvista.ImageData(dimensions=dimensions)
    with (
        Workspace.create(tmp_path / "invalid_dimensions.geoh5") as ws,
        pytest.raises(ValueError, match="at least one cell in each axis"),
    ):
        vtk_geom_to_blockmodel(mesh, ws, "invalid")


@pytest.mark.parametrize("spacing", [(0., 1., 1.), (1., np.inf, 1.)])
def test_export_rejects_invalid_spacing(tmp_path: Path, spacing: tuple):
    mesh = pyvista.ImageData(dimensions=(3, 4, 5))
    mesh.SetSpacing(*spacing)
    with (
        Workspace.create(tmp_path / "invalid_spacing.geoh5") as ws,
        pytest.raises(ValueError, match="finite geometry and nonzero spacing"),
    ):
        vtk_geom_to_blockmodel(mesh, ws, "invalid")


def test_export_negative_spacing(tmp_path: Path):
    mesh = pyvista.ImageData(dimensions=(3, 4, 5))
    mesh.SetSpacing(-10., 20., -5.)
    with Workspace.create(tmp_path / "negative_spacing.geoh5") as ws:
        exported = vtk_geom_to_blockmodel(mesh, ws, "negative_spacing")
        restored = blockmodel_to_vtk(exported)
        np.testing.assert_allclose(
            restored.cell_centers().points, mesh.cell_centers().points,
            rtol=0, atol=1e-8,
        )


def test_export_nonzero_extent(tmp_path: Path):
    from geoh5py.shared.utils import xy_rotation_matrix

    mesh = pyvista.ImageData(
        dimensions=(3, 4, 5),
        origin=(650000.123456, 5500000.234567, 1200.345678),
        spacing=(10., 20., 5.),
        direction_matrix=xy_rotation_matrix(np.deg2rad(30.)) @ np.diag([1., 1., -1.]),
    )
    mesh.extent = (2, 4, -3, 0, 4, 8)
    mesh.cell_data["cell_id"] = np.arange(mesh.n_cells, dtype=np.int32)
    with Workspace.create(tmp_path / "extent.geoh5") as ws:
        exported = vtk_to_blockmodel(mesh, ws, "extent")
        restored = blockmodel_to_vtk(exported)
        np.testing.assert_allclose(
            restored.cell_centers().points, mesh.cell_centers().points,
            rtol=0, atol=1e-8,
        )
        np.testing.assert_array_equal(restored["cell_id"], mesh["cell_id"])


# ---------------------------------------------------------------------------
# Round-trip — write and read back end-to-end
# ---------------------------------------------------------------------------

def test_round_trip_geometry(tmp_path: Path):
    """geoh5 → ImageData → geoh5 → assert cell count and shape are preserved."""
    src = tmp_path / "source.geoh5"
    dst = tmp_path / "dest.geoh5"

    with Workspace.create(src) as ws:
        BlockModel.create(
            ws,
            name="bm",
            origin=ORIGIN,
            u_cell_delimiters=U_DELIMITERS,
            v_cell_delimiters=V_DELIMITERS,
            z_cell_delimiters=Z_DELIMITERS,
            rotation=0.0,
        )

    with Workspace(src) as ws:
        bm = ws.get_entity("bm")[0]
        vtk = blockmodel_to_vtk(bm)

    with Workspace.create(dst) as ws:
        result = vtk_geom_to_blockmodel(vtk, ws, "bm_rt")
        assert result.n_cells == N_CELLS
        assert result.shape == (N_U, N_V, N_Z)
        np.testing.assert_allclose(result.u_cells, np.full(N_U, CELL_SIZE), atol=1e-6)
        np.testing.assert_allclose(result.v_cells, np.full(N_V, CELL_SIZE), atol=1e-6)


def test_vtk_to_blockmodel_splits_multicomponent_cell_data(
    vtk_image_data: pyvista.ImageData, tmp_path: Path
):
    mesh = vtk_image_data.copy()
    scalar = np.arange(mesh.n_cells, dtype=float)
    mesh.cell_data["scalar"] = scalar
    mesh.cell_data["vec"] = np.c_[scalar, 2 * scalar, 3 * scalar]

    with Workspace.create(tmp_path / "vec.geoh5") as ws:
        result = vtk_to_blockmodel(mesh, ws, "vec")
        exported = result.get_data("scalar")[0].values
        assert not result.get_data("vec")
        for factor, axis in enumerate("xyz", start=1):
            np.testing.assert_allclose(
                result.get_data(f"vec_{axis}")[0].values, factor * exported
            )


@pytest.mark.parametrize("signs", [(u, v, z) for u in (-1, 1) for v in (-1, 1) for z in (-1, 1)])
@pytest.mark.parametrize("structured", [False, True])
def test_model_created_from_grid_shares_its_axis_order(signs, structured):
    """Exports skip the alignment check for new models because of this invariant."""
    mesh = pyvista.ImageData(
        dimensions=(3, 4, 5), spacing=(1., 2., 3.), origin=(10., 20., 30.),
        direction_matrix=np.diag(signs),
    )
    if structured:
        mesh = mesh.cast_to_structured_grid()
    with Workspace() as ws:
        model = vtk_geom_to_blockmodel(mesh, ws, "model")

        assert _blockmodel_axis_flips(model, mesh) == (False, False, False)
