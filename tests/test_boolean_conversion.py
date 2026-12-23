"""Native Boolean channel import and integer export."""

import numpy as np
import pytest
from geoh5py.data import BooleanData, IntegerData
from geoh5py.groups import DrillholeGroup
from geoh5py.objects import BlockModel, Curve, Drillhole, Grid2D, Points, Surface
from geoh5py.workspace import Workspace

from geoh5vista import read_geoh5_entities
from geoh5vista.converters.blockmodel import blockmodel_to_vtk, vtk_to_blockmodel
from geoh5vista.converters.curve import curve_to_vtk, vtk_to_curve
from geoh5vista.converters.drillholes import drillhole_to_vtk
from geoh5vista.converters.grid2d import grid2d_to_vtk, vtk_to_grid2d
from geoh5vista.converters.points import points_to_vtk, vtk_to_points
from geoh5vista.converters.surface import surface_to_vtk, vtk_to_surface


@pytest.mark.parametrize(
    ("kind", "convert", "export", "descending"),
    [
        (Points, points_to_vtk, vtk_to_points, False),
        (Curve, curve_to_vtk, vtk_to_curve, False),
        (Surface, surface_to_vtk, vtk_to_surface, False),
        (Grid2D, grid2d_to_vtk, vtk_to_grid2d, False),
        (BlockModel, blockmodel_to_vtk, vtk_to_blockmodel, False),
        (BlockModel, blockmodel_to_vtk, vtk_to_blockmodel, True),
    ],
)
def test_boolean_channels_full_selective_and_export(tmp_path, kind, convert, export, descending):
    source, target = tmp_path / "source.geoh5", tmp_path / "target.geoh5"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    with Workspace.create(source) as ws:
        if kind is Points:
            obj = kind.create(ws, vertices=vertices)
        elif kind is Curve:
            obj = kind.create(
                ws, vertices=vertices, cells=np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
            )
        elif kind is Surface:
            obj = kind.create(
                ws, vertices=vertices,
                cells=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]),
            )
        elif kind is Grid2D:
            obj = kind.create(ws, u_count=3, v_count=2)
        else:
            obj = kind.create(
                ws,
                u_cell_delimiters=np.array([0., -1., -3.] if descending else [0., 1., 2.]),
                v_cell_delimiters=np.array([0., 1., 2., 3.]),
                z_cell_delimiters=np.array([0., 1., 2.]),
            )
        associations = ["VERTEX"] if kind is Points else (
            ["CELL"] if kind in (Grid2D, BlockModel) else ["VERTEX", "CELL"]
        )
        values_by_association = {}
        for association in associations:
            count = obj.n_vertices if association == "VERTEX" else obj.n_cells
            values = np.isin(np.arange(count) % 5, [0, 1])
            values_by_association[association] = values
            obj.add_data({
                f"flag_{association}": {
                    "type": "boolean", "association": association, "values": values,
                }
            })
        if kind is BlockModel:
            obj.add_data({"index": {"association": "CELL", "values": np.arange(obj.n_cells)}})
        uid = obj.uid

    with Workspace(source, mode="r") as ws:
        obj = ws.get_entity(uid)[0]
        for association in associations:
            native = obj.get_data(f"flag_{association}")[0]
            assert isinstance(native, BooleanData)
            np.testing.assert_array_equal(native.values, values_by_association[association])
        full = convert(obj)
    selected = read_geoh5_entities(source, uid)[0]
    for mesh in (full, selected):
        for association in associations:
            name = f"flag_{association}"
            arrays = mesh.point_data if association == "VERTEX" else mesh.cell_data
            other = mesh.cell_data if association == "VERTEX" else mesh.point_data
            assert name in arrays and name not in other
            assert f"{name}_names" not in mesh.array_names
            assert arrays[name].dtype == np.bool_
            expected = values_by_association[association]
            if kind is BlockModel:
                expected = expected[np.asarray(mesh.cell_data["index"], dtype=int)]
            np.testing.assert_array_equal(arrays[name], expected)
    with Workspace.create(target) as ws:
        exported_uid = export(full, ws, "exported").uid
    with Workspace(target, mode="r") as ws:
        obj = ws.get_entity(exported_uid)[0]
        for association in associations:
            data = obj.get_data(f"flag_{association}")[0]
            assert isinstance(data, IntegerData) and not isinstance(data, BooleanData)
            assert data.association.name == association
            expected = values_by_association[association]
            if kind is BlockModel:
                expected = expected[obj.get_data("index")[0].values]
            np.testing.assert_array_equal(data.values, expected.astype(int))


def test_drillhole_boolean_validity_full_and_selective(tmp_path):
    path = tmp_path / "drillhole.geoh5"
    with Workspace.create(path) as ws:
        group = DrillholeGroup.create(ws)
        hole = Drillhole.create(
            ws, parent=group, collar=[0., 0., 0.], end_of_hole=10.,
            surveys=np.array([[0., 0., -90.], [10., 0., -90.]]),
        )
        hole.add_data({
            "point_flag": {
                "type": "boolean", "depth": np.array([2., 8.]),
                "values": np.array([False, True]),
            },
            "interval_flag": {
                "type": "boolean", "from-to": np.array([[0., 5.], [5., 10.]]),
                "values": np.array([True, False]),
            },
        })
        uid = hole.uid
    with Workspace(path, mode="r") as ws:
        full = drillhole_to_vtk(ws.get_entity(uid)[0])
    selected = read_geoh5_entities(path, uid)[0]
    for composite in (full, selected):
        for kind, name, values, association in (
            ("points", "point_flag", [False, True], "point_data"),
            ("intervals", "interval_flag", [True, False], "cell_data"),
        ):
            arrays = getattr(composite[kind][0], association)
            assert arrays[name].dtype == np.bool_
            np.testing.assert_array_equal(arrays[name], values)
            np.testing.assert_array_equal(arrays[f"{name}__valid"], [True, True])
