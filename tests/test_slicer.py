"""Tests for the slicer module."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import pyvista
from geoh5py.objects import Slicer
from geoh5py.workspace import Workspace

from geoh5vista import read_geoh5, read_geoh5_entities
from geoh5vista.converters import slicer as slicer_module
from geoh5vista.converters.dispatch import geoh5wrap


def _slicer(xml):
    return SimpleNamespace(
        get_data=Mock(return_value=[SimpleNamespace(xml=ET.fromstring(xml))])
    )


def test_slicer_to_vtk_plane(monkeypatch):
    slicer = _slicer(
        "<Parameters><Nested><Position> { 1, 2, 3 } </Position>"
        "<Orientation>{1, 0, 0}</Orientation></Nested></Parameters>"
    )
    add_metadata = Mock(side_effect=lambda output, _: output)
    monkeypatch.setattr(slicer_module, "add_entity_metadata", add_metadata)

    plane = slicer_module.slicer_to_vtk_plane(slicer)

    slicer.get_data.assert_called_once_with("Visual Parameters")
    add_metadata.assert_called_once_with(plane, slicer)
    assert plane.center == pytest.approx((1, 2, 3))
    assert plane.bounds[:2] == pytest.approx((1, 1))
    assert plane.user_dict["origin"] == [1, 2, 3]
    assert plane.user_dict["normal"] == [1, 0, 0]


@pytest.mark.parametrize(
    "values",
    [
        "<Orientation>{1, 0, 0}</Orientation>",
        "<Position>{1, 2, 3}</Position>",
        "<Position>1, 2, 3</Position><Orientation>{1, 0, 0}</Orientation>",
        "<Position>{1, 2, 3}</Position><Orientation></Orientation>",
        "<Position>{1, invalid, 3}</Position><Orientation>{1, 0, 0}</Orientation>",
        "<Position>{1, 2, 3}</Position><Orientation>{1, invalid, 0}</Orientation>",
    ],
)
def test_slicer_to_vtk_plane_rejects_missing_or_malformed_values(values, capsys):
    slicer = _slicer(f"<Parameters>{values}</Parameters>")

    with pytest.raises(
        ValueError,
        match=r"^Failed to extract slicer position and orientation from Visual Parameters\.$",
    ):
        slicer_module.slicer_to_vtk_plane(slicer)
    assert capsys.readouterr().out == ""


def test_slicer_unexpected_xml_error_propagates():
    element = Mock()
    element.find.side_effect = RuntimeError("XML backend failed")
    slicer = SimpleNamespace(
        get_data=Mock(return_value=[SimpleNamespace(xml=element)])
    )
    with pytest.raises(RuntimeError, match="XML backend failed"):
        slicer_module.slicer_to_vtk_plane(slicer)


@pytest.mark.parametrize(
    ("position", "orientation", "message"),
    [
        ("{1, 2}", "{1, 0, 0}", "three finite coordinates"),
        ("{1, 2, 3}", "{1, 0}", "three finite coordinates"),
        ("{nan, 2, 3}", "{1, 0, 0}", "three finite coordinates"),
        ("{1, 2, 3}", "{inf, 0, 0}", "three finite coordinates"),
        ("{1, 2, 3}", "{0, 0, 0}", "orientation must be nonzero"),
    ],
)
def test_slicer_rejects_invalid_plane_geometry(position, orientation, message):
    slicer = _slicer(
        f"<Parameters><Position>{position}</Position>"
        f"<Orientation>{orientation}</Orientation></Parameters>"
    )
    with pytest.raises(ValueError, match=message):
        slicer_module.slicer_to_vtk_plane(slicer)


@pytest.mark.parametrize("parameters", [[], [SimpleNamespace(xml=None)]])
def test_slicer_requires_visual_parameters(parameters):
    slicer = SimpleNamespace(get_data=Mock(return_value=parameters))
    with pytest.raises(ValueError, match="missing Visual Parameters XML"):
        slicer_module.slicer_to_vtk_plane(slicer)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_slicer_normalizes_extreme_orientation(monkeypatch, scale):
    normal = [scale, 2 * scale, 3 * scale]
    slicer = _slicer(
        f"<Parameters><Position>{{0,0,0}}</Position>"
        f"<Orientation>{{{','.join(map(str, normal))}}}</Orientation></Parameters>"
    )
    monkeypatch.setattr(slicer_module, "add_entity_metadata", lambda output, _: output)
    plane = slicer_module.slicer_to_vtk_plane(slicer)
    np.testing.assert_array_equal(
        plane.points, pyvista.Plane(direction=(1, 2, 3)).points,
    )
    assert plane.user_dict["normal"] == normal


@pytest.mark.parametrize("orientation", [(1., 2., 3.), (0., 0., 1.)])
def test_slicer_large_coordinates_survive_all_read_paths_and_vtp(tmp_path: Path, orientation):
    path = tmp_path / "slicer.geoh5"
    position = np.array([650000.123456, 5500000.234567, 1200.345678])
    with Workspace.create(path) as ws:
        slicer = Slicer.create(ws, name="slicer")
        slicer.add_default_visual_parameters().values = (
            f"<IParameterList><Position>{{{','.join(map(str, position))}}}</Position>"
            f"<Orientation>{{{','.join(map(str, orientation))}}}</Orientation></IParameterList>"
        )
        uid = slicer.uid
    with Workspace(path, mode="r") as ws:
        direct = geoh5wrap(ws.get_entity(uid)[0])
    full = read_geoh5(path)["slicer"]
    selective = read_geoh5_entities(path, uid)[0]
    reference = np.asarray(pyvista.Plane(direction=orientation).points, dtype=np.float64) + position
    for plane in (direct, full, selective):
        assert plane.points.dtype == np.float64
        np.testing.assert_array_equal(plane.points, reference)
        np.testing.assert_allclose(plane.center, position, rtol=0, atol=1e-8)
        assert plane.user_dict["origin"] == list(position)
        assert plane.user_dict["normal"] == list(orientation)
    vtp = tmp_path / "slicer.vtp"
    full.save(vtp)
    saved = pyvista.read(vtp)
    np.testing.assert_array_equal(saved.points, reference)
    assert saved.user_dict["origin"] == list(position)
    assert saved.user_dict["normal"] == list(orientation)
