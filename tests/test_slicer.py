"""Tests for the slicer module."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from geoh5vista.converters import slicer as slicer_module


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
