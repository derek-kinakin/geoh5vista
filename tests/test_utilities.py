"""Tests for the deprecated utilities module."""

import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from geoh5vista.utilities import check_orthogonal, normalize_visibility


@pytest.mark.parametrize(
    ("axis_v", "expected"),
    [
        (np.array([0.0, 1.0, 0.0]), True),
        (np.array([1e-3, 1.0, 0.0]), False),
        (np.array([-1e-3, 1.0, 0.0]), False),
        (np.array([0.999e-6, 1.0, 0.0]), True),
        (np.array([1e-6, 1.0, 0.0]), False),
        (np.array([1.001e-6, 1.0, 0.0]), False),
    ],
)
def test_check_orthogonal_uses_absolute_dot_product_tolerance(axis_v, expected):
    axes = (
        np.array([1.0, 0.0, 0.0]),
        axis_v,
        np.array([0.0, 0.0, 1.0]),
    )
    assert check_orthogonal(*axes) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (2, True),
        (np.bool_(True), True),
        (np.bool_(False), False),
        (np.int8(1), True),
        (np.int8(0), False),
        (np.uint8(0), False),
        (np.int64(3), True),
        (None, True),
        (np.array(0, dtype=np.int8), False),
        (np.array([0, 0], dtype=np.int8), False),
        (np.array([0, 1], dtype=np.int8), True),
        (np.array([], dtype=np.int8), False),
        ([0, 1], True),
        ([], False),
        ({"Visible": np.array([0, 0], dtype=np.int8)}, False),
        ({"Visible": np.array([1, 0], dtype=np.int8)}, True),
        ({"Visible": np.array([True])}, True),
        ({"Visible": np.int8(0)}, False),
        ({"Visible": False}, False),
        (
            np.array(
                [(b"{view-1}", 0), (b"{view-2}", 0)],
                dtype=[("ViewID", "S36"), ("Visible", np.int32)],
            ),
            False,
        ),
        (
            np.array(
                [(b"{view-1}", 0), (b"{view-2}", 1)],
                dtype=[("ViewID", "S36"), ("Visible", np.int32)],
            ),
            True,
        ),
    ],
)
def test_normalize_visibility(value, expected):
    with pytest.deprecated_call():
        result = normalize_visibility(value)
    assert result is expected


def test_normalize_visibility_warns_once_at_caller():
    with pytest.warns(DeprecationWarning, match="removed in 0.17") as record:
        assert normalize_visibility({"Visible": np.int8(0)}) is False
    assert len(record) == 1
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "value",
    ["yes", 1.0, {"Other": 1}, object(), np.array(["a"])],
)
def test_normalize_visibility_unrecognized_warns_and_is_visible(value):
    with (
        pytest.deprecated_call(),
        pytest.warns(UserWarning, match="Unrecognized visibility value") as record,
    ):
        assert normalize_visibility(value) is True
    assert record[0].filename == __file__
