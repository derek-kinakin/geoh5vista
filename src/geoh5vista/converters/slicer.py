"""This module provides functions for converting geoh5py Slicer objects to PyVista data objects."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pyvista
from geoh5py.objects.slicer import Slicer

from .metadata import add_entity_metadata

__all__ = (
    "slicer_to_vtk_plane"
)


def _extract_slicer_position_orientation_from_element(
    element: ET.Element,
) -> tuple[list[float] | None, list[float] | None]:
    """
    Extract position and orientation data directly from an XML Element object.

    Use this when you already have an ET.Element (e.g., from .xml instead of .formatted_values).

    Args:
        element: An xml.etree.ElementTree.Element representing the IParameterList

    Returns:
        Tuple of (position_values, orientation_values) where each is a list of floats
        Returns (None, None) if extraction fails
    """
    try:
        position_values = None
        orientation_values = None

        # Find Position element - search recursively through the tree
        position_elem = element.find('.//Position')
        if position_elem is not None and position_elem.text:
            # Extract values from between curly braces
            text = position_elem.text.strip()
            if '{' in text and '}' in text:
                position_str = text.split('{')[1].split('}')[0]
                position_values = [float(val.strip()) for val in position_str.split(',')]

        # Find Orientation element
        orientation_elem = element.find('.//Orientation')
        if orientation_elem is not None and orientation_elem.text:
            # Extract values from between curly braces
            text = orientation_elem.text.strip()
            if '{' in text and '}' in text:
                orientation_str = text.split('{')[1].split('}')[0]
                orientation_values = [float(val.strip()) for val in orientation_str.split(',')]

        return position_values, orientation_values

    except ValueError:
        return None, None


def slicer_to_vtk_plane(slicer: Slicer) -> pyvista.DataSet:
    """Convert the Slicer position and orientation to a ``pyvista.PolyData`` object with
    custom metadata describing the slicer.

    The plane is generated locally and translated in float64 to preserve the
    stored position. Its local geometry retains PyVista's plane precision.

    Parameters
    ----------
    slicer : geoh5py.objects.slicer.Slicer
        The slicer to convert.

    Returns
    -------
    pyvista.PolyData
        The slicer geometry as a PolyData object.

    Raises
    ------
    ValueError
        If Visual Parameters lack a finite position or a finite nonzero normal.

    """

    parameters = slicer.get_data("Visual Parameters")
    if not parameters or parameters[0].xml is None:
        raise ValueError("Slicer is missing Visual Parameters XML.")
    slicer_params = parameters[0].xml

    # Try the XML-based extraction
    position_values, orientation_values = _extract_slicer_position_orientation_from_element(
        slicer_params
    )

    # Ensure we have valid values before proceeding
    if position_values is None or orientation_values is None:
        raise ValueError(
            "Failed to extract slicer position and orientation from Visual Parameters."
        )

    position = np.asarray(position_values, dtype=np.float64)
    normal = np.asarray(orientation_values, dtype=np.float64)
    if (
        position.shape != (3,) or normal.shape != (3,)
        or not np.isfinite(position).all() or not np.isfinite(normal).all()
    ):
        raise ValueError("Slicer position and orientation must contain three finite coordinates.")
    scale = np.max(np.abs(normal))
    if scale == 0:
        raise ValueError("Slicer orientation must be nonzero.")
    normal = normal / scale
    normal /= np.linalg.norm(normal)

    output = pyvista.Plane(direction=normal)
    output.points = np.asarray(output.points, dtype=np.float64) + position

    output = add_entity_metadata(output, slicer)
    output.user_dict["normal"] = orientation_values
    output.user_dict["origin"] = position_values
    return output
