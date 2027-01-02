"""Transfer source and display metadata between geoh5py entities and PyVista objects."""

from __future__ import annotations

import pyvista
from geoh5py.groups.base import Group
from geoh5py.groups.root import RootGroup
from geoh5py.objects.object_base import ObjectBase

from ..io._visibility import entity_visibility

__all__ = (
    "add_entity_metadata",
    "restore_entity_metadata",
)


def _unique_name(container, name: str, uid: str | None) -> str:
    if name not in container:
        return name
    base = f"{name} [{uid or 'source'}]"
    candidate = base
    index = 2
    while candidate in container:
        candidate = f"{base} {index}"
        index += 1
    return candidate


def _read_user_dict(data: pyvista.DataSet) -> dict:
    """Read metadata without initializing field data on the input dataset.

    PyVista's ``user_dict`` accessor can create field data; isolate that
    initialization on a shallow copy when inspecting caller-owned input.
    """
    return dict(data.copy(deep=False).user_dict)


def _read_geoh5_metadata(data: pyvista.DataSet) -> dict:
    """Read the geoh5 metadata dictionary, or return an empty one if absent."""
    metadata = _read_user_dict(data).get("geoh5")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("geoh5 metadata must be a dictionary.")
    return metadata


def _is_drillhole_component(data: pyvista.DataSet) -> bool:
    """Identify a leaf of a drillhole composite, which cannot be exported."""
    drillhole = _read_geoh5_metadata(data).get("drillhole", {})
    if not isinstance(drillhole, dict):
        raise TypeError("geoh5.drillhole must be a dictionary.")
    return drillhole.get("role") in ("collar", "trace", "intervals", "points")


def _entity_colour(entity: ObjectBase) -> list[int]:
    """Return the object's Visual Parameters RGB colour, or black when unset."""
    visual_parameters = entity.get_data("Visual Parameters")
    if not visual_parameters:
        return [0, 0, 0]
    colour = getattr(visual_parameters[0], "colour", None)
    if colour is None:
        return [0, 0, 0]
    return [colour[0], colour[1], colour[2]]


def add_entity_metadata[T: pyvista.DataObject](output: T, entity: ObjectBase | Group) -> T:
    """Add geoh5 entity metadata to a VTK object as a user_dict.

    The metadata is stored in ``output.user_dict["geoh5"]`` as a nested
    dictionary containing schema version, source, and display information.
    Existing referenced-array, object-array and generated Curve metadata are preserved.
    Visibility is the entity's stored checkbox, independent of views and parents.
    A missing attribute defaults to True; malformed stored values raise ValueError.

    Parameters
    ----------
    output : pyvista.DataObject
        The VTK data object to update in place.
    entity : geoh5py.objects.object_base.ObjectBase or geoh5py.groups.base.Group
        The geoh5py entity to source the metadata from.

    Returns
    -------
    pyvista.DataObject
        The same VTK data object with added metadata.
    """
    parent_uid = (
        str(entity.parent.uid)
        if entity.parent is not None
        and not (isinstance(entity.parent, RootGroup) and not entity.parent.on_file)
        else None
    )
    existing = output.user_dict.get("geoh5", {})
    metadata = {
        "schema_version": 1,
        "source": {
            "uid": str(entity.uid),
            "entity_type": entity.__class__.__name__,
            "parent_uid": parent_uid,
        },
        "display": {
            "name": entity.name,
            "colour": _entity_colour(entity) if isinstance(entity, ObjectBase)
            else [255, 255, 255],
            "visible": entity_visibility(entity),
        },
    }
    for key in ("arrays", "curve", "object_arrays"):
        if key in existing:
            metadata[key] = existing[key]
    output.user_dict["geoh5"] = metadata
    return output


def restore_entity_metadata(
    output: ObjectBase, data: pyvista.DataSet, *, name: str | None = None,
) -> ObjectBase:
    """Restore geoh5 display metadata onto an existing geoh5 entity.

    Reads schema version 1 from ``data.user_dict["geoh5"]``. Missing
    metadata or display fields leave the corresponding entity defaults
    unchanged. All supported fields are validated before applying changes.
    Source UID, parent UID, and entity type are not restored. The input
    dataset is not modified.

    Parameters
    ----------
    output : geoh5py.objects.object_base.ObjectBase
        The newly created entity to update in place.
    data : pyvista.DataSet
        The PyVista object containing geoh5 metadata.
    name : str or None, optional
        An explicit name overriding the stored display name.
        Only applied when geoh5 metadata is present.

    Returns
    -------
    geoh5py.objects.object_base.ObjectBase
        The updated entity.

    Raises
    ------
    TypeError
        If the metadata schema or a supported display value is invalid.
    """
    user_dict = _read_user_dict(data)
    if "geoh5" not in user_dict:
        return output
    metadata = user_dict["geoh5"]
    if not isinstance(metadata, dict):
        raise TypeError("geoh5 metadata must be a dictionary.")
    version = metadata.get("schema_version")
    if type(version) is not int or version != 1:
        raise TypeError("geoh5.schema_version must be the integer 1.")
    display = metadata.get("display", {})
    if not isinstance(display, dict):
        raise TypeError("geoh5.display must be a dictionary.")
    restored_name = name if name is not None else display.get("name")
    if (name is not None or "name" in display) and not isinstance(restored_name, str):
        raise TypeError("geoh5.display.name must be a string.")
    if "visible" in display and not isinstance(display["visible"], bool):
        raise TypeError("geoh5.display.visible must be a boolean.")
    if "colour" in display:
        colour = display["colour"]
        if (
            not isinstance(colour, (list, tuple))
            or len(colour) != 3
            or not all(type(value) is int and 0 <= value <= 255 for value in colour)
        ):
            raise TypeError(
                "geoh5.display.colour must contain three RGB integers between 0 and 255."
            )
    if restored_name is not None and restored_name != output.name:
        output.name = restored_name
    if "visible" in display:
        output.visible = display["visible"]
    if "colour" in display:
        visual_parameters = output.visual_parameters
        if visual_parameters is None:
            visual_parameters = output.add_default_visual_parameters()
        visual_parameters.colour = list(display["colour"])
    return output
