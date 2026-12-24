"""Inspect a workspace's native hierarchy and filter conversion by visibility.

Usage: ``python explore_hierarchy.py [output.geoh5]`` (default: ``hierarchy.geoh5``).
"""

import sys
from pathlib import Path

import numpy as np
from geoh5py.groups import ContainerGroup
from geoh5py.objects import Curve, Points
from geoh5py.workspace import Workspace

import geoh5vista


def build_workspace(path: Path) -> None:
    path.unlink(missing_ok=True)
    with Workspace.create(path) as workspace:
        survey = ContainerGroup.create(workspace, name="Survey")
        stations = np.random.default_rng(0).random((5, 3))
        Points.create(workspace, name="Stations", parent=survey, vertices=stations)
        line = Curve.create(
            workspace, name="Old line", parent=survey, vertices=np.array([[0.0, 0, 0], [10, 0, 0]])
        )
        line.visible = False


def print_tree(hierarchy, uid, depth=0) -> None:
    for child in hierarchy.children(uid):
        state = "visible" if child.visible else "hidden"
        print(f"{'  ' * depth}{child.name} ({child.kind}, {child.entity_type}, {state})")
        print_tree(hierarchy, child.uid, depth + 1)


def main(path: Path) -> None:
    build_workspace(path)

    # The hierarchy includes organizational groups and each entity's own checkbox.
    hierarchy = geoh5vista.read_workspace_hierarchy(path)
    print_tree(hierarchy, hierarchy.root_uid)

    everything = geoh5vista.read_geoh5(path)
    visible_only = geoh5vista.read_geoh5(path, load_only_visible=True)
    print("All objects:    ", everything.keys())
    print("Visible objects:", visible_only.keys())


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "hierarchy.geoh5"))
