"""Root-alias reconciliation must be shared, read-only, and payload-selective."""

import hashlib
from uuid import UUID, uuid4

import h5py
import numpy as np
import pytest
from geoh5py.groups import ContainerGroup, DrillholeGroup, Group
from geoh5py.objects import Drillhole, ObjectBase, Octree, Points, Surface
from geoh5py.workspace import Workspace

from geoh5vista import catalog_geoh5, read_geoh5_entities, read_workspace_hierarchy
from geoh5vista.io import selective
from geoh5vista.io._hdf5 import project_group
from geoh5vista.io.hierarchy import read_hierarchy, snapshot_hierarchy


def key(uid):
    return "{" + str(uid) + "}"


def split_root(project):
    """Split only the synthetic fixture, preserving the indexed group's links."""
    indexed = project["Root"]
    del project["Root"]
    root = project.create_group("Root")
    for label, value in indexed.attrs.items():
        root.attrs[label] = value
    root["Type"] = indexed["Type"]
    for family in ("Groups", "Objects", "Data"):
        root.create_group(family)
    return root, indexed


@pytest.fixture
def root_fixture(tmp_path):
    path = tmp_path / "roots.geoh5"
    with Workspace.create(path) as workspace:
        root_uid = workspace.root.uid
        first = Points.create(
            workspace, uid=UUID(int=10), name="catalog_only", vertices=[[0., 0., 0.]],
        )
        first.add_default_visual_parameters().colour = [10, 20, 30]
        first.visible = False
        grade = first.add_data({
            "grade": {"values": np.array([3.]), "association": "VERTEX"},
        })
        grade_uid = grade.uid
        second = Points.create(
            workspace, uid=UUID(int=20), name="reader_only", vertices=[[1., 1., 1.]],
        )
        orphan = Points.create(
            workspace, uid=UUID(int=30), name="orphan", vertices=[[2., 2., 2.]],
        )
        first_uid, second_uid, orphan_uid = first.uid, second.uid, orphan.uid
    with h5py.File(path, "r+") as file:
        del file["GEOSCIENCE/Root/Objects"][key(orphan_uid)]
    return path, root_uid, first_uid, second_uid, orphan_uid, grade_uid


def instrument(monkeypatch, path):
    reads, handles, modes = [], [], []
    getitem = h5py.Dataset.__getitem__
    read_direct = h5py.Dataset.read_direct
    open_file = h5py.File.__init__
    open_workspace = Workspace.__init__
    allowed = set()

    def check(dataset):
        display = dataset.parent.attrs.get("Name") == "Visual Parameters"
        if not display:
            assert any(key(uid) in dataset.name for uid in allowed), dataset.name
        reads.append(dataset.name)

    def guarded_getitem(dataset, selection):
        check(dataset)
        return getitem(dataset, selection)

    def guarded_direct(dataset, dest, source_sel=None, dest_sel=None):
        check(dataset)
        return read_direct(dataset, dest, source_sel, dest_sel)

    def tracked(file, *args, **kwargs):
        open_file(file, *args, **kwargs)
        handles.append(file)
        if file.filename == str(path):
            modes.append(file.mode)
            assert file.mode == "r"

    def no_source(workspace, h5file=None, **kwargs):
        assert h5file is None, "Source must not be opened as an eager workspace"
        open_workspace(workspace, h5file, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded_getitem)
    monkeypatch.setattr(h5py.Dataset, "read_direct", guarded_direct)
    monkeypatch.setattr(h5py.File, "__init__", tracked)
    monkeypatch.setattr(Workspace, "__init__", no_source)
    return allowed, reads, handles, modes


@pytest.mark.parametrize("rootless", [False, True])
def test_native_hierarchy_snapshot_is_detached(root_fixture, monkeypatch, rootless):
    path, root_uid, first_uid, second_uid, orphan_uid, _ = root_fixture
    if rootless:
        with h5py.File(path, "r+") as source:
            project = project_group(source)
            del project["Root"]
            del project["Groups"][key(root_uid)]
    before = hashlib.sha256(path.read_bytes()).digest()

    def forbidden(*args, **kwargs):
        raise AssertionError("Hierarchy snapshots must not read payloads or create entities.")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbidden)
    monkeypatch.setattr(h5py.Dataset, "read_direct", forbidden)
    monkeypatch.setattr(Workspace, "__init__", forbidden)
    with h5py.File(path, "r") as source:
        version, nodes = read_hierarchy(project_group(source))
        snapshot = snapshot_hierarchy(version, nodes)
    assert hashlib.sha256(path.read_bytes()).digest() == before
    path.unlink()

    expected = (
        [first_uid, second_uid, orphan_uid] if rootless else [root_uid, first_uid, second_uid]
    )
    assert [node.uid for node in snapshot.nodes] == list(map(str, expected))
    assert snapshot.root_uid == (None if rootless else str(root_uid))
    assert snapshot.node(first_uid).name == "catalog_only"
    assert snapshot.node(first_uid).parent_uid == (None if rootless else str(root_uid))
    assert all(not hasattr(node, "group") for node in snapshot.nodes)
    if rootless:
        assert snapshot.top_level_uids == tuple(map(str, expected))
    else:
        assert [node.uid for node in snapshot.children(root_uid)] == list(map(str, expected[1:]))
        assert list(snapshot.descendants(root_uid)) == list(snapshot.nodes[1:])


def test_snapshot_keeps_organizational_groups_and_unsupported_objects(tmp_path, monkeypatch):
    path = tmp_path / "hierarchy.geoh5"
    with Workspace.create(path) as workspace:
        root_uid = workspace.root.uid
        folder = ContainerGroup.create(workspace, uid=UUID(int=10), name="same")
        points = Points.create(
            workspace, uid=UUID(int=1), parent=folder, name="same", vertices=[[0., 0., 0.]],
        )
        nested = ContainerGroup.create(
            workspace, uid=UUID(int=20), parent=folder, name="same",
        )
        unsupported = Octree.create(
            workspace, uid=UUID(int=2), parent=nested, name="same",
        )
        empty = ContainerGroup.create(workspace, uid=UUID(int=30), name="empty")
        expected = [root_uid, folder.uid, points.uid, nested.uid, unsupported.uid, empty.uid]
        expected_names = [entity.name for entity in (folder, points, nested, unsupported)]
        folder_uid, nested_uid, unsupported_uid, empty_uid = (
            folder.uid, nested.uid, unsupported.uid, empty.uid,
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("Hierarchy snapshots must not read payloads or create entities.")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbidden)
    monkeypatch.setattr(h5py.Dataset, "read_direct", forbidden)
    monkeypatch.setattr(Workspace, "__init__", forbidden)
    with h5py.File(path, "r") as source:
        version, nodes = read_hierarchy(project_group(source))
        snapshot = snapshot_hierarchy(version, nodes)
    path.unlink()

    assert [node.uid for node in snapshot.nodes] == list(map(str, expected))
    assert snapshot.node(folder_uid).is_object is False
    assert snapshot.node(unsupported_uid).is_object is True
    assert snapshot.node(unsupported_uid).conversion_supported is False
    assert snapshot.node(unsupported_uid).parent_uid == str(nested_uid)
    assert [node.uid for node in snapshot.descendants(folder_uid)] == list(map(str, expected[2:5]))
    assert snapshot.children(empty_uid) == ()
    assert [node.name for node in snapshot.nodes[1:5]] == expected_names


@pytest.mark.parametrize("version", [1.0, 2.0, 2.1])
def test_snapshot_keeps_native_drillhole_identity_not_generated_components(tmp_path, version):
    path = tmp_path / "drillhole-hierarchy.geoh5"
    with Workspace.create(path, version=version) as workspace:
        group = DrillholeGroup.create(workspace, name="Drillholes")
        hole = Drillhole.create(
            workspace, parent=group, name="DH/001", collar=[0., 0., 0.],
        )
        group_uid, hole_uid = group.uid, hole.uid
    with h5py.File(path, "r") as source:
        stored_version, nodes = read_hierarchy(project_group(source))
        snapshot = snapshot_hierarchy(stored_version, nodes)
    path.unlink()

    assert snapshot.version == version
    assert len(snapshot.nodes) == 3
    node = snapshot.node(hole_uid)
    assert node.name == "DH/001"
    assert node.parent_uid == str(group_uid)
    assert node.entity_type == ("Drillhole" if version == 1.0 else "ConcatenatedDrillhole")
    assert snapshot.children(group_uid) == (node,)
    assert snapshot.children(hole_uid) == ()


@pytest.mark.parametrize("layout", [
    "hardlink", "equivalent", "disjoint", "overlap", "unindexed", "hierarchy-only",
])
def test_root_aliases_catalog_reader_parity(root_fixture, monkeypatch, layout):
    path, root_uid, first_uid, second_uid, orphan_uid, grade_uid = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        if layout not in ("hardlink", "unindexed"):
            root, indexed = split_root(project)
            root["Objects"][key(first_uid)] = project["Objects"][key(first_uid)]
            if layout in ("disjoint", "hierarchy-only"):
                del indexed["Objects"][key(first_uid)]
            elif layout == "equivalent":
                root["Objects"][key(second_uid)] = project["Objects"][key(second_uid)]
            root.attrs["Name"] = "Stale root"
            root.attrs["Visible"] = False
            indexed.attrs["Name"] = "Resolved root"
            indexed.attrs["Visible"] = True
            if layout == "hierarchy-only":
                del project["Objects"][key(first_uid)]
                del project["Data"][key(grade_uid)]
        elif layout == "unindexed":
            del project["Groups"][key(root_uid)]
        else:
            assert project["Root"].id == project["Groups"][key(root_uid)].id
        resolved = project["Root"] if layout == "unindexed" else project["Groups"][key(root_uid)]
        expected_root = (root_uid, str(resolved.attrs["Name"]), bool(resolved.attrs["Visible"]))
    expected_uids = [second_uid] if layout in ("disjoint", "hierarchy-only") else [
        first_uid, second_uid,
    ]
    before = hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns
    allowed, reads, handles, modes = instrument(monkeypatch, path)
    roots = []
    convert = selective.entities_to_vtk

    def check_root(entities, **kwargs):
        root = entities[0].workspace.root
        roots.append((root.uid, root.name, root.visible))
        return convert(entities, **kwargs)

    monkeypatch.setattr(selective, "entities_to_vtk", check_root)
    entries = catalog_geoh5(path)
    assert [entry.uid for entry in entries] == list(map(str, expected_uids))
    assert all(entry.parent_uid == str(root_uid) for entry in entries)
    if first_uid in expected_uids:
        assert entries[0].visible is False
        assert entries[0].colour == (10, 20, 30)
    else:
        with pytest.raises(ValueError, match="not reachable"):
            read_geoh5_entities(path, first_uid)
    assert not any(name.endswith("/Vertices") for name in reads)
    assert str(orphan_uid) not in " ".join(reads)
    with pytest.raises(ValueError, match="not reachable"):
        read_geoh5_entities(path, orphan_uid)
    for entry in entries:
        xyz = [0., 0., 0.] if entry.uid == str(first_uid) else [1., 1., 1.]
        allowed.clear()
        allowed.add(UUID(entry.uid))
        if entry.uid == str(first_uid):
            allowed.add(grade_uid)
        start = len(reads)
        block = read_geoh5_entities(path, entry.uid)[0]
        metadata = block.user_dict["geoh5"]
        assert metadata["source"]["uid"] == entry.uid
        assert metadata["source"]["parent_uid"] == entry.parent_uid
        assert metadata["source"]["entity_type"] == entry.entity_type
        assert metadata["display"]["visible"] == entry.visible
        np.testing.assert_array_equal(block.points, [xyz])
        assert any(name.endswith("/Vertices") for name in reads[start:])
        if entry.uid == str(first_uid):
            np.testing.assert_array_equal(block["grade"], [3.])
    allowed.update([first_uid, second_uid, grade_uid])
    result = read_geoh5_entities(path, root_uid)
    assert [block.user_dict["geoh5"]["source"]["uid"] for block in result] == [
        *map(str, expected_uids),
    ]
    assert (hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns) == before
    assert handles and all(not file.id.valid for file in handles)
    assert modes and set(modes) == {"r"}
    assert roots and all(value == expected_root for value in roots)
    path.unlink()
    assert result[0].copy(deep=True).n_points == 1


@pytest.mark.parametrize(
    "damage", [
        "root-id", "root-type", "child-id", "child-definition", "parents", "cycle", "nested-cycle",
    ],
)
def test_conflicting_hierarchies_fail_before_payload(root_fixture, monkeypatch, damage):
    path, root_uid, first_uid, _, _, _ = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        root, indexed = split_root(project)
        root["Objects"][key(first_uid)] = project["Objects"][key(first_uid)]
        if damage == "root-id":
            indexed.attrs["ID"] = key(uuid4())
        elif damage == "root-type":
            del indexed["Type"]
            entity_type = indexed.create_group("Type")
            entity_type.attrs["ID"] = key(uuid4())
            entity_type.attrs["Name"] = "Other type"
        elif damage == "child-id":
            project["Objects"][key(first_uid)].attrs["ID"] = key(uuid4())
        elif damage == "child-definition":
            del indexed["Objects"][key(first_uid)]
            project.copy(
                project["Objects"][key(first_uid)], indexed["Objects"], name=key(first_uid)
            )
        elif damage == "parents":
            # A second parent that is not merely the other root representation.
            folder_uid = uuid4()
            folder = project["Groups"].create_group(key(folder_uid))
            folder.attrs["ID"], folder.attrs["Name"] = key(folder_uid), "Folder"
            folder["Type"] = root["Type"]
            folder.create_group("Objects")[key(first_uid)] = project["Objects"][key(first_uid)]
            indexed["Groups"][key(folder_uid)] = folder
        elif damage == "cycle":
            indexed["Groups"][key(root_uid)] = root
        else:
            folder_uid = uuid4()
            folder = project["Groups"].create_group(key(folder_uid))
            folder.attrs["ID"], folder.attrs["Name"] = key(folder_uid), "Folder"
            folder["Type"] = root["Type"]
            folder.create_group("Groups")[key(folder_uid)] = folder
            indexed["Groups"][key(folder_uid)] = folder
    before = hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns
    _, reads, handles, modes = instrument(monkeypatch, path)
    for reader in (
        lambda: catalog_geoh5(path), lambda: read_geoh5_entities(path, first_uid),
    ):
        with pytest.raises(ValueError, match="hierarchy"):
            reader()
    assert not any(name.endswith("/Vertices") for name in reads)
    assert (hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns) == before
    assert handles and all(not file.id.valid for file in handles)
    assert modes and set(modes) == {"r"}
    path.unlink()


def test_stale_root_parent_links_are_not_traversed(root_fixture, monkeypatch):
    path, root_uid, first_uid, second_uid, stale_uid, grade_uid = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        root, indexed = split_root(project)
        folder = ContainerGroup.default_type_uid()
        stale = project["Groups"].create_group(key(uuid4()))
        stale.attrs["ID"] = stale.name.rsplit("/", 1)[-1]
        stale.attrs["Name"] = "Deleted folder"
        entity_type = stale.create_group("Type")
        entity_type.attrs["ID"], entity_type.attrs["Name"] = key(folder), "Container"
        stale.create_group("Objects")[key(first_uid)] = project["Objects"][key(first_uid)]
        stale["Objects"][key(stale_uid)] = project["Objects"][key(stale_uid)]
        # A stale branch links an active object under a second parent, as in
        # Analyst files retaining deleted organizational groups under /Root.
        root["Groups"][stale.attrs["ID"]] = stale
        root["Objects"][key(first_uid)] = indexed["Objects"][key(first_uid)]
        del project["Objects"][key(stale_uid)]
        stale_folder_uid = UUID(stale.attrs["ID"].strip("{}"))
    before = hashlib.sha256(path.read_bytes()).digest()
    allowed, reads, handles, _ = instrument(monkeypatch, path)
    entries = catalog_geoh5(path)
    assert [entry.uid for entry in entries] == list(map(str, [first_uid, second_uid]))
    assert all(entry.parent_uid == str(root_uid) for entry in entries)
    assert not any(name.endswith("/Vertices") for name in reads)
    for rejected in (stale_uid, stale_folder_uid):
        with pytest.raises(ValueError, match="not reachable"):
            read_geoh5_entities(path, rejected)
    allowed.update([first_uid, second_uid, grade_uid])
    blocks = read_geoh5_entities(path, root_uid)
    assert len(blocks) == 2
    assert not any(key(stale_uid) in name for name in reads)
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert handles and all(not handle.id.valid for handle in handles)
    path.unlink()
    np.testing.assert_array_equal(blocks[0].copy(deep=True)["grade"], [3.])


@pytest.mark.parametrize("indexed_root", [True, False])
def test_missing_root_uses_indexed_root_or_rootless_forest(root_fixture, indexed_root):
    path, root_uid, first_uid, second_uid, orphan_uid, _ = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        del project["Root"]
        if not indexed_root:
            del project["Groups"][key(root_uid)]

    entries = catalog_geoh5(path)
    if indexed_root:
        expected = [first_uid, second_uid]
        assert all(entry.parent_uid == str(root_uid) for entry in entries)
    else:
        expected = [first_uid, second_uid, orphan_uid]
        assert all(entry.parent_uid is None for entry in entries)
    assert [UUID(entry.uid) for entry in entries] == expected

    for entry in entries:
        block = read_geoh5_entities(path, entry.uid)[0]
        assert block.user_dict["geoh5"]["source"]["uid"] == entry.uid
        assert block.user_dict["geoh5"]["source"]["parent_uid"] == entry.parent_uid

    from geoh5vista import read_geoh5

    whole_workspace = read_geoh5(path, mode="r")
    whole_metadata = {
        block.user_dict["geoh5"]["source"]["uid"]:
        block.user_dict["geoh5"]["source"]["parent_uid"]
        for block in whole_workspace
    }
    assert whole_metadata == {entry.uid: entry.parent_uid for entry in entries}
    for block in whole_workspace:
        source = block.copy().user_dict["geoh5"]["source"]
        assert source["parent_uid"] == whole_metadata[source["uid"]]


def test_whole_workspace_reader_rootless_parent_provenance(root_fixture):
    from geoh5vista import read_geoh5

    path, root_uid, _, _, _, _ = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        del project["Root"]
        del project["Groups"][key(root_uid)]

    blocks = read_geoh5(path, mode="r")
    assert len(blocks) == 3
    assert all(
        block.user_dict["geoh5"]["source"]["parent_uid"] is None
        for block in blocks
    )


def test_rootless_cycle_is_rejected(root_fixture):
    path, root_uid, first_uid, second_uid, _, _ = root_fixture
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        del project["Root"]
        del project["Groups"][key(root_uid)]
        first = project["Objects"][key(first_uid)]
        second = project["Objects"][key(second_uid)]
        first.create_group("Objects")[key(second_uid)] = second
        second.create_group("Objects")[key(first_uid)] = first

    with pytest.raises(ValueError, match="cyclic hierarchy"):
        catalog_geoh5(path)


@pytest.mark.parametrize("version", [1.0, 2.0, 2.1])
@pytest.mark.parametrize("nested_side", ["root", "indexed", "unindexed", "rootless"])
def test_split_roots_nested_groups_and_drillholes(tmp_path, monkeypatch, version, nested_side):
    path = tmp_path / "nested.geoh5"
    channel_owners = {}
    with Workspace(path, version=version) as workspace:
        root_uid = workspace.root.uid
        folder = ContainerGroup.create(workspace, uid=UUID(int=1), name="Folder")
        nested = ContainerGroup.create(workspace, parent=folder, uid=UUID(int=2))
        group = DrillholeGroup.create(workspace, parent=nested, uid=UUID(int=3))
        holes = []
        for value in (5, 4):
            hole = Drillhole.create(
                workspace, parent=group, uid=UUID(int=value), name=f"DH-{value}",
                collar=[float(value), 0., 100.], end_of_hole=10.,
                surveys=np.array([[0., 0., -90.], [10., 45., -80.]]),
            )
            hole.add_data({
                "grade": {"from-to": np.array([[0., 10.]]), "values": np.array([float(value)])},
            })
            holes.append(hole.uid)
            for child in hole.children:
                channel_owners[str(child.uid)] = hole.uid
        point = Points.create(
            workspace, uid=UUID(int=10), name="Root-only", vertices=[[1., 2., 3.]],
        )
        point_uid, group_uid = point.uid, group.uid
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        if nested_side == "rootless":
            del project["Root"]
            del project["Groups"][key(root_uid)]
            del project["Groups"][key(nested.uid)]
        else:
            root, indexed = split_root(project)
            if nested_side == "indexed":
                root["Objects"][key(point_uid)] = project["Objects"][key(point_uid)]
                del indexed["Objects"][key(point_uid)]
            else:
                root["Groups"][key(folder.uid)] = project["Groups"][key(folder.uid)]
                del indexed["Groups"][key(folder.uid)]
                if nested_side == "unindexed":
                    del project["Groups"][root.attrs["ID"]]
                    del project["Groups"][key(folder.uid)]
                    del project["Groups"][key(nested.uid)]
                    del project["Groups"][key(group_uid)]
        ranges = {}
        if version > 1:
            storage = root["Groups"][key(folder.uid)]["Groups"][key(nested.uid)][
                "Groups"
            ][key(group_uid)]["Concatenated Data"] if nested_side == "unindexed" else (
                project["Groups"][key(group_uid)]["Concatenated Data"]
            )
            for field in storage["Index"]:
                rows = storage["Index"][field][()]
                values = storage["Data"][field] if field in storage["Data"] else storage[field]
                ranges[values.name.rsplit("/", 1)[-1]] = [
                    (UUID(row["Object ID"].decode().strip("{}")),
                     int(row["Start index"]), int(row["Size"]))
                    for row in rows
                ]
    before = hashlib.sha256(path.read_bytes()).digest()
    getitem = h5py.Dataset.__getitem__
    reads = []
    selected = None

    def guard(dataset, selection):
        metadata = dataset.name.endswith((
            "/Concatenated object IDs", "/Attributes", "/Attributes Jsons",
        ))
        if selected is None:
            assert metadata, dataset.name
        elif not metadata:
            if selected == point_uid:
                assert key(point_uid) in dataset.name, dataset.name
            else:
                wanted = set(holes) if selected == group_uid else {selected}
                if version > 1 and "/Index/" not in dataset.name:
                    start, stop, step = selection.indices(len(dataset))
                    assert step == 1
                    assert any(
                        owner in wanted and start >= left and stop <= left + size
                        for owner, left, size in ranges[dataset.name.rsplit("/", 1)[-1]]
                    ), (dataset.name, selection)
                elif version == 1:
                    assert any(key(uid) in dataset.name for uid in wanted) or (
                        channel_owners.get(dataset.parent.attrs.get("ID", "").strip("{}"))
                        in wanted
                    ), dataset.name
        reads.append(dataset.name)
        return getitem(dataset, selection)

    def no_direct(*args, **kwargs):
        pytest.fail("Unexpected unguarded read_direct")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guard)
    monkeypatch.setattr(h5py.Dataset, "read_direct", no_direct)
    entries = catalog_geoh5(path)
    expected = (
        [str(group_uid), *sorted(map(str, holes)), str(point_uid)]
        if nested_side == "rootless" else
        [str(point_uid)] if nested_side == "root" else
        [str(group_uid), *sorted(map(str, holes))]
    )
    assert [entry.uid for entry in entries] == expected
    for entry in entries:
        selected = UUID(entry.uid)
        block = read_geoh5_entities(path, selected)[0]
        assert block.user_dict["geoh5"]["source"]["uid"] == entry.uid
        assert block.user_dict["geoh5"]["source"]["parent_uid"] == entry.parent_uid
        assert block.user_dict["geoh5"]["source"]["entity_type"] == entry.entity_type
    assert hashlib.sha256(path.read_bytes()).digest() == before
    path.unlink()


def test_hierarchy_only_surface_with_channels_and_properties(tmp_path, monkeypatch):
    path = tmp_path / "surface.geoh5"
    with Workspace.create(path) as workspace:
        surface = Surface.create(
            workspace, name="Open pit area",
            vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            cells=np.array([[0, 1, 2]], dtype=np.uint32),
        )
        grade = surface.add_data({
            "grade": {"values": np.array([3.]), "association": "CELL"},
        })
        surface.add_data({
            "rock": {
                "values": np.array([1]), "association": "CELL",
                "type": "referenced", "value_map": {0: "Unknown", 1: "ore"},
            },
        })
        surface.create_property_group(name="Properties", properties=[grade.uid])
        surface.metadata = {"label": "pit"}
        surface.add_default_visual_parameters().colour = [10, 20, 30]
        other_uid = Points.create(workspace, vertices=[[9., 9., 9.]]).uid
        uid = surface.uid
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        handle = project["Objects"][key(uid)]
        for channel in handle["Data"]:
            del project["Data"][channel]
        del project["Objects"][key(uid)]
    before = hashlib.sha256(path.read_bytes()).digest()
    reads = []
    handles = []
    getitem = h5py.Dataset.__getitem__
    read_direct = h5py.Dataset.read_direct
    original_file = h5py.File.__init__
    original_workspace = Workspace.__init__
    loading = False

    def guarded(dataset, selection):
        assert key(other_uid) not in dataset.name
        if not loading:
            assert dataset.parent.attrs.get("Name") == "Visual Parameters", dataset.name
        reads.append(dataset.name)
        return getitem(dataset, selection)

    def guarded_direct(dataset, dest, source_sel=None, dest_sel=None):
        assert key(other_uid) not in dataset.name
        assert loading
        return read_direct(dataset, dest, source_sel, dest_sel)

    def tracked(file, *args, **kwargs):
        original_file(file, *args, **kwargs)
        handles.append(file)
        if file.filename == str(path):
            assert file.mode == "r"

    def no_source(workspace, h5file=None, **kwargs):
        assert h5file is None
        original_workspace(workspace, h5file, **kwargs)

    monkeypatch.setattr(Workspace, "__init__", no_source)
    monkeypatch.setattr(h5py.File, "__init__", tracked)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    monkeypatch.setattr(h5py.Dataset, "read_direct", guarded_direct)
    entries = catalog_geoh5(path)
    assert not any(name.endswith(("/Vertices", "/Cells")) for name in reads)
    entry = next(entry for entry in entries if entry.uid == str(uid))
    loading = True
    mesh = read_geoh5_entities(path, uid, referenced_labels=True)[0]
    assert mesh.user_dict["geoh5"]["source"]["uid"] == entry.uid
    assert mesh.user_dict["geoh5"]["display"]["colour"] == [10, 20, 30]
    assert mesh.n_points == 3 and mesh.n_cells == 1
    np.testing.assert_array_equal(mesh["grade"], [3.])
    np.testing.assert_array_equal(mesh["rock_names"], ["ore"])
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert handles and all(not file.id.valid for file in handles)
    path.unlink()
    assert mesh.copy(deep=True).n_cells == 1


def test_hierarchy_only_payload_failure_closes_handles(root_fixture, monkeypatch):
    path, _, first_uid, _, _, _ = root_fixture
    with h5py.File(path, "r+") as file:
        del file["GEOSCIENCE/Objects"][key(first_uid)]
    before = hashlib.sha256(path.read_bytes()).digest()
    _, _, handles, _ = instrument(monkeypatch, path)
    original = h5py.Dataset.__getitem__

    def fail(dataset, selection):
        if dataset.name.endswith("/Vertices"):
            raise RuntimeError("Injected hierarchy-only payload failure")
        return original(dataset, selection)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", fail)
    with pytest.raises(RuntimeError, match="Injected hierarchy-only"):
        read_geoh5_entities(path, first_uid)
    assert handles and all(not file.id.valid for file in handles)
    assert hashlib.sha256(path.read_bytes()).digest() == before
    path.unlink()


@pytest.mark.parametrize("layout", ["record", "collection"])
@pytest.mark.parametrize("version", [2.0, 2.1])
def test_missing_registered_drillhole_type(tmp_path, monkeypatch, layout, version):
    path = tmp_path / "missing-type.geoh5"
    with Workspace(path, version=version) as workspace:
        group = DrillholeGroup.create(workspace)
        holes = []
        for index in range(2):
            hole = Drillhole.create(
                workspace, parent=group, name=f"DH-{index}", collar=[float(index), 0., 100.],
                surveys=np.array([[0., 0., -90.], [10., 0., -90.]]),
            )
            hole.add_data({
                "grade": {"from-to": np.array([[0., 10.]]), "values": np.array([3. + index])},
            })
            holes.append(hole.uid)
        type_uid, group_uid = hole.entity_type.uid, group.uid
    with h5py.File(path, "r+") as file:
        project = file["GEOSCIENCE"]
        if layout == "record":
            del project["Types/Object types"][key(type_uid)]
        else:
            del project["Types/Object types"]
        storage = project["Groups"][key(group_uid)]["Concatenated Data"]
        ranges = {}
        for field in storage["Index"]:
            rows = storage["Index"][field][()]
            ranges[field] = [
                (int(row["Start index"]), int(row["Size"]))
                for row in rows if row["Object ID"].decode().strip("{}") == str(holes[1])
            ]
    before = hashlib.sha256(path.read_bytes()).digest()
    getitem = h5py.Dataset.__getitem__
    loading = False

    def guarded(dataset, selection):
        metadata = ("/Concatenated object IDs", "/Attributes", "/Attributes Jsons")
        if not dataset.name.endswith(metadata):
            assert loading, dataset.name
            if "/Index/" not in dataset.name:
                left, stop, step = selection.indices(len(dataset))
                assert step == 1
                assert any(
                    left >= start and stop <= start + size
                    for start, size in ranges[dataset.name.rsplit("/", 1)[-1]]
                ), (dataset.name, selection)
        return getitem(dataset, selection)

    def no_direct(*args, **kwargs):
        pytest.fail("Unexpected unguarded read_direct")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    monkeypatch.setattr(h5py.Dataset, "read_direct", no_direct)
    with pytest.warns(UserWarning, match="using registered native type 'Drillhole'"):
        entries = catalog_geoh5(path)
    assert {entry.uid for entry in entries} == {str(group_uid), *map(str, holes)}
    assert all(entry.conversion_supported for entry in entries)
    loading = True
    with pytest.warns(UserWarning, match="using registered native type 'Drillhole'"):
        mesh = read_geoh5_entities(path, holes[1])[0]
    np.testing.assert_array_equal(mesh["intervals"][0]["grade"], [4.])
    assert mesh.user_dict["geoh5"]["source"]["entity_type"] == "ConcatenatedDrillhole"
    assert hashlib.sha256(path.read_bytes()).digest() == before
    path.unlink()
    assert mesh["trace"].copy(deep=True).n_points > 0


def test_missing_unknown_concatenated_type_is_unsupported(tmp_path):
    import json

    path = tmp_path / "unknown-type.geoh5"
    with Workspace.create(path) as workspace:
        group = DrillholeGroup.create(workspace)
        hole = Drillhole.create(workspace, parent=group, collar=[0., 0., 0.])
        hole_uid, group_uid = hole.uid, group.uid
    unknown = uuid4()
    with h5py.File(path, "r+") as file:
        dataset = file[f"GEOSCIENCE/Groups/{key(group_uid)}/Concatenated Data/Attributes Jsons"]
        record = json.loads(dataset[0])
        record["Object Type ID"] = key(unknown)
        dataset[0] = json.dumps(record)
    with pytest.warns(UserWarning, match="unknown type ID as unsupported"):
        entries = catalog_geoh5(path)
    entry = next(entry for entry in entries if entry.uid == str(hole_uid))
    assert not entry.conversion_supported
    assert entry.entity_type == str(unknown)
    with (
        pytest.warns(UserWarning, match="unknown type ID as unsupported"),
        pytest.raises(ValueError, match="No converter"),
    ):
        read_geoh5_entities(path, hole_uid)


@pytest.mark.parametrize("version", [1.0, 2.0, 2.1])
def test_hierarchy_matches_geoh5py_workspace_tree(tmp_path, version):
    """geoh5py's eager Workspace tree is the reference for identity and parentage."""
    path = tmp_path / "parity.geoh5"
    with Workspace(path, version=version) as ws:
        outer = ContainerGroup.create(ws, name="Outer")
        inner = ContainerGroup.create(ws, name="Inner/Nested", parent=outer)
        points = Points.create(ws, name="pts", vertices=np.zeros((2, 3)), parent=inner)
        points.add_data({"v": {"values": np.ones(2)}})
        Octree.create(ws, name="mesh", parent=outer)
        holes = DrillholeGroup.create(ws, name="Holes", parent=inner)
        for value in (2, 1):
            Drillhole.create(
                ws, parent=holes, uid=UUID(int=value), name=f"DH/{value}",
                collar=[0.0, 0.0, 0.0],
                surveys=np.array([[0.0, 0.0, -90.0], [10.0, 0.0, -90.0]]),
            )

    with Workspace(path, mode="r") as ws:
        expected = {}
        pending = [ws.root]
        while pending:
            entity = pending.pop()
            for child in entity.children:
                if isinstance(child, (Group, ObjectBase)):
                    expected[str(child.uid)] = (
                        child.name, type(child).__name__, str(entity.uid),
                        isinstance(child, ObjectBase),
                    )
                    pending.append(child)
        root_uid = str(ws.root.uid)
    assert len(expected) == 7

    with h5py.File(path, "r") as source:
        snapshot = snapshot_hierarchy(*read_hierarchy(project_group(source)))
    assert snapshot.root_uid == root_uid
    actual = {
        node.uid: (node.name, node.entity_type, node.parent_uid, node.is_object)
        for node in snapshot.nodes if not node.is_root
    }
    assert actual == expected


@pytest.mark.parametrize("version", [1.0, 2.0, 2.1])
def test_workspace_hierarchy_records_kind_and_display_state(tmp_path, version):
    path = tmp_path / "display.geoh5"
    with Workspace(path, version=version) as ws:
        root_uid = str(ws.root.uid)
        folder = ContainerGroup.create(ws, name="Folder")
        folder.visible = False
        points = Points.create(ws, name="pts", vertices=np.zeros((1, 3)), parent=folder)
        points.add_default_visual_parameters().colour = [10, 20, 30]
        plain = Points.create(ws, name="plain", vertices=np.zeros((1, 3)))
        plain.visible = False
        holes = DrillholeGroup.create(ws, name="Holes")
        hole = Drillhole.create(
            ws, parent=holes, name="DH/1", collar=[0.0, 0.0, 0.0],
            surveys=np.array([[0.0, 0.0, -90.0], [10.0, 0.0, -90.0]]),
        )
        if version > 1:
            hole.add_default_visual_parameters().values = np.array(
                ["<IParameterList><Colour>4278850590</Colour></IParameterList>"]
            )
        uids = {e.name: str(e.uid) for e in (folder, points, plain, holes, hole)}

    hierarchy = read_workspace_hierarchy(path)
    node = {name: hierarchy.node(value) for name, value in uids.items()}
    root = hierarchy.node(root_uid)
    assert (root.kind, root.visible, root.colour) == ("root", True, None)
    assert (node["Folder"].kind, node["Folder"].visible) == ("group", False)
    assert node["Folder"].colour is None and not node["Folder"].concatenated
    assert (node["pts"].kind, node["pts"].visible, node["pts"].colour) == (
        "object", True, (10, 20, 30),
    )
    assert not hierarchy.effectively_visible(uids["pts"])
    assert (node["plain"].visible, node["plain"].colour) == (False, None)
    assert node["Holes"].kind == "group" and node["Holes"].colour is None
    assert node["DH/1"].kind == "object"
    assert node["DH/1"].concatenated is (version > 1)
    assert node["DH/1"].colour == ((10, 20, 30) if version > 1 else None)
    assert hierarchy.effectively_visible(uids["DH/1"])

    with h5py.File(path, "r") as source:
        bare = snapshot_hierarchy(*read_hierarchy(project_group(source)))
    assert bare.node(uids["pts"]).colour is None
    assert bare.node(uids["Folder"]).visible is False


def test_workspace_hierarchy_wraps_malformed_group_visibility(tmp_path):
    path = tmp_path / "bad-visible.geoh5"
    with Workspace(path) as ws:
        folder_uid = ContainerGroup.create(ws, name="Folder").uid
    with h5py.File(path, "r+") as file:
        file["GEOSCIENCE/Groups"][key(folder_uid)].attrs["Visible"] = "yes"
    with pytest.raises(ValueError, match=r"Cannot read hierarchy.*Visible"):
        read_workspace_hierarchy(path)
