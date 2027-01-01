# User guide

This guide covers common workflows. See the [conversion reference](conversion-reference.md)
for exact behavior, supported types, metadata, and limitations.

## Choose how to read

| Goal | API | Result |
| --- | --- | --- |
| Convert a workspace for visualization | `read_geoh5(path)` | PyVista `MultiBlock` |
| Find object names and IDs without loading geometry | `catalog_geoh5(path)` | List of detached metadata records |
| Convert selected objects or branches | `read_geoh5_entities(path, uids)` | PyVista `MultiBlock` |
| Inspect the native hierarchy, including organizational groups | `read_workspace_hierarchy(path)` | Detached hierarchy snapshot |
| Convert an open geoh5py object | `geoh5wrap(entity)` | PyVista dataset or `MultiBlock` |

`read_geoh5` defaults to including hidden objects. Pass
`load_only_visible=True` to filter by the stored entity visibility checkbox.
The selective reader is experimental; it reads selected payloads, but still
scans hierarchy metadata and does not guarantee bounded memory use.
See the [catalog](conversion-reference.md#lightweight-entity-catalog),
[selective reader](conversion-reference.md#experimental-selective-reader),
and [hierarchy](conversion-reference.md#native-hierarchy-foundation) reference
sections for selection, ordering, visibility, and error behavior.

### Find and load an object

```python
from geoh5vista import catalog_geoh5, read_geoh5_entities

path = "project.geoh5"
for entry in catalog_geoh5(path):
    print(entry.uid, entry.name, entry.entity_type, entry.conversion_supported)

# Replace with a UID from the catalog. Names need not be unique.
blocks = read_geoh5_entities(path, "00000000-0000-0000-0000-000000000000")
mesh = blocks[0]
```

The catalog is metadata-only and does not load PyVista/VTK; the selective
reader loads the selected payloads and converts them. Missing or unsupported
explicit selections raise errors.

## Drillholes

Drillholes are nested `MultiBlock`s by default: each hole has `collar`, `trace`,
`intervals`, and `points` components. Sampling tables remain separate so that
their observations retain their original associations.

```python
import geoh5vista
import pyvista as pv
from geoh5vista.io.drillhole_vtm import save_drillholes, read_drillholes

project = geoh5vista.read_geoh5("project.geoh5")
holes = project["Drillholes"]  # Replace with the group name in your file.
hole = holes["DH-001"]         # Replace with a hole name in that group.

plotter = pv.Plotter()
plotter.add_mesh(hole["trace"], color="black")
plotter.add_mesh(hole["collar"], color="red", point_size=10)
plotter.show()

save_drillholes(holes, "drillholes.vtm")
restored = read_drillholes("drillholes.vtm")
```

Use the VTM helpers rather than ordinary `MultiBlock.save` to retain nested
container metadata. For a common-line visualization, pass
`drillhole_representation="merged"` to `read_geoh5`. See the
[drillhole reference](conversion-reference.md#drillhole-representation) for
sampling, validity arrays, merged-view restrictions, and export limitations.

## Write datasets

`write_geoh5` accepts a supported PyVista dataset, a list of datasets, or a
`MultiBlock`. It creates a workspace if the path does not exist; otherwise it
adds objects to the existing workspace.

```python
import pyvista as pv
import geoh5vista

mesh = pv.PointSet([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
geoh5vista.write_geoh5(mesh, "points.geoh5", entity_name="Samples")
```

New geometry and data are gzip-compressed at level 2. Pass `compression=`
(0 to 9) to change this: 0 writes fastest without compression, and higher levels
write more slowly and can give smaller files.

Coordinate values are preserved at their input precision. Mixed-cell datasets
are rejected by default to avoid silently dropping cells. To explicitly export
only cells matching the first cell's type, pass `mixed_cell_policy="first"`.
See
[writing and coordinate precision](conversion-reference.md#writing-and-coordinate-precision)
and the [supported-entity table](conversion-reference.md#current-status-of-supported-geoh5-entities)
before exporting.

## Examples

The repository's [examples](https://github.com/derek-kinakin/geoh5vista/tree/main/examples)
are runnable scripts that create their own small workspaces, so they need no
external files:

- `write_and_select.py` writes PyVista datasets, catalogs the workspace, and
  loads one object by UID.
- `explore_hierarchy.py` prints the native hierarchy and filters a read by
  visibility.
- `drillholes.py` converts drillholes to nested blocks and saves them as VTM;
  pass `--plot` to view them.
