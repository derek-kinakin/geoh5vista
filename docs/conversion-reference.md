# Conversion reference

This is the detailed behavioral reference for geoh5vista. For introductory
workflows, see the [user guide](user-guide.md); for architecture and
contribution guidance, see the [developer guide](developer-guide.md).

- [Supported entities and geometry](#current-status-of-supported-geoh5-entities)
- [Multi-component arrays](#multi-component-arrays)
- [Entity metadata](#geoh5-entity-metadata-support)
- [Catalog](#lightweight-entity-catalog)
- [Selective reader](#experimental-selective-reader)
- [Drillholes](#drillhole-representation)
- [Writing and coordinate precision](#writing-and-coordinate-precision)
- [Native hierarchy](#native-hierarchy-foundation)

Native Hierarchy Foundation
-------------------

Native hierarchy discovery remains the single authority for source membership
and immediate parentage. It retains root-alias handling, rootless forests,
UID-sorted depth-first ordering, concatenated objects, and rejection of cycles
or conflicting parents.

`geoh5vista.io.hierarchy.read_hierarchy(project)` returns internal,
handle-backed discovery records while an HDF5 file is open.
`snapshot_hierarchy(version, nodes, colours=None)` creates an immutable
`WorkspaceHierarchy` of detached `HierarchyEntity` records. The snapshot
supplies `by_uid`, `root_uid`, `top_level_uids`, `node(uid)`, `children(uid)`,
`descendants(uid, include_self=False)`, `select(uids)` for deduplicated branch
expansion in discovery order, and `effectively_visible(uid)`, which is true
only when the entity and every ancestor (including the root) are visible.
Organizational groups and unsupported objects are retained.

Each `HierarchyEntity` records:

| Field | Meaning |
| --- | --- |
| `uid`, `name`, `parent_uid` | Canonical identity, display name, immediate native parent |
| `kind` | `"root"`, `"group"`, or `"object"` (`is_root`/`is_object` are derived) |
| `entity_type` | geoh5py class label, or the native type UID when unknown |
| `concatenated` | Object stored inside a concatenator (drillhole) group |
| `visible` | The entity's own stored checkbox; missing means `True` |
| `colour` | Object Visual Parameters RGB, or `None` (always `None` for groups/root) |
| `conversion_supported` | A geoh5vista converter is registered for the type |

Attached data channels and property groups are deliberately not part of the
hierarchy; they are discovered when entities are read and converted.

For GUI tree views, the public `read_workspace_hierarchy(path)` returns this
snapshot with colours, opening the file read-only. It reads only hierarchy
links, entity/type attributes, concatenated attribute JSON, and Visual
Parameters XML; geometry and values are never read, and VTK is not imported.

```python
from geoh5vista import read_workspace_hierarchy

tree = read_workspace_hierarchy("project.geoh5")
for uid in tree.top_level_uids:
    for node in tree.descendants(uid, include_self=True):
        print(node.kind, node.name, node.visible, tree.effectively_visible(node.uid))
```

Malformed `Visible` attributes raise `ValueError` for every node, including
organizational groups and the root.

Discovery delegates to geoh5py wherever it can stay metadata-only: type records
come from `H5Reader.fetch_type_attributes`/`fetch_type` (using geoh5py's `uid`
and `name` keys), indexed concatenated attributes from
`H5Reader.fetch_concatenated_attributes`, and class labels from
`TYPE_UID_TO_CLASS` with geoh5py's Concatenator naming rules. Child links are
still walked directly because `H5Reader.fetch_children`/`fetch_uuids` only
resolve flat-index entries (missing hierarchy-only entities), and opening a
geoh5py `Workspace` eagerly loads geometry arrays. Tests check that identity,
names, class labels, and parentage match geoh5py's `Workspace` tree.

Full-workspace reading uses detached snapshots for membership and parent
provenance. Selective reading uses the same model for descendant selection and
ordering, keeping source handles private to loading. This is a foundation for
future hierarchy-aware development, not a new nested-file-reading API.
`catalog_geoh5()` is a filtered projection of the same snapshot (objects and
convertible groups) with unchanged output, and readers retain
their existing MultiBlock layouts. Native hierarchy and visualization nesting
are separate: drillhole collar, trace, and sampling-table components are
generated representations, not additional native hierarchy entities.

Current Status of Supported Geoh5 Entities
-------------------

This table provides the list of supported entities. Read from and write
to Geoh5 support is the goal for each entity.

`read_geoh5` opens existing workspaces with `mode="r"` by default. It also
accepts `mode="r+"`; file-creating and truncating modes are rejected.

| Geoh5 Entity | PyVista Object             | Read from Geoh5 | Write to Geoh5 | Notes                                                         |
| -------------|----------------------------|-----------------|----------------|---------------------------------------------------------------|
| Workspace    | MultiBlock                 | Yes             | Yes            | A multiblock containing several object can be written to Geoh5|
| Points       | PointSet                   | Yes             | Yes            |                                                               |
| Curve        | PolyData                   | Yes             | Yes            |                                                               |
| Surface      | PolyData                   | Yes             | Yes            |                                                               |
| 2D Grid      | ImageData                  | Yes             | Yes            | Cell grid with point dimensions (nU + 1) x (nV + 1) x 1 |
| Block model  | ImageData / StructuredGrid | Yes             | Yes            | ImageData for uniform spacing within each axis; StructuredGrid for variable spacing |
| Drillholes   | Nested MultiBlock          | Yes             | No             | Independent collars, traces, and sampling tables; optional merged PolyData view |
| Slicer       | PolyData                   | Yes             | No             | Plane position and normal in object metadata                 |
| Label        | PolyData                   | Yes             | No             | Line from label position to target position; label text in `user_dict["geoh5"]["label"]` |

Converted workspace blocks have unique keys even when source names collide.
The original entity name and UID remain in the block's `user_dict["geoh5"]`
display and source metadata.

Slicer planes are generated locally using PyVista's plane precision and then
translated in float64 to preserve the stored position. Their position and
normal must contain three finite values, and the normal must be nonzero.

Points export rejects VTK cell arrays, including data on vertex or polyvertex
cells: Points has no cell topology with which to preserve those observations.
When mapping cell values to points is intended, explicitly apply
`cell_data_to_point_data()` before export and verify the resulting values.
Existing Points files containing cell-associated numeric, Boolean, colour or
referenced observations raise a descriptive error on import.

Curve imports add a cell array named `Line Index` for connected components.
If a native channel already uses that name (ignoring case), the generated
array receives a unique `Line Index [derived]` name instead. Its name and
content fingerprint are recorded in `user_dict["geoh5"]["curve"]`. Curve
export omits it only when that metadata survives and the array is unchanged;
edited arrays and arrays without provenance are written as ordinary data.
Filters that alter the array or discard metadata can therefore cause it to be
exported. Native `Line Index` channels remain separate and are preserved.

Grid2D imports represent native cells, not point samples: ImageData has
`(u_count + 1, v_count + 1, 1)` points and `u_count * v_count` cells, with
native numeric/referenced values in `cell_data` in U-fastest order. The first
point is the native origin; cell centers match geoh5py centroids, including
rotation, dip, vertical orientation, and signed cell sizes. VTK spacing is
positive; signed sizes are represented in the direction matrix.

This replaces the previous `(u_count, v_count, 1)` point-sampled output.
Consumers should use `mesh.cell_data[name]` for native values. For a point-sampled
view at the native centroids, use `mesh.cells_to_points()` explicitly.

Grid2D export accepts only 2D U/V ImageData with orthonormal directions and a
horizontal U axis. V may be dipped or vertical; nonzero image extent offsets
are incorporated into the exported origin. Equivalent rotation/dip
representations may differ after a round trip, while geometry and cell order
are preserved. Point arrays are rejected rather than silently written with an
invalid association; use `point_data_to_cell_data()` when averaging corner
samples is intended. Existing Grid2D files with vertex-associated numeric,
Boolean, colour or referenced channels are rejected on import rather than
assuming a mapping to cell corners. Legacy point-sampled grids require explicit migration:
place samples at the correct native cell centers before calling
`points_to_cells()`. Reinterpreting old origin-aligned samples as centers
without that shift would move the cells by half a cell.

Block models with uniform spacing within each axis are read as `ImageData`;
U, V, and Z spacing may differ from each other. Models with variable spacing
within any axis are read as `StructuredGrid` with explicit, rotated point
coordinates. Use `blockmodel_to_vtk` to select the representation
automatically, or `blockmodel_grid_geom_to_image_vtk` /
`blockmodel_grid_geom_to_structured_vtk` for geometry only.

StructuredGrid block models support common dataset attributes and filters such
as `cell_data`, `user_dict`, `bounds`, slicing, clipping, thresholding,
contouring, cell centres, and structured subsets. ImageData-only attributes and
filters, such as `spacing`, `origin`, `direction_matrix`, image smoothing,
FFT, and morphology, are not available. For positive cell volumes, descending
delimiter axes are reversed in StructuredGrid index order; cell data are
reordered to remain spatially aligned.

Block-model imports preserve rotation, nonzero delimiter offsets, and
descending-axis cell-data alignment. ImageData uses the transformed first
delimiter corner as its origin, positive spacing, and signed axis directions.
The geometry helper applies no rotation when `rotation_matrix=None`;
`blockmodel_to_vtk` applies the model's rotation automatically.

Block-model exports preserve horizontal rotation, signed axis directions, and
cell-data alignment. Tilted, sheared, or scaled direction matrices are rejected.
Point arrays are rejected instead of silently discarded; use
`point_data_to_cell_data()` when averaging corner samples is intended.
For low-level array transfer, use `add_grid_data_to_geoh5()` with BlockModel;
`add_data_to_geoh5()` rejects BlockModel to avoid writing in the wrong cell order.
The dedicated writer requires matching ImageData or StructuredGrid geometry,
reorders reversed axes to the target's native order, and rejects mismatches
before adding channels.
Export normalizes delimiters to start at zero and moves their offset into the
model origin. A reversed U axis is represented by an equivalent rotation and
signed V spacing, so geometry and data are preserved, but the original origin,
delimiter offsets, and rotation representation may differ after a round trip.

StructuredGrid exports infer rotation and delimiters from the current point
coordinates. Points must form an orthogonal rectilinear lattice with horizontal
U/V axes and a vertical Z axis; tilted, sheared, warped, or degenerate grids are
rejected. The validation tolerance accounts for coordinate rounding and local
grid size rather than scaling geometric error with the coordinate origin. The
first grid node becomes the model origin. Coordinates within the tolerance are
represented by the inferred lattice, so small deviations may be normalized.
Array transfer into a newly inferred model accepts that same rounding; adding
arrays to an existing model requires a closer geometric match.

An explicit `entity_name` passed to `write_geoh5`, or `name` passed to an
entity exporter, takes precedence over a name in imported display metadata.
geoh5py may adjust it to avoid a sibling-name conflict.
Writes are not transactional: if one dataset fails, earlier datasets in the
same call may already have been added to the workspace.

Multi-component arrays
-------------------

geoh5 data stores one value per vertex or cell, so multi-component VTK point
and cell arrays are split on export. Three-component arrays such as `Normals`
become `<name>_x`, `<name>_y` and `<name>_z`; other widths use `<name>_0`,
`<name>_1`, and so on. Unsigned 8-bit RGB/RGBA arrays are written as native
geoh5 colour data on entities that support it (Points, Curve, Grid2D,
BlockModel); on Surfaces they are split into components like other arrays.
Native colour channels import as four-component `uint8` RGBA arrays; an
exported RGB array acquires an opaque alpha component. Split components are
not recombined on import.
Native Boolean channels on ordinary objects now import as Boolean point or
cell arrays, without a redundant `<name>_names` label array. Boolean VTK arrays
are exported as integer channels containing 0 and 1, not native BooleanData,
so native Boolean type is not preserved for point or cell arrays.
Vertex and cell observations are not omitted merely because their names match
bookkeeping fields such as `Azimuth` or `Dip`. Object-associated channels with
bookkeeping names remain excluded. Native text channels on ordinary objects
are not supported for round trips.

On Points, Curve, Surface, Grid2D and BlockModel objects, numeric, Boolean,
colour and referenced `OBJECT` channels are field arrays, regardless of their
length. Their names, primitive types and
referenced value maps are recorded in `user_dict["geoh5"]["object_arrays"]`;
export restores the object association and primitive type. Other field arrays
are not exported as observations. Missing or invalid marked arrays are rejected
on export. VTK XML persistence retains the arrays and metadata; external filters
may discard field data or metadata, so check both before exporting filtered data.
If both are discarded, the original channels cannot be recovered.

Complex point and cell arrays are rejected on export: geoh5py's float
conversion would discard their imaginary components. Split them explicitly
into real and imaginary arrays before writing if both components are needed.
Complex values in marked object field arrays are also rejected.

Ordinary integer arrays must fit the signed 32-bit range; wider signed or
unsigned inputs outside that range raise `ValueError` rather than wrapping.
The minimum signed 32-bit value is the native integer no-data sentinel.
Referenced arrays with preserved value-map metadata use their separate unsigned
32-bit code range.

For Points, Curve, Surface, Grid2D, BlockModel and drillholes, the full and
selective readers preserve native float64 observation channels. Drillhole
sampling depths and interval bounds are preserved as well. Direct converters
also preserve uncached float64 values, but respect an existing geoh5py value
cache, which may already have been rounded or edited.

geoh5py 0.14 converts floating-point observation channels to float32 when
writing, so ordinary finite values are rounded to float32 precision. Export
rejects finite values that would overflow to infinity, underflow to zero, or
round to the float no-data sentinel (which reads back as NaN). NaN, infinity,
zero and representable subnormal values are accepted. This limitation applies
to data channels, not the float64 geometry described below.

Referenced arrays on Points, Curve, Surface, Grid2D and BlockModel import as
numeric codes by default. Native `VERTEX` and `CELL` associations are mapped
explicitly to `point_data` and `cell_data` respectively. Their complete main
value map, including unused keys, is stored in
`mesh.user_dict["geoh5"]["arrays"][name]` with `uid`, `name`, `association`
(`"VERTEX"` or `"CELL"`), `vtk_association` (`"point"` or `"cell"`), and
`primitive_type` (`"REFERENCED"`).
The `value_map` dictionary uses decimal string keys and Unicode text values.
The map does not preserve unrelated type metadata, colour maps or auxiliary
maps. Codes absent from the map remain unchanged.

**Migration:** these objects no longer create `<name>_names` by default. Pass
`referenced_labels=True` to `read_geoh5`, `read_geoh5_entities`, `geoh5wrap`,
`entities_to_vtk`, or the direct object converter to create them. The generated array
name is recorded as `labels_array` in the same entry; unmapped codes are
displayed as their decimal text. VTK string arrays reject non-ASCII labels, so
requesting labels for cells with such values raises an error; Unicode remains
available in the metadata map. For ordinary objects, colliding source and
generated array names are disambiguated using the source UID; the actual VTK
name is the metadata key, while `name` retains the source name. Block models
reject a generated label-name collision rather than overwriting it. Drillhole
handling is unchanged. geoh5py may itself normalize duplicate on-disk channel
names during loading; metadata records the names exposed by geoh5py.

For plotting or filtering, use the numeric array and consult `value_map`
for category names, for example `mesh.threshold([3, 3], scalars="rock")`
to select code 3. Check `user_dict` after PyVista filters: some filters may
discard field data and therefore the map. VTK XML save/reload retains it when
field data is preserved. Interpolating point codes can create invalid categorical
values even if the metadata survives; use categorical-safe filters.

On export, referenced entries reconstruct a single native channel
from current integer codes and the stored main map. Explicitly recorded label
arrays are derived and must agree with the codes; conflicting, missing or
malformed metadata/labels raise an error. If codes are edited with labels
present, update the labels too (or remove both the label array and its
`labels_array` metadata entry). Relationships are never inferred from suffixes.
Without referenced metadata, export retains its existing behavior: numeric and
text arrays are written as independent channels. Text arrays become referenced
channels with an `Unknown` entry at code 0. Labels within each component must
be unique ignoring case and must not differ only by case from `Unknown`;
otherwise export raises `ValueError` rather than silently changing labels.
The public `create_value_map` helper applies this rule to its single combined
map. Export rejects duplicate channel names within the same association,
including split components, rather than silently renaming channels. When
ordinary point and cell arrays share a name, geoh5py renames the cell channel;
this existing behavior also applies to split components. Ordinary channel names
that differ only by case remain distinct; collisions involving referenced
output names are checked ignoring case. The direct data-transfer helpers also
reject names already present on their target entity. Batch writes preflight
channel names and referenced metadata before opening the workspace but are
not transactional: other errors can occur after earlier objects are written.

Geoh5 Entity Metadata Support
-------------------

`add_entity_metadata` stores metadata in `ob.user_dict["geoh5"]` using
schema version 1. The `source` dictionary contains the original UID, entity
class (`entity_type`), and parent UID. The `display` dictionary contains
`name`, `colour` (RGB integers), and `visible` (a boolean).
Visibility is the entity's own stored `Visible` attribute (the object-tree
checkbox), not effective rendered visibility. It is authoritative even when
every record in a per-view `Visible` dataset disagrees. Parent visibility is
not combined with the child's state. A missing attribute defaults to `True`,
with or without view records, matching the geoh5 format/geoh5py entity default.
Scalar Boolean/integer values are normalized (0 = hidden, nonzero = visible);
malformed stored values raise a contextual `ValueError`, not the missing-value
default. Concatenated entities use their entity-level attribute records.

The same policy applies to cataloging, direct conversion, selected entities
converted from an open workspace, and `load_only_visible` filtering. Existing
drillhole nesting is preserved: excluding a hidden drillhole group still
excludes that group from filtered file reading, even if a child's own state
is visible. Visibility resolution never rewrites source attributes or view
records. Use the `visible` field of catalog or hierarchy records, or
`user_dict["geoh5"]["display"]["visible"]` on converted datasets. The former
`geoh5vista.utilities.normalize_visibility` (removed in 0.16) used lenient
legacy rules that could disagree with the stored entity checkbox.

`geoh5vista.converters.metadata.restore_entity_metadata(entity, mesh, name=None)` restores
the display fields onto an already-created geoh5 entity. An explicit `name`
overrides the stored name. Missing metadata or display fields leave the
entity unchanged for those fields; invalid recognized values or unsupported
schema versions raise `TypeError` before display changes are applied.
Colour restoration creates Visual Parameters if needed and otherwise
updates the existing child's colour without replacing its other settings.
Source identity, parent relationships, and entity class are not restored.
The supported Points, Curve, Surface, Grid2D, and BlockModel exporters call
this helper.

Lightweight Entity Catalog
-------------------

`catalog_geoh5(path)` is a metadata-only alternative to `read_geoh5()`.
It opens an existing file read-only, closes it before returning, and returns
a `list[EntityMetadata]` of frozen, slotted dataclass records. It does not
construct geoh5py entities or import PyVista/VTK. Existing conversion functions
remain available through the same public imports.

```python
from geoh5vista import catalog_geoh5

catalog = catalog_geoh5("project.geoh5")
for entry in catalog:
    print(entry.uid, entry.name, entry.entity_type, entry.conversion_supported)
```

| Field | Meaning |
|-------|---------|
| `uid` | Canonical UUID string, consistent with converted source metadata |
| `name` | Native display name; duplicate names are preserved |
| `entity_type` | geoh5py class label for known types, including concatenated variants; stored type name for unknown types |
| `parent_uid` | Immediate native parent's UUID string, even when that parent is not cataloged |
| `visible` | Own stored entity checkbox; missing defaults to `True`, independent of views and parents |
| `colour` | Immutable RGB integer tuple, or `None` when unavailable |
| `conversion_supported` | Whether the native type is recognized and has a registered converter |
| `unsupported_reason` | Explanation for unsupported conversion, otherwise `None` |

Discovery follows the file's native `Root` hierarchy. It includes all reachable
object entities (including unsupported types and hidden objects) and
converter-supported groups such as drillhole groups. Each individual drillhole
is also listed once, with its group's UID as its parent. Ordinary organizational
groups, the workspace root, data channels, Visual Parameters children, property
groups, disconnected objects, and generated drillhole components are not entries.
Roots and organizational parents can therefore be absent from the returned list.
Ordering is deterministic depth-first traversal, with siblings sorted by canonical
UID, independent of names and converted MultiBlock ordering.

The reader accesses only hierarchy links, entity/type/display attributes,
concatenated object IDs and attribute JSON, and Visual Parameters XML (plus its
own index when concatenated). Both legacy and modern concatenated drillhole
metadata layouts are supported. Geometry, connectivity, surveys, observation
values, value maps, and computed bounds are not read. Point/cell counts are
intentionally omitted. Metadata size, especially concatenated attribute JSON
and display XML, still contributes to discovery time and memory.

Missing colours are `None`, rather than the black/white defaults used by existing
converters. Conversion support is derived from the same capability registry as
the reader; it does not validate geometry. Unknown type IDs remain discoverable
but unsupported, even if their stored type name matches a supported class.
Missing or unreadable files raise `OSError` (including `FileNotFoundError`);
malformed required hierarchy or metadata raises a contextual `ValueError`,
not an empty successful catalog. Owned handles close on success and failure.
There is no writable mode, persistent caching, or retained source handle.

`catalog_geoh5()`, `read_geoh5_entities()`, and `read_geoh5()` use the same
metadata-only native hierarchy discovery for entity membership. The full reader
still uses geoh5py to load and convert entities, but excludes entities outside
the resolved hierarchy. The [format specification](https://mirageoscience-geoh5py.readthedocs-hosted.com/en/v0.13.1/content/geoh5_format/workspace.html)
describes `/PROJECT/Root` as an optional hard-link alias to the indexed
workspace group.
Some files instead store distinct groups at `/PROJECT/Root` and
`/PROJECT/Groups/{root_uid}`, with different child links. Discovery uses the
indexed root's attributes and child links whenever that root exists. Alternate
`/Root` links can survive deletion in Geoscience Analyst; unioning them would
resurrect deleted entities and introduce stale parent relationships. This
supersedes the union policy introduced in 0.9.1: entities reachable only through
the alternate `/Root` are no longer included or selectable.

The two root representations must still have matching IDs and type IDs.
When only one root representation exists, it supplies the root attributes and
child links. When neither exists, indexed groups and objects are treated as a
forest: native child links determine parentage, and unparented indexed entities
are independent top-level entities. In this layout all flat-index entities are
considered, including entities that would be disconnected from a stored root.
All reachable
native child links must agree with their flat `Groups`/`Objects` index entries
when those entries exist. A reachable entity is not required to have a flat
index entry: hierarchy-only groups, objects, and data channels are supported.
Their actual linked handles supply geometry, channels, metadata and property
groups; indexed entities continue to use H5Reader. Concatenated storage is
likewise read through its resolved group handle.
Distinct non-root definitions for one UID, conflicting parents, mismatched IDs
or root types, and cycles raise contextual `ValueError`s. This API represents
a tree with a single immediate parent per entry; overlapping non-root parent
lists are not reconciled. With a stored root, unlinked objects in the flat
tables are not discovered. A rootless top-level entity has no source parent;
the temporary in-memory workspace root is not reported as its parent.
Depth-first ordering, UID-sorted siblings, concatenated drillhole enumeration,
and entity-level visibility are unchanged. Neither root normalization nor
hierarchy discovery reads geometry or modifies the source.

For concatenated objects whose `Object Type ID` is missing from
`Types/Object types`, discovery uses geoh5py's native type registry when the
exact UUID is recognized (including the built-in Drillhole UUID). A warning
explicitly reports the missing record and unavailable stored type metadata.
Selective drillhole loading uses the same registered identity and native type
defaults; it does not fabricate stored type settings. Unknown missing type IDs
remain cataloged as unsupported, with a warning. A present type record with a
conflicting ID remains an error. Missing data-type records are not inferred:
channel semantics and value maps require their stored definitions.

The catalog only discovers metadata; use `read_geoh5_entities()` for
selective conversion. Opening a geoh5py `Workspace` to resolve
catalog UIDs can itself read unrelated payload arrays; the catalog does not
promise payload-selective loading for subsequent operations.

Experimental Selective Reader
-------------------

`read_geoh5_entities(path, uids)` reads selected entities through geoh5py's
`H5Reader`, without opening the source as a geoh5py `Workspace`. This is a
prototype for ordinary objects, legacy drillholes, and concatenated drillholes
inside native `DrillholeGroup` containers.

```python
from geoh5vista import catalog_geoh5, read_geoh5_entities

catalog = catalog_geoh5("project.geoh5")
selected_uid = next(entry.uid for entry in catalog if entry.entity_type == "Points")
blocks = read_geoh5_entities("project.geoh5", selected_uid)
mesh = blocks[0]
```

`uids` accepts a UUID, a UUID string, or an iterable of either. The result is
always a detached PyVista `MultiBlock`, including for a single selection.
The source is opened read-only and closed before returning. Selected entities
are reconstructed with public creation APIs in an owned in-memory workspace,
then passed to the existing converters. No private-method overrides or new
global patches are used by this reader. Existing `read_geoh5()` is unchanged.

Object selection reads the object's mapped datasets and data channels, including
Visual Parameters and referenced-data type/value-map metadata. Required ancestor
identities and display attributes are reconstructed without reading ancestor or
sibling geometry. Property groups are reconstructed after their data channels.
The existing converters determine which channels appear in the output.

Selecting an organizational group includes supported descendant objects,
flattened into the result. Selecting a legacy or concatenated drillhole group
preserves its existing nested drillhole representation. Selecting an individual
hole does not read sibling holes. Root UID selection includes supported descendants.
Overlapping selections are deduplicated; output uses depth-first hierarchy
order with siblings sorted by UID, not request order. Hidden objects are included
and preserve their own stored visibility. Unsupported descendants are skipped,
but explicitly selecting an unsupported object raises `ValueError`.
Within a selected drillhole group, holes are also ordered by UID; direct or full
conversion follows geoh5py's group-child order instead. When names collide,
the generated block names can consequently differ. Use source UIDs to match
holes across these read paths rather than relying on block position or name.

For concatenated drillholes, H5Reader supplies attribute/type metadata. The
reader uses the shared indices to read only selected holes' payload slices,
compacts their offsets, and populates geoh5py's public concatenator caches.
It does not call `H5Reader.fetch_concatenated_values()`, which would read a whole
shared array. Both legacy `Attributes` JSON (geoh5 2.0) and `Attributes Jsons`
(geoh5 2.1) layouts are supported, including payloads directly under
`Concatenated Data` or in its `Data` subgroup.

Independent interval/depth tables, referenced value maps, string/Boolean
channels, Visual Parameters, source IDs, own visibility, and workspace distance
units are retained through the existing drillhole converters. Selecting a group
includes all its holes, while multiple hole UID selections read only those holes.
Missing indexed payloads produce warnings and are treated as absent by the
selective reader; missing surveys retain the converter's
vertical-default policy and provenance. Invalid slice bounds, duplicate indices,
overlapping selected or unrelated slices, and missing required records raise
errors. Compound survey dtypes retain their original field offsets and padding.

Limitations:

- Concatenated storage is supported only for drillholes in `DrillholeGroup`,
  not other concatenated entity/group types.
- The reader scans reachable hierarchy metadata, including concatenated object
  ID lists and attribute JSON, using the same discovery as the catalog.
  Selected concatenators' index arrays are read in full, but only selected
  payload slices are requested. It is payload-selective,
  not constant-time UID lookup. HDF5 chunk decompression may touch adjacent rows
  physically; selectivity refers to logical dataset selections.
- Reconstruction and in-memory workspace finalization add allocation/copying
  overhead. No bounded peak-memory or performance guarantee is established.
- Existing converter limitations still apply; conversion errors are propagated.

Missing/unreachable UIDs, malformed UUIDs, and empty selections raise errors;
there is no fallback to eager source-workspace opening. Owned handles close on
success and failure. `drillhole_representation` and `curve_tolerance` have the
same meaning as in `read_geoh5()`.

Drillhole Representation
-------------------

Drillhole imports now return nested `MultiBlock` objects instead of a single
merged `PolyData`. `geoh5wrap(hole)` or
`geoh5vista.converters.drillholes.drillhole_to_vtk(hole)` converts one hole;
`drillholes_to_vtk(group)` converts a group. Modern concatenated drillholes and
legacy drillholes are supported. Workspace loading includes each hole once,
inside its drillhole group, and applies `load_only_visible` to both groups and
individual holes.

Each hole has four named components:

| Component | Representation | Arrays |
|-----------|----------------|--------|
| `collar` | One-vertex PolyData | Scalar object-associated observations as point arrays; longer object arrays in field data |
| `trace` | Connected two-point line cells | Measured `depth` on points; segment `from` and `to` on cells |
| `intervals` | MultiBlock of sampling tables | One polyline cell per source interval, with observations, `from`, `to`, and `source_row` on cells |
| `points` | MultiBlock of sampling tables | Vertex cells at observation depths, with observations, `depth`, and `source_row` on points |

Arrays sharing a modern property group share a dataset; different sampling
tables remain independent. Legacy arrays retain their shared cell/depth
alignment. Gaps are not bridged in interval tables, overlapping intervals
remain separate cells, and repeated point depths remain separate observations.
Point observations are never interpolated onto the trace automatically.

Geometry is generated from collar and surveys through geoh5py desurveying;
a stored trace is not required and elevation differences are not used as
measured depth. Curved interval cells include intermediate vertices. The
default `curve_tolerance=0.01` bounds circular-arc chord error in workspace
distance units, with depth steps also limited to 5 units. This is an
approximation tolerance relative to geoh5py's desurveyed path, not a measure of
survey accuracy. Survey/desurvey boundaries are always included.

A missing or zero end-of-hole depth is treated as unspecified (geoh5py may
normalize missing depths to zero); the extent is then inferred from sampling
and survey depths. For persisted holes, the stored end-of-hole attribute is
used instead of geoh5py's loaded value, which can be replaced by the last
survey depth. Geometry uses the same stored or inferred extent, without
modifying the source entity. Without a positive extent the result is
collar-only, with an empty trace. Missing surveys use geoh5py's default vertical
direction with a warning when a path is generated. Negative/non-finite depths and sampling
beyond an explicit positive end of hole are rejected. Reversed and zero-length
intervals (`from >= to`) are omitted with a warning identifying the hole,
table, and zero-based source rows. Remaining arrays keep their original
`source_row` IDs; omitted row IDs and bounds are retained in the table's
`user_dict["geoh5"]["drillhole"]["omitted_intervals"]`. No bounds are guessed
or repaired, and the source workspace is unchanged.

The existing `user_dict["geoh5"]` source/display metadata is preserved per
hole and per leaf dataset. Additional `drillhole` metadata records component
roles, sampling-table identity, original surveys, survey/extent provenance,
hole attributes, workspace distance units, and the geometry tolerance.
The `arrays` dictionary records source array UIDs, names, types, associations,
and referenced-value maps. Numeric, Boolean, referenced, and text arrays are
preserved, with companion validity arrays named `<array>__valid` and referenced
labels named `<array>_names`. Boolean `False` is valid; native numeric/text
no-data values are distinguished using validity arrays. Duplicate names and
collisions with geometry-array names are disambiguated; metadata retains the
original names and UIDs.
Modern data without a resolvable sampling table are rejected rather than
silently omitted. Cached legacy arrays that are shorter than their extended
shared geometry are padded using geoh5py's native no-data conventions.
PyVista/VTK rejects non-ASCII string arrays; non-ASCII text values and
referenced labels therefore raise an explicit error rather than being
transliterated or discarded. JSON source/display metadata can retain Unicode.

```python
import pyvista as pv
import geoh5vista
from geoh5vista.io.drillhole_vtm import save_drillholes, read_drillholes

project = geoh5vista.read_geoh5("project.geoh5")
hole = project["Drillholes"]["DH-001"]
assays = hole["intervals"][0]

plotter = pv.Plotter()
plotter.add_mesh(hole["trace"], color="black")
plotter.add_mesh(assays, scalars="Au", preference="cell", line_width=5)
plotter.add_mesh(hole["collar"], color="red", point_size=10)
plotter.show()

save_drillholes(project["Drillholes"], "drillholes.vtm")
restored = read_drillholes("drillholes.vtm")
```

Use `save_drillholes` / `read_drillholes` for VTM persistence: ordinary
`MultiBlock.save` loses nested container metadata. These helpers pack metadata
into a root registry without modifying the input and restore it on loading.
They also support a containing workspace MultiBlock. Extra nested container
field arrays are rejected rather than silently discarded; leaf field arrays
are preserved, including Boolean dtypes that VTK otherwise stores as integers.

For a common-line visualization, use
`drillhole_to_vtk(hole, representation="merged")`,
`drillholes_to_vtk(group, representation="merged")`, or
`read_geoh5(path, drillhole_representation="merged")`. This view splits at all
sampling boundaries, maps interval values to line cells, and places point
values only at exact observation depths. Validity arrays distinguish gaps
from valid zero/False values, and point/cell `dh_uid` arrays retain hole
identity, even for coincident holes. Overlapping valid observations in one
array or incompatible array definitions across holes raise an error: use
the composite representation instead.
Fields sharing a sampling table reuse the same row mapping. Missing observations
do not overwrite valid overlapping observations; referenced labels follow the
same validity mask as their codes and remain empty where no valid value is mapped.

Composite export to geoh5 drillholes is not implemented and is explicitly
rejected. An explicit merged view may be exported as ordinary curves, not as
a faithful drillhole round trip.


Writing and coordinate precision
--------------------------------

Writing preserves the input coordinate values without reducing float64 points
to float32. Use float64 coordinates for UTM or mine-grid geometry that needs
sub-metre accuracy: at a northing of 5.5 million metres, float32 coordinates are
spaced 0.5 m apart. Writing float32 inputs cannot recover precision already lost.
Export reads metadata without adding or changing field data on the input dataset.
Mixed-cell datasets are rejected by default, before creating or modifying the
target workspace. Unsupported dataset and cell types are likewise rejected
during preflight. Pass `mixed_cell_policy="first"` to explicitly export only
cells matching the first cell's type; all other cell types and their cell data
are discarded.
Line and triangle `UnstructuredGrid` datasets are supported alongside
`PolyData`. Polyline cells are split into consecutive two-point Curve segments;
each segment receives its original cell's data. Polylines with fewer than two
points are rejected. Surface imports and exports require finite vertices,
in-range triangle indices, and at least one nonzero-area triangle; any
degenerate triangles accompanying valid triangles are retained.

Earlier versions could round PolyData coordinates to float32 during writing,
even though the resulting geoh5 vertices were stored as float64. Affected files
must be re-exported from the original full-precision geometry to recover accuracy.
