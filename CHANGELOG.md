# Release notes

## Unreleased

- Keep the corrected native parent UID when a mesh from a workspace without a
  stored `/Root` group is copied or saved.
- Raise `TypeError` before opening the destination when `geoh5` metadata is
  malformed or an item to write is not a PyVista dataset. Previously these
  failed with an unrelated `AttributeError`.
- `vtkwrap` now directs `MultiBlock` inputs to `write_geoh5`.
- `read_geoh5` no longer keeps a second copy of integer, Boolean, colour and
  referenced channels on Points, Curve, Surface and Grid2D objects.
- Merging a drillhole group in which every hole has only a collar now returns an
  empty mesh with the group's metadata instead of raising `KeyError`.
- Merging many drillholes is faster: holes are appended in one step instead of
  one at a time. Converted output is unchanged.
- Block-model export no longer compares a newly created model with the grid it
  was created from.
- Fix `import *` from `geoh5vista.io.readers` and `geoh5vista.converters.slicer`.
- Remove unreachable numeric cell-type keys from `VTKWRAPPERS`.
- Reject mixed-cell exports before writing by default; first-cell-type
  filtering now requires `mixed_cell_policy="first"`.
- Preflight unsupported dataset and cell types before opening the output
  workspace; validate exportable array values and supported point/cell
  associations before batch writes.
- Route file-writer status and fallback-name messages through Python logging
  instead of printing to stdout.
- Preserve Slicer plane positions at large coordinates and reject invalid
  positions or normals explicitly.
- Correct `vtkwrap`'s workspace contract: file paths are not supported;
  pass an open `Workspace` or use `write_geoh5` for paths.
- Use consistent StructuredGrid rounding tolerances when creating a
  BlockModel and transferring its arrays.
- Reject ambiguous Grid2D vertex channels on import and point arrays in
  low-level Grid2D writes.
- Reject BlockModel use of the generic array writer, which does not reorder
  VTK cell data; use the dedicated block-model array writer instead.
- Align reversed axes when adding arrays to an existing BlockModel and reject
  mismatched grid geometry before writing.
- Reject cell arrays when exporting Points instead of writing observations
  that cannot be read back as point data.
- Preserve numeric, Boolean, colour and referenced object-associated channels
  as field arrays with provenance on Points, Curve, Surface, Grid2D and
  BlockModel round trips.
- Reject complex observation arrays on export instead of discarding their
  imaginary components.
- Avoid adding empty PyVista metadata to leaf datasets when saving drillhole VTM
  composites, including when validation fails.
- Preserve native float64 drillhole observations and sampling coordinates on
  full, selective, and uncached direct reads.
- Preserve uncached native float64 observation precision on ordinary object
  and block-model reads while respecting cached geoh5py edits.
- Reject finite float-channel values that would become infinity, zero, or
  no-data during geoh5py conversion; document float32 observation precision.
- Reject same-association output name collisions and existing target channel
  names rather than silently renaming observations.
- Avoid accumulating generated Curve `Line Index` channels on repeated
  round trips while preserving source-authored and edited arrays.
- Reject case-insensitive text-label collisions on export instead of silently
  renaming categorical values, including collisions with `Unknown`.
- Reject invalid or wholly degenerate triangular surfaces before export, matching
  surface import validation.
- Preserve vertex- and cell-associated measurements named like survey or
  display bookkeeping, including `Azimuth` and `Dip`.
- Reject point-data arrays during block-model export instead of silently
  discarding them.
- Ensure generated MultiBlock names remain unique when they collide with
  existing entity names.
- Reject integer arrays outside the signed 32-bit geoh5 range instead of
  silently wrapping values during export.
- Preserve stored drillhole end-of-hole depths when geoh5py loads a shorter
  final survey; generate geometry using the correct extent.
- Preserve aligned survey dtypes and reject overlapping selected drillhole
  slices in selective reads.
- Validate StructuredGrid block-model geometry using local scale and coordinate
  precision, including small cells at large coordinate origins.
- Avoid adding empty PyVista metadata to input datasets during export.

- Fix Curve export of polylines and line UnstructuredGrids, preserving segment
  connectivity and repeating cell data across the generated segments.
- Fix triangular UnstructuredGrid export to Surface.
- Validate drillhole curve tolerance consistently in full and selective reads.

## 0.19.0 - 2026-12-30

- `read_geoh5` now accepts only `r` and `r+` modes; creating or truncating
  modes are rejected before opening the source. Previously `mode="w"` could
  overwrite the input workspace.
- Preserve vertex and cell associations when importing arrays on objects with
  equal numbers of points and cells; Curve `Line Index` is cell data.
- Honor explicit export names over imported display names for all supported
  writable entity types.
- Propagate errors raised inside a selected VTK-to-geoh5 converter instead of
  reporting its `KeyError` as an unsupported dataset type.
- Import native colour channels as RGBA arrays, preserving colours written by
  supported exporters. RGB inputs acquire an opaque alpha component.
- **Breaking:** Points, Curve, Surface, and Grid2D referenced data now loads
  numeric codes and the complete main value map without expanded text arrays.
  Pass `referenced_labels=True` to restore labels. Export reconstructs native
  referenced channels from the codes and map in `user_dict["geoh5"]`.

## 0.18.0 - 2026-12-29

- **Breaking:** block-model referenced data now loads numeric codes without
  expanded `<name>_names` arrays. Pass `referenced_labels=True` to restore
  labels. The complete main value map is retained in `user_dict["geoh5"]`
  and restored when exporting a block model.
- Block model reads use less memory. `read_geoh5` no longer keeps a second copy
  of each data array until the next garbage collection, and variable-spacing
  grids are built with fewer temporary arrays. In synthetic tests (4 million
  cells, four channels) peak memory growth fell from about 132 to 86 MiB for
  uniform models and from 416 to 181 MiB for variable-spacing models.

## 0.17.3 - 2026-12-29

- Faster conversion of text arrays to referenced data when writing geoh5 files.

## 0.17.2 - 2026-12-29

- Surface reads use less temporary memory: the geometry check now works in
  chunks and stops at the first triangle with non-zero area.

## 0.17.1 - 2026-12-29

- Faster drillhole conversion: interval tables are desurveyed in one call, and
  only the survey stations inside each interval are examined. Conversion was
  about 1.5 to 2.8 times faster in synthetic tests, with unchanged geometry.

## 0.17.0 - 2026-12-29

- Added `compression=` (gzip level 0 to 9) to `write_geoh5`, `vtkwrap` and the
  `vtk_to_*` converters.
- **Changed default:** written data now uses gzip level 2 instead of 5. Writing
  large objects was about 1.6 to 2 times faster in synthetic tests, with files
  up to about 10% larger. Pass `compression=5` for the previous behaviour.

## 0.16.2 - 2026-12-29

- `write_geoh5` now writes every block of a `MultiBlock`. Previously, blocks
  sharing a name wrote the first block repeatedly and omitted the others (nested
  blocks raised an error).
- Identical objects without a stored name now get distinct default names.
- Writing many objects is faster: blocks are no longer searched by name.

## 0.16.1 - 2026-12-29

- Reading workspaces with many objects or drillholes is faster: block names and
  concatenated drillhole visibility records are no longer searched linearly for
  every entity. Converted output is unchanged.

## 0.16.0 - 2026-12-24

- **Breaking:** removed the top-level modules deprecated in 0.15.0:
  `geoh5vista.blockmodel`, `catalog`, `constants`, `curve`, `data`,
  `drillholes`, `grid2d`, `hierarchy`, `label`, `points`, `selective`,
  `slicer`, `surface`, `utilities`, `visibility`, and `wrapper`. Import from
  the package root or the canonical `geoh5vista.io`/`geoh5vista.converters`
  modules; see the
  [migration table](docs/developer-guide.md#removed-module-paths).
- **Breaking:** removed `MODULE_DISPLAY_NAME`, `FUNCTION_DISPLAY_NAMES`, and
  `geoh5vista.utilities` helpers (`normalize_visibility`, `check_orientation`,
  `check_orthogonal`, `get_gh5_entity_colour`) without replacement.

## 0.15.0 - 2026-12-24

- Deprecated the top-level compatibility modules `geoh5vista.blockmodel`,
  `curve`, `data`, `drillholes`, `grid2d`, `label`, `points`, `slicer`,
  `surface`, `catalog`, `hierarchy`, `selective`, and `wrapper`. Importing them
  now emits a `DeprecationWarning`; they will be removed in 0.16. Import from
  the package root or the canonical `geoh5vista.io` and
  `geoh5vista.converters` modules instead; see the
  [migration table](docs/developer-guide.md#removed-module-paths).
  Behavior is otherwise unchanged.
- The deprecated modules' `__all__` now lists only their re-exported functions.
  `FUNCTION_DISPLAY_NAMES`, `MODULE_DISPLAY_NAME`, and `geoh5vista.hierarchy`'s
  private HDF5 helpers (`dataset`, `group`, `text`, `uid`) remain importable
  until removal but are no longer re-exported by `import *`.
- Deprecated `geoh5vista.utilities` (removal in 0.16), including
  `normalize_visibility`, which also warns on each call; results are unchanged.
  Use the stored `visible` field from `catalog_geoh5`/`read_workspace_hierarchy`
  records or converted datasets' `user_dict["geoh5"]["display"]["visible"]`
  instead; object colour is available the same way. `check_orientation` and
  `check_orthogonal` have no replacement.
- Deprecated `geoh5vista.visibility` and `geoh5vista.constants` (removal in
  0.16). Visibility resolution moved to private `geoh5vista.io` code;
  `CONVERTERS`/`SUPPORTED` live in `geoh5vista.converters.registry`. `DATASKIP`
  and the unused `GEOH5SKIP` remain importable until removal but are no longer
  re-exported.
- Deprecated every module's `MODULE_DISPLAY_NAME` and `FUNCTION_DISPLAY_NAMES`
  (removal in 0.16); accessing them now warns. geoh5vista does not use them.
- `geoh5vista.io.catalog` no longer lists `EntityMetadata` in `__all__`; import
  it from the package root or `geoh5vista.models`.
- Documented the supported public API in the developer guide and added
  runnable, tested examples that use synthetic data.

## 0.14.1 - 2026-12-19

- Preserve native Boolean channels as Boolean VTK arrays on import, including
  grid cell ordering; Boolean VTK arrays still export as integer channels.
- Correct orthogonality checks for negative dot products.
- Remove unused Slicer parsers and consolidate array helper logic while
  preserving existing public imports.

## 0.14.0 - 2026-12-19

- Raised the minimum geoh5py version to 0.14.0.
- Removed the global geoh5py reader patch for missing concatenated data arrays,
  which are now handled upstream. Full workspace reads no longer emit the
  patch's missing-array warning; selective reads still emit their own warning.
- Updated entity naming and selective drillhole reconstruction for geoh5py
  0.14, and export Boolean VTK arrays as integer 0/1 channels.

## 0.13.1 - 2026-12-08

- Restructured the README around separate user and developer paths, with
  dedicated user, developer, and conversion-reference guides.
- Corrected outdated documentation and included the guides in source
  distributions. Library behavior is unchanged.

## 0.13.0 - 2026-11-04

- Added `read_workspace_hierarchy(path)` and exported `HierarchyEntity` and
  `WorkspaceHierarchy` for GUI tree views. Hierarchy records now carry `kind`
  (`"root"`, `"group"`, `"object"`), a `concatenated` flag, the entity's own
  stored `visible` checkbox, and object Visual Parameters `colour`.
  `WorkspaceHierarchy.effectively_visible(uid)` combines ancestor visibility.
  Attached data channels and property groups remain outside the hierarchy.
- `HierarchyEntity` takes `kind` in place of `is_object`/`is_root`, which are
  now derived properties.
- Malformed `Visible` attributes now raise `ValueError` on every hierarchy node,
  including organizational groups and the root.
- `catalog_geoh5()` is built from the shared hierarchy snapshot; its output is
  unchanged.
- Hierarchy discovery reuses geoh5py `H5Reader` primitives and class naming
  rules for type and concatenated metadata, verified against geoh5py's
  `Workspace` tree.

## 0.12.0 - 2026-11-04

- Reorganized file discovery, reading, and persistence into `geoh5vista.io`,
  and entity conversion, dispatch, array transfer, and metadata bridging into
  `geoh5vista.converters`. Existing package-level and top-level module imports
  remain supported through compatibility re-exports; conversion and reader
  behavior is unchanged.
- Added detached, immutable native hierarchy records in `geoh5vista.models`.
  Full and selective readers share hierarchy lookup and relationships without
  making generated PyVista nesting the source hierarchy. Metadata discovery
  remains independent of PyVista/VTK imports and geometry/observation payloads.

## 0.11.0 - 2026-11-02

- Support workspaces without a stored `/Root` link by resolving an indexed
  `RootGroup` when available or discovering a hierarchy forest from flat
  `Groups` and `Objects` indexes. Cataloging, selective reading, and full
  workspace conversion now share hierarchy membership and preserve source
  parent metadata for rootless entities.
- Default `read_geoh5()` to read-only mode.

## 0.10.0 - 2026-11-02

- Fixed Grid2D import of geoh5py's structured origin and corrected its geometry
  to native cell boundaries: ImageData point dimensions are now
  `(u_count + 1, v_count + 1, 1)`, and native values are cell data rather than
  point samples. Rotation, dip, vertical orientation, signed cell sizes, and
  native cell-center/value alignment are preserved.
- Corrected Grid2D export cell counts, dip recovery, and nonzero image extent
  offsets. Unsupported geometry and point arrays are explicitly rejected
  before creating a native grid. Added geometry, round-trip, public-reader,
  and invalid-input regression coverage. Consumers of the old point-sampled
  representation must migrate explicitly; see the README.
- Raised minimum dependencies to geoh5py 0.13.1, NumPy 2.4, and PyVista
  0.49.2. The PyVista minimum includes fixes for rotated ImageData
  point/cell conversion and combining empty nested MultiBlocks.
- Declared h5py 3.15 or newer as a direct dependency, reflecting its use in
  cataloging, hierarchy discovery, visibility, and selective reading.

## 0.9.4 - 2026-10-30

- Fixed coordinate precision loss when writing PolyData surfaces, curves, and
  vertex meshes through `write_geoh5` or `vtkwrap`. Homogeneous datasets bypass
  cell extraction; mixed-cell datasets use precision-preserving selection while
  retaining the first-cell-type export policy. Float64 UTM and mine-grid
  coordinates are no longer rounded to float32. Previously rounded files require
  re-export from original full-precision geometry; casting stored vertices to
  float64 cannot restore lost precision.

## 0.9.3 - 2026-10-28

- Made the indexed workspace root authoritative for both cataloging and selective
  reading, including root attributes. `/Root` is used only when the indexed root
  is absent. This replaces the split-root union policy, which could resurrect
  deleted entities through stale `/Root` links and introduce conflicting parents.
- Allowed concatenated drillhole discovery and selective loading when the native
  Drillhole object-type record is absent from the project's type index. Exact
  registered type identities use native defaults with an explicit warning about
  unavailable stored metadata. Unknown missing type IDs remain discoverable but
  unsupported; missing data-type definitions are not inferred.

## 0.9.2 - 2026-10-27

- Fixed discovery and selective loading of reachable hierarchy-only entities
  missing from the flat Groups/Objects/Data indices. Linked handles are used
  for unindexed geometry, channels, property groups and concatenated storage,
  while conflicting definitions in existing indices still raise errors.
  Source access remains read-only and payload-selective.

## 0.9.1 - 2026-10-27

- Unified catalog and selective-reader native hierarchy discovery. Split
  `/Root` and indexed root groups now contribute a UID-deduplicated union of
  child links, with `/Root` supplying root attributes. This preserves entities
  reachable through either representation without including orphaned objects.
- Conflicting root IDs/types, distinct non-root definitions for one UID,
  conflicting parents, and cycles raise contextual errors before conversion.
  Root-only files without an indexed root group are supported. Discovery remains
  metadata-only and read-only, with deterministic ordering and shared native and
  concatenated type resolution.

## 0.9.0 - 2026-10-27

- Added experimental `read_geoh5_entities(path, uids)`, using H5Reader and an
  owned in-memory workspace to convert selected ordinary objects and legacy
  or concatenated drillholes without opening the source as an eager workspace.
  Group expansion, overlap deduplication, source identity/display metadata,
  channel types and property groups are preserved. Concatenated drillhole payloads use selected
  index slices and compact public caches, supporting geoh5 2.0/2.1 metadata
  layouts without reading sibling payloads. Workspace distance units are
  retained. Existing full-file reading is unchanged.

## 0.8.1 - 2026-10-27

- Corrected visibility metadata and visible-only filtering to use each entity's
  stored `Visible` checkbox, including groups and concatenated drillholes.
  Per-view `Visible` datasets no longer override this value. Cataloging, full-file
  reading, and direct/selected entity conversion now use the same policy.
- A missing entity-level visibility attribute defaults to `True`, even when
  per-view records are hidden. This preserves the catalog default and follows
  the geoh5 format/geoh5py entity default, but changes conversion and filtering
  for files that previously fell back to hidden view records.
- Malformed entity-level visibility raises a contextual `ValueError` rather
  than being treated as missing or aggregated as view flags. Parent visibility
  is not folded into child metadata. Source attributes and view flags are not
  rewritten; existing drillhole group nesting/selection and metadata schema
  version 1 are unchanged.
