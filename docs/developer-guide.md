# Developer guide

## Set up and run tests

Clone the repository and work from its root. With Python 3.12 or newer:

```shell
python -m pip install -e ".[dev]"
python -m pytest
python -m pytest tests/test_points.py
python -m ruff check src tests examples
```

Alternatively, with [Hatch](https://hatch.pypa.io/), `hatch run test` runs
the default environment's tests, and `hatch run test:pytest tests/test_points.py`
runs a focused test in the test environment. See the
[test guide](../tests/README.md) for the suite layout and test-writing advice.
Lint rules and the ruff version are pinned in `pyproject.toml`; the `Tests`
GitHub workflow runs `ruff check src tests examples` and the test suite on Ubuntu and
Windows for pushes to `main` and pull requests, and publishing to PyPI
requires it to pass.
`assets/` is gitignored, so example geoh5 files there are not provided by a
fresh checkout. Small synthetic fixtures are often preferable for focused
converter tests. The scripts in `examples/` use synthetic data and only the
supported API; `tests/test_examples.py` runs each of them.

## Library organization

The library separates native file discovery/loading from conversion to
PyVista.

### Public API

The supported API is:

- names exported from the package root (`geoh5vista.__all__`), the recommended
  starting point;
- the public names (each module's `__all__`) of the canonical modules in the
  table below; and
- the detached records in `geoh5vista.models`.

```python
from geoh5vista import catalog_geoh5, geoh5wrap, read_geoh5, read_geoh5_entities, write_geoh5
```

Modules and names that start with an underscore, such as
`geoh5vista.io._hdf5` and `geoh5vista.io._visibility`, are private and may
change without notice. `geoh5vista.io` and `geoh5vista.converters` export
nothing themselves; import the concrete module. Each module's
`MODULE_DISPLAY_NAME` and `FUNCTION_DISPLAY_NAMES` are deprecated, warn on
access, and will be removed in 0.17. Deprecated top-level modules are listed
[below](#deprecated-module-paths).

Canonical modules:

| Module | Responsibility |
|--------|----------------|
| `geoh5vista.io.catalog` | Metadata-only entity catalog |
| `geoh5vista.io.hierarchy` | Shared native hierarchy discovery and detached snapshots |
| `geoh5vista.io.readers` | Full-workspace reading |
| `geoh5vista.io.selective` | Selected payload loading and native entity reconstruction |
| `geoh5vista.io.writers` | Geoh5 export orchestration |
| `geoh5vista.io.drillhole_vtm` | Drillhole composite VTM persistence |
| `geoh5vista.converters.dispatch` | `geoh5wrap`, `vtkwrap`, and visualization block assembly |
| `geoh5vista.converters.registry` | Lightweight conversion capabilities |
| `geoh5vista.converters.<entity>` | Per-entity geometry and conversion, such as `points` or `blockmodel` |
| `geoh5vista.converters.arrays` | Array transfer, associations, and value maps |
| `geoh5vista.converters.metadata` | PyVista source/display metadata attachment and restoration |
| `geoh5vista.models` | Detached catalog and native hierarchy records |

Importing `geoh5vista.io`, `geoh5vista.converters`, or metadata-discovery
modules does not import PyVista/VTK. Converter exports at the package root
remain lazy; importing a concrete conversion or payload-loading module loads
the required backend.

The [conversion reference](conversion-reference.md) documents the behavior
these modules must preserve, including native hierarchy, visibility, array
associations, and entity-specific geometry. Native hierarchy and visualization
nesting are distinct; drillhole components are generated representations.

### Deprecated module paths

The deprecated top-level modules below emit a `DeprecationWarning` on import
and will be removed in 0.17. Most re-export canonical implementations, so
function names, defaults, and behavior are unchanged; only the import path
moves. Library code must not import them; the test suite turns deprecation
warnings raised from inside `geoh5vista` into errors.

| Deprecated module | Replacement |
|-------------------|-------------|
| `geoh5vista.blockmodel`, `curve`, `grid2d`, `label`, `points`, `slicer`, `surface` | `geoh5vista.converters.<same name>` |
| `geoh5vista.data` | `geoh5vista.converters.arrays` (array transfer, `create_value_map`, `get_data_type`); `geoh5vista.converters.metadata` (`add_entity_metadata`, `restore_entity_metadata`) |
| `geoh5vista.drillholes` | `geoh5vista.converters.drillholes` (`drillhole_to_vtk`, `drillholes_to_vtk`); `geoh5vista.io.drillhole_vtm` (`save_drillholes`, `read_drillholes`) |
| `geoh5vista.catalog` | Package root or `geoh5vista.io.catalog` (`catalog_geoh5`); `geoh5vista.models` (`EntityMetadata`) |
| `geoh5vista.hierarchy` | `geoh5vista.io.hierarchy` |
| `geoh5vista.selective` | Package root or `geoh5vista.io.selective` (`read_geoh5_entities`) |
| `geoh5vista.wrapper` | Package root, or `geoh5vista.converters.dispatch` (`geoh5wrap`, `vtkwrap`, `entities_to_vtk`, `GEOH5WRAPPERS`, `VTKWRAPPERS`), `geoh5vista.io.readers` (`read_geoh5`), `geoh5vista.io.writers` (`write_geoh5`, `vtk_to_entities`) |
| `geoh5vista.constants` | `geoh5vista.converters.registry` (`CONVERTERS`, `SUPPORTED`); `DATASKIP` and `GEOH5SKIP` have no public replacement |
| `geoh5vista.visibility` | The `visible` field of `catalog_geoh5`/`read_workspace_hierarchy` records, or `user_dict["geoh5"]["display"]["visible"]` on converted datasets |
| `geoh5vista.utilities` | No module replacement. Visibility and object colour come from catalog/hierarchy records or converted dataset display metadata; `check_orientation` and `check_orthogonal` are dropped |

Each deprecated module's `__all__` lists only the names it still promises.
Display-name constants, the private HDF5 helpers in `geoh5vista.hierarchy`, and
the names in `geoh5vista.visibility` remain importable until removal but are
not part of the compatibility promise. Visibility resolution itself lives in
private `geoh5vista.io` modules.

## Adding a converter

1. Study an existing entity converter such as `converters/points.py` and its
   tests. Determine the geoh5 and PyVista geometry, data associations, and
   metadata that can be represented in each direction.
2. Implement the supported conversion direction(s) in a canonical
   `geoh5vista.converters` module. Reuse the array and metadata helpers where
   applicable, and preserve coordinate precision and explicit error behavior.
3. For reading, register the geoh5py class name and converter function in the
   lightweight `converters.registry.CONVERTERS`. If writing is supported, add
   the applicable dataset and cell-type dispatch entries in
   `converters.dispatch.VTKWRAPPERS`. Check whether selective reconstruction
   in `io.selective` needs changes for the new native type.
4. Add focused tests for geometry, data and metadata, round trips where
   supported, and relevant failure cases. Test dispatch and discovery as
   appropriate; keep cataloging metadata-only and free of PyVista/VTK imports.
5. Update the supported-entity summary and conversion reference, including
   limitations and any intentional changes to existing behavior.
