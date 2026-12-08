# Developer guide

## Set up and run tests

Clone the repository and work from its root. With Python 3.12 or newer:

```shell
python -m pip install -e ".[dev]"
python -m pytest
python -m pytest tests/test_points.py
python -m ruff check src tests
```

Alternatively, with [Hatch](https://hatch.pypa.io/), `hatch run test` runs
the default environment's tests, and `hatch run test:pytest tests/test_points.py`
runs a focused test in the test environment. See the
[test guide](../tests/README.md) for the suite layout and test-writing advice.
`assets/` is gitignored, so example geoh5 files there are not provided by a
fresh checkout. Small synthetic fixtures are often preferable for focused
converter tests.

## Library organization

The library separates native file discovery/loading from conversion to
PyVista. The package-level API remains the recommended starting point:

```python
from geoh5vista import catalog_geoh5, geoh5wrap, read_geoh5, read_geoh5_entities, write_geoh5
```

For lower-level operations, use these canonical modules:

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

Existing imports from `geoh5vista.wrapper`, `geoh5vista.data`,
`geoh5vista.catalog`, `geoh5vista.hierarchy`, `geoh5vista.selective`, and
the top-level entity modules remain supported as compatibility re-exports.
Public function names, defaults, conversion results, visibility policy, and
drillhole nesting are unchanged. New internal code imports the canonical
modules rather than compatibility modules.

Importing `geoh5vista.io`, `geoh5vista.converters`, or metadata-discovery
modules does not import PyVista/VTK. Converter exports at the package root
remain lazy; importing a concrete conversion or payload-loading module loads
the required backend.

The [conversion reference](conversion-reference.md) documents the behavior
these modules must preserve, including native hierarchy, visibility, array
associations, and entity-specific geometry. Native hierarchy and visualization
nesting are distinct; drillhole components are generated representations.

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
