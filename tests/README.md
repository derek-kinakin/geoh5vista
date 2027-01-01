# Tests for geoh5vista

This directory contains unit tests for the geoh5vista library.

## Structure

Tests are flat modules following the pytest convention. They import the
package root or the canonical `geoh5vista.io` and `geoh5vista.converters`
modules. Deprecation warnings raised from inside `geoh5vista` fail the run.

Package boundaries and discovery:

- `test_imports.py` - Package boundaries, lightweight imports, and removed legacy modules
- `test_examples.py` - Runs each script in `examples/`
- `test_models.py` - Detached hierarchy records, lookup, traversal, and validation
- `test_catalog.py` - Metadata-only discovery and its no-payload/no-VTK contract
- `test_hierarchy.py` - Shared native hierarchy, root aliases, and rootless forests
- `test_selective.py` - Selected payload loading and resource ownership
- `test_visibility.py` - Stored entity visibility versus per-view visibility
- `test_producer_files.py` - Opt-in checks against external producer files
- `test_native_roundtrip.py` - Native-source public round trips with independent
  reopened-geoh5 assertions

Conversion (`geoh5vista.converters`):

- `test_points.py`, `test_curve.py`, `test_surface.py`, `test_grid2d.py`,
  `test_blockmodel.py`, `test_label.py`, `test_slicer.py` - Per-entity converters
- `test_drillholes.py` - Drillhole geometry, sampling, and VTM persistence (`io.drillhole_vtm`)
- `test_data.py` - Array transfer (`converters.arrays`) and metadata (`converters.metadata`)
- `test_boolean_conversion.py` - Boolean channel import and integer export across entity types
- `test_wrapper.py` - Dispatch (`converters.dispatch`) and workspace read/write (`io.readers`, `io.writers`)

### Persisted conversion coverage

| Entity | Public geoh5 persistence evidence | Further focused evidence |
| --- | --- | --- |
| Points | Both directions, numeric data, NaNs, RGB/RGBA, display metadata | `test_points.py`, `test_boolean_conversion.py` |
| Curve | Both directions, point/cell data, NaNs, RGB/RGBA, display metadata; PolyData and UnstructuredGrid polylines split into segments | `test_curve.py`, `test_data.py`, `test_boolean_conversion.py` |
| Surface | Both directions, point/cell data, NaNs, display metadata; triangular UnstructuredGrid export | `test_surface.py`, `test_boolean_conversion.py`; RGB is split |
| Grid2D | Both directions, cell data, NaNs, RGB/RGBA, display metadata | `test_grid2d.py`, `test_boolean_conversion.py` |
| Block model | Both directions for ImageData and StructuredGrid, cell data, NaNs, RGB/RGBA, display metadata | `test_blockmodel.py`, `test_boolean_conversion.py` |
| Workspace / MultiBlock | Multiple and nested inputs, duplicate names and append behavior | `test_wrapper.py`, `test_hierarchy.py` |
| Drillholes | Geoh5 read only; VTM composite persistence | `test_drillholes.py`, `test_selective.py` |
| Slicer / Label | Geoh5 read only | `test_slicer.py`, `test_label.py`, `test_selective.py` |

The bidirectional cases in `test_wrapper.py` reopen the output and exercise
both full and selective reads. Native fixtures independently check geometry
and data after export. Additional parameterized tests cover rotations, signed
spacing, coordinate precision, Boolean conversion, integer range boundaries
and overflow rejection, float conversion boundaries, complex-array rejection, text-label and
output-name collision rejection, component label round trips, block-model
point-data rejection, float64 native-channel reads and cached edits, and
selected failure paths.
Surface export tests reject unreadable geometry while retaining
degenerate cells in otherwise valid persisted meshes. Observation names shared
with bookkeeping fields are checked across full and selective reads and export.
Numeric, Boolean, colour and referenced object-associated channels are checked
through direct, full and selective reads, geoh5 export, and VTK XML persistence.
Curve tests also cover repeated persisted round trips, saved VTK provenance,
and source-authored or edited `Line Index` arrays.
`test_native_roundtrip.py` exercises each writable object through both public
read paths, then inspects a reopened native destination. Its asymmetric
fixtures cover topology, grid centroids paired with unique cell IDs, floating
values and NaNs, referenced maps with unused keys, native Boolean-to-integer
conversion, native colour, object-associated integers and display metadata.
It also checks that duplicate-name workspace objects retain their own geometry
and data, and that the comparison detects representative corruptions. Existing
`test_grid2d.py` and `test_blockmodel.py` cases provide broader rotation and
signed-axis coverage; `test_wrapper.py`, `test_data.py`, and
`test_boolean_conversion.py` cover colour, component, boundary and
loss-prevention behavior. `test_label.py`, `test_slicer.py`, and
`test_drillholes.py` check the supported read-only paths.
Points tests reject vertex-cell and polyvertex-cell data before export while
checking that explicit point-data conversion remains readable.
Slicer tests cover large-coordinate positions across direct, full, selective
and VTP-persisted reads, as well as invalid or extreme normals.
Mixed-cell and unsupported-type export tests verify preflight rejection before
target mutation, as do unsupported point/cell array associations. They exercise
first-cell-type filtering only through explicit opt-in.
Grid tests cover ambiguous Grid2D vertex channels and require the dedicated
BlockModel array writer to preserve cell ordering, including reversed axes and
mismatched geometry on existing models.
Drillhole tests cover float64 sampling coordinates and observations in legacy
and concatenated layouts, cached edits, selective siblings, channel padding,
and VTM persistence without mutating metadata-free input leaves.
This is not exhaustive evidence for all geoh5 data types, metadata, or
producer versions. The [conversion reference](../docs/conversion-reference.md)
records intentional losses and unsupported directions. The CI fixtures are
synthetic; `assets/` is not available in a fresh checkout.

### Producer-file integration checks

The optional `test_producer_files.py` uses locally supplied files under the
same relative paths as `assets/`; the files are not distributed with the tests.
On 2027-01-01 the checks passed against the local sample set: nine writable
objects across Points, Curve, Surface, Grid2D and BlockModel, and six holes
from two concatenated drillhole files. They compare geometry, connectivity,
point/cell/field arrays and referenced value maps between direct and selective
reads; the writable objects are also exported, reopened and compared for
geometry, connectivity, point/cell arrays and value maps. Reopened native
outputs are checked against source geometry, display metadata and one selected
native observation per object when available; grid observations are matched to
source centroids. The first Grid2D sample has no observation to compare. The
drillhole composites are additionally saved and reopened as VTM. Drillhole
export to geoh5 and complete metadata fidelity are not covered by these checks.
These are selected samples, not evidence for every object, producer version or
native channel; they do not replace the synthetic CI fixtures.

To run them in PowerShell, set the path explicitly:

```powershell
$env:GEOH5VISTA_PRODUCER_ASSETS = 'C:\path\to\assets'
hatch run test:pytest tests\test_producer_files.py
```

They skip when the variable is absent; an invalid path or missing sample fails.

## Running Tests

From the repository root, run tests with:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_blockmodel.py

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov=src/geoh5vista --cov-report=html
```

## Writing Tests

Follow these guidelines:

1. **Use descriptive test names** - Start with `test_` prefix
2. **Group related tests** - Keep related conversion cases together
3. **Keep tests focused** - Assert the relevant geometry, data, or metadata
4. **Use fixtures for setup** - Share common setup through `conftest.py`
5. **Test both success and failure paths** - Include tests for error conditions
6. **Import canonical modules** - Use the package root or `geoh5vista.io`/`geoh5vista.converters`

### Example

```python
import numpy as np
import pyvista as pv
from geoh5py.objects import Points
from geoh5py.workspace import Workspace

from geoh5vista.converters.points import points_to_vtk


def test_points_to_vtk_returns_pointset():
    with Workspace() as workspace:
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        points = Points.create(workspace, vertices=vertices)

        mesh = points_to_vtk(points)

    assert isinstance(mesh, pv.PointSet)
    np.testing.assert_allclose(mesh.points, vertices)
```

## Test Data

Some local integration data may be in the repository root's `assets/`
directory, but that directory is gitignored and is not included in a fresh
checkout. Prefer synthetic fixtures for tests that should run everywhere.
