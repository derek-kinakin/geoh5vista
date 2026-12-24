# Tests for geoh5vista

This directory contains unit tests for the geoh5vista library.

## Structure

Tests are flat modules following the pytest convention. They import the
package root or the canonical `geoh5vista.io` and `geoh5vista.converters`
modules, never the deprecated top-level compatibility modules; only
`test_imports.py` imports those, to check their deprecation warnings.
Deprecation warnings raised from inside `geoh5vista` fail the run.

Package boundaries and discovery:

- `test_imports.py` - Package boundaries, lightweight imports, and deprecated compatibility modules
- `test_examples.py` - Runs each script in `examples/` and rejects deprecated imports
- `test_models.py` - Detached hierarchy records, lookup, traversal, and validation
- `test_catalog.py` - Metadata-only discovery and its no-payload/no-VTK contract
- `test_hierarchy.py` - Shared native hierarchy, root aliases, and rootless forests
- `test_selective.py` - Selected payload loading and resource ownership
- `test_visibility.py` - Stored entity visibility versus per-view visibility

Conversion (`geoh5vista.converters`):

- `test_points.py`, `test_curve.py`, `test_surface.py`, `test_grid2d.py`,
  `test_blockmodel.py`, `test_label.py`, `test_slicer.py` - Per-entity converters
- `test_drillholes.py` - Drillhole geometry, sampling, and VTM persistence (`io.drillhole_vtm`)
- `test_data.py` - Array transfer (`converters.arrays`) and metadata (`converters.metadata`)
- `test_boolean_conversion.py` - Boolean channel import and integer export across entity types
- `test_wrapper.py` - Dispatch (`converters.dispatch`) and workspace read/write (`io.readers`, `io.writers`)
- `test_utilities.py` - Deprecated helpers in `geoh5vista.utilities`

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
6. **Import canonical modules** - Never import a deprecated top-level module outside `test_imports.py`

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
