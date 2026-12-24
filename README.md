# geoh5vista

Convert [geoh5py](https://mirageoscience-geoh5py.readthedocs-hosted.com/en/stable/)
objects and geoh5 workspaces to [PyVista](https://docs.pyvista.org/) datasets
for 3D visualization and processing, and write supported datasets back to geoh5.

## Using geoh5vista

### Install

Requires Python 3.12 or newer and geoh5py 0.14.0 or newer; geoh5py may further constrain compatible
Python and dependency versions.

```shell
pip install geoh5vista
```

For the development version, use
`pip install git+https://github.com/derek-kinakin/geoh5vista.git`.

### Read and explore

Replace `project.geoh5` with your own workspace. The result is a PyVista
`MultiBlock`; its block names depend on the input file.

```python
import geoh5vista

project = geoh5vista.read_geoh5("project.geoh5")
print(project.keys())

# Choose a dataset name printed above; drillhole groups are nested MultiBlocks.
mesh = project["your object name"]
print(mesh)
mesh.plot()
```

Supply a geoh5 file and pick a name from the printed keys. Plotting opens an
interactive PyVista window and requires a graphical display.
The [user guide](https://github.com/derek-kinakin/geoh5vista/blob/main/docs/user-guide.md#write-datasets)
also shows how to create a small workspace from a PyVista dataset.

### Write

```python
# Use a supported PyVista dataset or MultiBlock from your own workflow.
geoh5vista.write_geoh5(mesh, "output.geoh5")
```

An existing workspace is opened and data is **added**, not replaced.
Not every PyVista dataset or geoh5 entity can be exported; drillhole
composites cannot be written back as drillholes.

| geoh5 entity | PyVista representation | Read | Write |
| --- | --- | --- | --- |
| Workspace | MultiBlock | Yes | Yes |
| Points | PointSet | Yes | Yes |
| Curve / Surface | PolyData | Yes | Yes |
| Grid2D | ImageData | Yes | Yes |
| Block model | ImageData or StructuredGrid | Yes | Yes |
| Drillholes | Nested MultiBlock | Yes | No |
| Slicer / Label | PolyData | Yes | No |

For cataloging, selective loading, drillholes, and more examples, see the
[user guide](https://github.com/derek-kinakin/geoh5vista/blob/main/docs/user-guide.md)
and the runnable [examples](https://github.com/derek-kinakin/geoh5vista/tree/main/examples).
For detailed conversion rules and limitations, see the
[conversion reference](https://github.com/derek-kinakin/geoh5vista/blob/main/docs/conversion-reference.md).

## Developing geoh5vista

The [developer guide](https://github.com/derek-kinakin/geoh5vista/blob/main/docs/developer-guide.md)
covers setup, tests, module boundaries, and adding a converter.
The [test guide](https://github.com/derek-kinakin/geoh5vista/blob/main/tests/README.md)
describes the test suite. Please report issues on
[GitHub](https://github.com/derek-kinakin/geoh5vista/issues).

The project is inspired by [omfvista](https://github.com/OpenGeoVis/omfvista).
