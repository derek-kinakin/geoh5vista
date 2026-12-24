"""Write PyVista datasets to geoh5, catalog the workspace, and load one object.

Usage: ``python write_and_select.py [output.geoh5]`` (default: ``example.geoh5``).
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

import geoh5vista


def main(path: Path) -> None:
    rng = np.random.default_rng(0)
    samples = pv.PointSet(rng.uniform(0.0, 100.0, size=(50, 3)))
    samples.point_data["grade"] = rng.lognormal(size=50)

    topography = pv.Plane(
        center=(50.0, 50.0, 0.0), i_size=100.0, j_size=100.0, i_resolution=10, j_resolution=10
    ).triangulate()
    topography.clear_data()
    topography.point_data["elevation"] = topography.points[:, 2]

    # write_geoh5 adds to an existing workspace, so start from a fresh file.
    path.unlink(missing_ok=True)
    geoh5vista.write_geoh5(samples, path, entity_name="Samples")
    geoh5vista.write_geoh5(topography, path, entity_name="Topography")

    # The catalog reads metadata only: no geometry, data values, or VTK imports.
    catalog = geoh5vista.catalog_geoh5(path)
    for entry in catalog:
        print(f"{entry.name:<12} {entry.entity_type:<10} {entry.uid}")

    # Names need not be unique, so select by UID.
    uid = next(entry.uid for entry in catalog if entry.name == "Samples")
    mesh = geoh5vista.read_geoh5_entities(path, uid)[0]
    print(mesh)
    print("Arrays:", list(mesh.point_data.keys()))
    print("Source:", mesh.user_dict["geoh5"]["source"])


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "example.geoh5"))
