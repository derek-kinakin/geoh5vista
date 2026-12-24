"""Convert drillholes to nested PyVista blocks and save them as VTM.

Usage: ``python drillholes.py [output.geoh5] [--plot]`` (default: ``drillholes.geoh5``).
``--plot`` opens an interactive window and needs a graphical display.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from geoh5py.groups import DrillholeGroup
from geoh5py.objects import Drillhole
from geoh5py.workspace import Workspace

import geoh5vista
from geoh5vista.io.drillhole_vtm import read_drillholes, save_drillholes


def build_workspace(path: Path) -> None:
    path.unlink(missing_ok=True)
    with Workspace.create(path) as workspace:
        group = DrillholeGroup.create(workspace, name="Holes")
        for index, azimuth in enumerate((45.0, 135.0)):
            hole = Drillhole.create(
                workspace,
                parent=group,
                name=f"DH-0{index + 1}",
                collar=[10.0 * index, 0.0, 100.0],
                end_of_hole=100.0,
                surveys=np.array([[0.0, azimuth, -60.0], [100.0, azimuth, -70.0]]),
            )
            hole.add_data(
                {
                    "Au": {
                        "from-to": np.array([[0.0, 10.0], [10.0, 30.0], [40.0, 60.0]]),
                        "values": np.array([0.5, 2.1, 1.3]),
                    }
                }
            )


def main(path: Path, plot: bool) -> None:
    build_workspace(path)

    project = geoh5vista.read_geoh5(path)
    holes = project["Holes"]
    hole = holes["DH-01"]
    print("Hole components:", hole.keys())
    # Each sampling table is its own block, so observations keep their intervals.
    table = hole["intervals"][0]
    print("Interval tables:", hole["intervals"].keys())
    print("Au by interval:", table.cell_data["Au"], "valid:", table.cell_data["Au__valid"])

    # Use the VTM helpers, not MultiBlock.save, to keep nested container metadata.
    vtm = path.with_suffix(".vtm")
    save_drillholes(holes, vtm)
    restored = read_drillholes(vtm)
    print("Restored holes:", restored.keys())

    if plot:
        plotter = pv.Plotter()
        for name in holes.keys():  # noqa: SIM118 - MultiBlock iterates blocks, not keys
            plotter.add_mesh(holes[name]["trace"], color="black", line_width=3)
            plotter.add_mesh(holes[name]["intervals"][0], scalars="Au", line_width=8)
        plotter.show()


if __name__ == "__main__":
    arguments = [argument for argument in sys.argv[1:] if argument != "--plot"]
    main(Path(arguments[0] if arguments else "drillholes.geoh5"), "--plot" in sys.argv)
