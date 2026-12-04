#!/usr/bin/env python3
"""Extract X_He=0.5 triangles for the shock–bubble plot using ParaView's Python.

Run with pvpython --no-mpi. Each VTK shard is contoured on its original
subcells, without averaging the DG input point data.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkDataObject
from vtkmodules.vtkFiltersCore import vtkContourFilter
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pvtu", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    pieces = [args.pvtu.parent / node.attrib["Source"] for node in ET.parse(args.pvtu).findall(".//Piece")]
    if not pieces or len(set(pieces)) != len(pieces):
        raise ValueError(f"Invalid shard inventory: {args.pvtu}")
    triangles = []
    for path in pieces:
        if not path.is_file():
            raise FileNotFoundError(path)
        reader = vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(path))
        reader.UpdateInformation()
        reader.GetPointDataArraySelection().DisableAllArrays()
        reader.GetPointDataArraySelection().EnableArray("X_He")
        reader.GetCellDataArraySelection().DisableAllArrays()
        reader.Update()
        grid = reader.GetOutput()
        helium = grid.GetPointData().GetArray("X_He")
        if not grid.GetNumberOfCells() or helium is None:
            raise ValueError(f"VTK shard has no cells or X_He: {path}")
        low, high = helium.GetRange()
        if low > 0.5 or high < 0.5:
            continue
        contour = vtkContourFilter()
        contour.SetInputData(grid)
        contour.SetInputArrayToProcess(0, 0, 0, vtkDataObject.FIELD_ASSOCIATION_POINTS, "X_He")
        contour.SetValue(0, 0.5)
        contour.GenerateTrianglesOn()
        contour.Update()
        surface = contour.GetOutput()
        polygons = surface.GetPolys()
        if polygons.GetNumberOfCells():
            offsets = vtk_to_numpy(polygons.GetOffsetsArray())
            if not (np.diff(offsets) == 3).all():
                raise ValueError(f"Isosurface contains a non-triangular polygon: {path}")
            indices = vtk_to_numpy(polygons.GetConnectivityArray()).reshape(-1, 3)
            triangles.append(vtk_to_numpy(surface.GetPoints().GetData())[indices])
    result = np.concatenate(triangles) if triangles else np.empty((0, 3, 3))
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite surface coordinates: {args.pvtu}")
    np.save(args.output, result)
    print(f"Extracted {len(result)} X_He=0.5 triangles from {len(pieces)} VTU shards", flush=True)


if __name__ == "__main__":
    main()
