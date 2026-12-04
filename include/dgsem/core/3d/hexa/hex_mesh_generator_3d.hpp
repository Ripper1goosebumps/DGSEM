#pragma once

#include "dgsem/core/3d/mesh_topology_3d.hpp"

namespace dgsem {

class CartesianHexMeshGenerator3D {
 public:
  static int numElements(int numElementsX, int numElementsY,
                         int numElementsZ);

  static MeshTopology3D buildTopology(double xMin, double xMax,
                                      double yMin, double yMax,
                                      double zMin, double zMax,
                                      int numElementsX, int numElementsY,
                                      int numElementsZ, int numFaceNodes);
};

}  // namespace dgsem
