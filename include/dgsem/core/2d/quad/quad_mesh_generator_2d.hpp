#pragma once

#include "dgsem/core/2d/mesh_topology_2d.hpp"

namespace dgsem {

class CartesianQuadMeshGenerator2D {
 public:
  static MeshTopology2D buildTopology(double xMin, double xMax, double yMin, double yMax,
                                      int numElementsX, int numElementsY, int numFaceNodes);
};

}  // namespace dgsem
