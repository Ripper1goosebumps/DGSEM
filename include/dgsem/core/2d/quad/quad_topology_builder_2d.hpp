#pragma once

#include "dgsem/core/2d/mesh_topology_2d.hpp"

#include <array>
#include <vector>

namespace dgsem {

using QuadElementNodes2D = std::array<int, 4>;

struct QuadBoundaryEdge2D {
  int startNode = -1;
  int endNode = -1;
  int boundaryTag = 0;
};

class UnstructuredQuadTopologyBuilder2D {
 public:
  static MeshTopology2D build(const std::vector<MeshPoint2D>& points,
                              const std::vector<QuadElementNodes2D>& elements,
                              const std::vector<QuadBoundaryEdge2D>& boundaryEdges,
                              int numFaceNodes);
};

}  // namespace dgsem
