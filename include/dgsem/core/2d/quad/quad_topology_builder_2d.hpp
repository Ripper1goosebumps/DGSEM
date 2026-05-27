#pragma once

#include "dgsem/core/2d/mesh_topology_2d.hpp"

#include <array>
#include <string>
#include <vector>

namespace dgsem {

using QuadElementNodes2D = std::array<int, 4>;

struct QuadBoundaryEdge2D {
  int startNode = -1;
  int endNode = -1;
  std::string boundaryName;
};

struct PeriodicBoundaryPairSpec2D {
  std::string primaryBoundaryName;
  std::string secondaryBoundaryName;
  Eigen::Vector2d primaryToSecondaryTranslation = Eigen::Vector2d::Zero();
  double tolerance = 1.0e-10;
};

class UnstructuredQuadTopologyBuilder2D {
 public:
  static MeshTopology2D build(const std::vector<MeshPoint2D>& points,
                              const std::vector<QuadElementNodes2D>& elements,
                              const std::vector<QuadBoundaryEdge2D>& boundaryEdges,
                              int numFaceNodes);

  static void addPeriodicFacePairsByTranslation(MeshTopology2D& topology,
                                                const PeriodicBoundaryPairSpec2D& spec);
  static void addPeriodicFacePairsByTranslation(
      MeshTopology2D& topology, const std::string& primaryBoundaryName,
      const std::string& secondaryBoundaryName,
      const Eigen::Vector2d& primaryToSecondaryTranslation,
      double tolerance = 1.0e-10);
};

}  // namespace dgsem
