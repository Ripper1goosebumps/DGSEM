#pragma once

#include "dgsem/core/2d/mesh_topology_2d.hpp"

#include <string>
#include <vector>

namespace dgsem {

struct InterfaceCache2D {
  int face = -1;
  int secondaryFace = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  int secondaryStartNode = 0;
  int secondaryNodeIncrement = 1;
  bool periodic = false;

  bool hasReversedSecondaryNodes() const noexcept { return secondaryNodeIncrement < 0; }

  int matchedSecondaryNode(int primaryLocalNode) const noexcept {
    return secondaryStartNode + primaryLocalNode * secondaryNodeIncrement;
  }
};

struct BoundaryFaceCache2D {
  int face = -1;
  int element = -1;
  int localFace = -1;
  std::string boundaryName;
};

struct MeshComputationCache2D {
  std::vector<InterfaceCache2D> interfaces;
  std::vector<BoundaryFaceCache2D> boundaryFaces;

  bool empty() const noexcept { return interfaces.empty() && boundaryFaces.empty(); }
};

MeshComputationCache2D buildMeshComputationCache2D(const MeshTopology2D& topology);

}  // namespace dgsem
