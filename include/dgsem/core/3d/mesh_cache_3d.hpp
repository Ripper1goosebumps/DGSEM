#pragma once

#include "dgsem/core/3d/mesh_topology_3d.hpp"

#include <Eigen/Dense>

#include <string>
#include <vector>

namespace dgsem {

struct InterfaceCache3D {
  int face = -1;
  int secondaryFace = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  FacePermutation3D secondaryPermutation;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  bool periodic = false;

  int matchedSecondaryNode(int primaryU, int primaryV,
                           int numNodes1D) const {
    return secondaryPermutation.matchedSecondaryNode(primaryU, primaryV,
                                                      numNodes1D);
  }
};

struct BoundaryFaceCache3D {
  int face = -1;
  int element = -1;
  int localFace = -1;
  std::string boundaryName;
};

struct MeshComputationCache3D {
  std::vector<InterfaceCache3D> interfaces;
  std::vector<BoundaryFaceCache3D> boundaryFaces;

  bool empty() const noexcept {
    return interfaces.empty() && boundaryFaces.empty();
  }
};

MeshComputationCache3D buildMeshComputationCache3D(
    const MeshTopology3D& topology);

}  // namespace dgsem
