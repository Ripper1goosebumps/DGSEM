#pragma once

#include "dgsem/core/3d/mesh_topology_3d.hpp"

#include <Eigen/Dense>

#include <array>
#include <string>
#include <vector>

namespace dgsem {

using HexElementNodes3D = std::array<int, 8>;

struct HexBoundaryFace3D {
  std::array<int, 4> nodeIds{};
  std::string boundaryName;
};

struct PeriodicBoundaryPairSpec3D {
  std::string primaryBoundaryName;
  std::string secondaryBoundaryName;
  Eigen::Vector3d primaryToSecondaryTranslation = Eigen::Vector3d::Zero();
  double tolerance = 1.0e-10;
};

// Return the square symmetry mapping primary (u,v) face nodes to secondary
// face nodes. Both arrays use the tensor-face order (00, 10, 11, 01).
FacePermutation3D inferFacePermutation3D(
    const std::array<int, 4>& primaryNodes,
    const std::array<int, 4>& secondaryNodes);

std::array<int, 4> hexLocalFaceCornerNodes3D(
    const HexElementNodes3D& elementNodes, int localFace);

class UnstructuredHexTopologyBuilder3D final {
 public:
  static MeshTopology3D build(
      const std::vector<MeshPoint3D>& points,
      const std::vector<HexElementNodes3D>& elements,
      const std::vector<HexBoundaryFace3D>& boundaryFaces,
      int numFaceNodes);

  static void addPeriodicFacePairsByTranslation(
      MeshTopology3D& topology, const PeriodicBoundaryPairSpec3D& spec);

  static void addPeriodicFacePairsByTranslation(
      MeshTopology3D& topology, const std::string& primaryBoundaryName,
      const std::string& secondaryBoundaryName,
      const Eigen::Vector3d& primaryToSecondaryTranslation,
      double tolerance = 1.0e-10);
};

}  // namespace dgsem
