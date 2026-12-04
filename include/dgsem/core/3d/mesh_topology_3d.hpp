#pragma once

#include <Eigen/Dense>

#include <string>
#include <cstdint>
#include <utility>
#include <vector>

namespace dgsem {

enum class ElementType3D {
  kHexahedron = 8,
};

struct MeshPoint3D {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

// Orientation of a secondary quadrilateral face relative to a primary face.
// The transform first optionally swaps (u, v), then flips either resulting
// coordinate. Together these flags describe all eight square symmetries.
struct FacePermutation3D {
  bool swapUV = false;
  bool flipU = false;
  bool flipV = false;

  std::pair<int, int> matchedSecondaryCoordinates(int primaryU, int primaryV,
                                                   int numNodes1D) const;
  int matchedSecondaryNode(int primaryU, int primaryV, int numNodes1D) const;
};

struct MeshFace3D {
  std::vector<int> nodeIds;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  std::string boundaryName;
  FacePermutation3D secondaryPermutation;

  bool isBoundary() const noexcept { return secondaryElement < 0; }
  bool isInterior() const noexcept { return !isBoundary(); }
};

struct MeshElement3D {
  ElementType3D type = ElementType3D::kHexahedron;
  std::vector<int> nodeIds;
  std::vector<int> faceIds;
};

struct PeriodicFacePair3D {
  int primaryFace = -1;
  int secondaryFace = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  FacePermutation3D secondaryPermutation;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
};

struct MeshTopology3D {
  int numElements = 0;
  int numGlobalNodes = 0;
  int numFaces = 0;
  int numFacesPerElement = 0;
  int numFaceNodes = 0;

  Eigen::VectorXd nodeX;
  Eigen::VectorXd nodeY;
  Eigen::VectorXd nodeZ;
  Eigen::MatrixXi elementToNode;
  Eigen::MatrixXi faceToNode;
  Eigen::MatrixXi faceToElement;
  Eigen::MatrixXi elementToFace;
  std::vector<std::string> faceBoundaryNames;
  std::vector<FacePermutation3D> faceSecondaryPermutations;
  std::vector<PeriodicFacePair3D> periodicFacePairs;

  // Persistent ids supplied by an external mesh file. Internal connectivity
  // always uses compact zero-based indices; these arrays retain the original
  // ids for diagnostics, visualization, and repartitioning.
  // Empty arrays mean that the compact indices themselves are the ids.
  std::vector<std::int64_t> globalNodeIds;
  std::vector<std::int64_t> globalElementIds;
  std::vector<std::int64_t> globalFaceIds;

  bool empty() const noexcept { return numElements == 0; }
};

}  // namespace dgsem
