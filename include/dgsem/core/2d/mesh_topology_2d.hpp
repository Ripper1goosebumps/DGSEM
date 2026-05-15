#pragma once

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

enum class ElementType2D {
  kTriangle = 3,
  kQuadrilateral = 4,
};

struct MeshPoint2D {
  double x = 0.0;
  double y = 0.0;
};

struct MeshFace2D {
  int startNode = -1;
  int endNode = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  int boundaryTag = 0;
  bool secondaryNodesReversed = false;

  bool isBoundary() const noexcept { return secondaryElement < 0; }
  bool isInterior() const noexcept { return !isBoundary(); }
};

struct MeshElement2D {
  ElementType2D type = ElementType2D::kQuadrilateral;
  std::vector<int> nodeIds;
  std::vector<int> faceIds;
};

struct MeshTopology2D {
  int numElements = 0;
  int numGlobalNodes = 0;
  int numFaces = 0;
  int numFacesPerElement = 0;
  int numFaceNodes = 0;

  Eigen::VectorXd nodeX;
  Eigen::VectorXd nodeY;
  Eigen::MatrixXi elementToNode;
  Eigen::MatrixXi faceToNode;
  Eigen::MatrixXi faceToElement;
  Eigen::VectorXi faceBoundaryTags;
  Eigen::MatrixXi elementToFace;
  Eigen::MatrixXi faceNeighbors;
  Eigen::MatrixXi faceNeighborFaces;
  Eigen::MatrixXi faceNodeMatchings;
  Eigen::MatrixXi faceNodeOrientations;
  Eigen::MatrixXi boundaryTags;

  bool empty() const noexcept { return numElements == 0; }
};

}  // namespace dgsem
