#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/quad/quad_mesh_generator_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <stdexcept>

namespace dgsem {
namespace {

int nodeIndex(int i, int j, int numNodesX) { return j * numNodesX + i; }

int elementIndex(int i, int j, int numElementsX) { return j * numElementsX + i; }

int verticalFaceIndex(int i, int j, int numElementsX) {
  return j * (numElementsX + 1) + i;
}

int horizontalFaceIndex(int i, int j, int numElementsX, int numVerticalFaces) {
  return numVerticalFaces + j * numElementsX + i;
}

void validateCartesianSpecification(double xMin, double xMax, double yMin, double yMax,
                                    int numElementsX, int numElementsY, int numFaceNodes) {
  if (numElementsX < 1 || numElementsY < 1) {
    throw std::invalid_argument("numElementsX and numElementsY must be >= 1.");
  }
  if (xMax <= xMin || yMax <= yMin) {
    throw std::invalid_argument("Require xMax > xMin and yMax > yMin.");
  }
  if (numFaceNodes < 1) {
    throw std::invalid_argument("numFaceNodes must be >= 1.");
  }
}

}  // namespace

MeshTopology2D CartesianQuadMeshGenerator2D::buildTopology(double xMin, double xMax,
                                                           double yMin, double yMax,
                                                           int numElementsX,
                                                           int numElementsY,
                                                           int numFaceNodes) {
  validateCartesianSpecification(xMin, xMax, yMin, yMax, numElementsX, numElementsY,
                                 numFaceNodes);

  MeshTopology2D topology;
  topology.numElements = numElementsX * numElementsY;
  topology.numGlobalNodes = (numElementsX + 1) * (numElementsY + 1);
  topology.numFaces = (numElementsX + 1) * numElementsY +
                      numElementsX * (numElementsY + 1);
  topology.numFacesPerElement = OrthonormalLegendre2D::kNumFaces;
  topology.numFaceNodes = numFaceNodes;

  const double dx = (xMax - xMin) / static_cast<double>(numElementsX);
  const double dy = (yMax - yMin) / static_cast<double>(numElementsY);
  const int numNodesX = numElementsX + 1;
  const int numVerticalFaces = (numElementsX + 1) * numElementsY;

  topology.nodeX.setZero(topology.numGlobalNodes);
  topology.nodeY.setZero(topology.numGlobalNodes);
  topology.elementToNode.setZero(4, topology.numElements);
  topology.faceToNode.setZero(2, topology.numFaces);
  topology.faceToElement = Eigen::MatrixXi::Constant(2, topology.numFaces, -1);
  topology.faceBoundaryTags =
      Eigen::VectorXi::Constant(topology.numFaces, Mesh2D::kInteriorBoundary);
  topology.elementToFace =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNeighbors =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNeighborFaces =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNodeMatchings = Eigen::MatrixXi::Constant(
      topology.numFacesPerElement * topology.numFaceNodes, topology.numElements, -1);
  topology.faceNodeOrientations =
      Eigen::MatrixXi::Zero(topology.numFacesPerElement, topology.numElements);
  topology.boundaryTags = Eigen::MatrixXi::Constant(topology.numFacesPerElement,
                                                    topology.numElements,
                                                    Mesh2D::kInteriorBoundary);

  for (int j = 0; j <= numElementsY; ++j) {
    for (int i = 0; i <= numElementsX; ++i) {
      const int node = nodeIndex(i, j, numNodesX);
      topology.nodeX(node) = xMin + dx * static_cast<double>(i);
      topology.nodeY(node) = yMin + dy * static_cast<double>(j);
    }
  }

  for (int j = 0; j < numElementsY; ++j) {
    for (int i = 0; i < numElementsX; ++i) {
      const int element = elementIndex(i, j, numElementsX);
      const int node0 = nodeIndex(i, j, numNodesX);
      const int node1 = nodeIndex(i + 1, j, numNodesX);
      const int node2 = nodeIndex(i + 1, j + 1, numNodesX);
      const int node3 = nodeIndex(i, j + 1, numNodesX);
      topology.elementToNode.col(element) << node0, node1, node2, node3;
    }
  }

  const auto assignInternalFaceMatching = [&](int element, int localFace, int neighborElement,
                                              int neighborLocalFace, bool reversed) {
    topology.faceNeighbors(localFace, element) = neighborElement;
    topology.faceNeighborFaces(localFace, element) = neighborLocalFace;
    topology.faceNodeOrientations(localFace, element) = reversed ? -1 : 1;
    for (int localNode = 0; localNode < topology.numFaceNodes; ++localNode) {
      const int matchingNode = reversed ? (topology.numFaceNodes - 1 - localNode) : localNode;
      topology.faceNodeMatchings(localFace * topology.numFaceNodes + localNode, element) =
          matchingNode;
    }
  };

  for (int j = 0; j < numElementsY; ++j) {
    for (int i = 0; i <= numElementsX; ++i) {
      const int face = verticalFaceIndex(i, j, numElementsX);
      const int nodeBottom = nodeIndex(i, j, numNodesX);
      const int nodeTop = nodeIndex(i, j + 1, numNodesX);
      topology.faceToNode.col(face) << nodeBottom, nodeTop;

      const int leftElement = (i > 0) ? elementIndex(i - 1, j, numElementsX) : -1;
      const int rightElement = (i < numElementsX) ? elementIndex(i, j, numElementsX) : -1;
      topology.faceToElement(0, face) = leftElement;
      topology.faceToElement(1, face) = rightElement;

      if (leftElement == -1) {
        topology.faceBoundaryTags(face) = Mesh2D::kLeftBoundary;
      } else if (rightElement == -1) {
        topology.faceBoundaryTags(face) = Mesh2D::kRightBoundary;
      }

      if (leftElement != -1) {
        topology.elementToFace(OrthonormalLegendre2D::kRightFace, leftElement) = face;
        if (rightElement != -1) {
          assignInternalFaceMatching(leftElement, OrthonormalLegendre2D::kRightFace,
                                     rightElement, OrthonormalLegendre2D::kLeftFace, false);
        } else {
          topology.boundaryTags(OrthonormalLegendre2D::kRightFace, leftElement) =
              Mesh2D::kRightBoundary;
        }
      }

      if (rightElement != -1) {
        topology.elementToFace(OrthonormalLegendre2D::kLeftFace, rightElement) = face;
        if (leftElement != -1) {
          assignInternalFaceMatching(rightElement, OrthonormalLegendre2D::kLeftFace,
                                     leftElement, OrthonormalLegendre2D::kRightFace, false);
        } else {
          topology.boundaryTags(OrthonormalLegendre2D::kLeftFace, rightElement) =
              Mesh2D::kLeftBoundary;
        }
      }
    }
  }

  for (int j = 0; j <= numElementsY; ++j) {
    for (int i = 0; i < numElementsX; ++i) {
      const int face = horizontalFaceIndex(i, j, numElementsX, numVerticalFaces);
      const int nodeLeft = nodeIndex(i, j, numNodesX);
      const int nodeRight = nodeIndex(i + 1, j, numNodesX);
      topology.faceToNode.col(face) << nodeLeft, nodeRight;

      const int bottomElement = (j > 0) ? elementIndex(i, j - 1, numElementsX) : -1;
      const int topElement = (j < numElementsY) ? elementIndex(i, j, numElementsX) : -1;
      topology.faceToElement(0, face) = bottomElement;
      topology.faceToElement(1, face) = topElement;

      if (bottomElement == -1) {
        topology.faceBoundaryTags(face) = Mesh2D::kBottomBoundary;
      } else if (topElement == -1) {
        topology.faceBoundaryTags(face) = Mesh2D::kTopBoundary;
      }

      if (bottomElement != -1) {
        topology.elementToFace(OrthonormalLegendre2D::kTopFace, bottomElement) = face;
        if (topElement != -1) {
          assignInternalFaceMatching(bottomElement, OrthonormalLegendre2D::kTopFace,
                                     topElement, OrthonormalLegendre2D::kBottomFace, false);
        } else {
          topology.boundaryTags(OrthonormalLegendre2D::kTopFace, bottomElement) =
              Mesh2D::kTopBoundary;
        }
      }

      if (topElement != -1) {
        topology.elementToFace(OrthonormalLegendre2D::kBottomFace, topElement) = face;
        if (bottomElement != -1) {
          assignInternalFaceMatching(topElement, OrthonormalLegendre2D::kBottomFace,
                                     bottomElement, OrthonormalLegendre2D::kTopFace, false);
        } else {
          topology.boundaryTags(OrthonormalLegendre2D::kBottomFace, topElement) =
              Mesh2D::kBottomBoundary;
        }
      }
    }
  }

  return topology;
}

}  // namespace dgsem
