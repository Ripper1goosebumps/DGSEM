#include "dgsem/core/3d/hexa/hex_mesh_generator_3d.hpp"

#include "dgsem/core/3d/reference_element_3d.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace dgsem {
namespace {

int checkedProduct(long long a, long long b, const char* description) {
  if (a > std::numeric_limits<int>::max() / b) {
    throw std::overflow_error(description);
  }
  return static_cast<int>(a * b);
}

int checkedProduct(long long a, long long b, long long c,
                   const char* description) {
  return checkedProduct(checkedProduct(a, b, description), c, description);
}

int nodeIndex(int i, int j, int k, int numNodesX, int numNodesY) {
  return i + numNodesX * (j + numNodesY * k);
}

int elementIndex(int i, int j, int k, int numElementsX, int numElementsY) {
  return i + numElementsX * (j + numElementsY * k);
}

int xFaceIndex(int i, int j, int k, int numElementsX, int numElementsY) {
  return i + (numElementsX + 1) * (j + numElementsY * k);
}

int yFaceIndex(int i, int j, int k, int numElementsX, int numElementsY,
               int numXFaces) {
  return numXFaces + i + numElementsX * (j + (numElementsY + 1) * k);
}

int zFaceIndex(int i, int j, int k, int numElementsX, int numElementsY,
               int numXFaces, int numYFaces) {
  return numXFaces + numYFaces + i + numElementsX * (j + numElementsY * k);
}

void validateCartesianSpecification(double xMin, double xMax, double yMin,
                                    double yMax, double zMin, double zMax,
                                    int numElementsX, int numElementsY,
                                    int numElementsZ, int numFaceNodes) {
  if (numElementsX < 1 || numElementsY < 1 || numElementsZ < 1) {
    throw std::invalid_argument(
        "numElementsX, numElementsY, and numElementsZ must be >= 1.");
  }
  if (xMax <= xMin || yMax <= yMin || zMax <= zMin) {
    throw std::invalid_argument(
        "Require xMax > xMin, yMax > yMin, and zMax > zMin.");
  }
  if (!std::isfinite(xMin) || !std::isfinite(xMax) ||
      !std::isfinite(yMin) || !std::isfinite(yMax) ||
      !std::isfinite(zMin) || !std::isfinite(zMax)) {
    throw std::invalid_argument("Cartesian hexahedron bounds must be finite.");
  }
  if (numFaceNodes < 1) {
    throw std::invalid_argument("numFaceNodes must be >= 1.");
  }
}

}  // namespace

int CartesianHexMeshGenerator3D::numElements(int numElementsX,
                                              int numElementsY,
                                              int numElementsZ) {
  if (numElementsX < 1 || numElementsY < 1 || numElementsZ < 1) {
    throw std::invalid_argument(
        "numElementsX, numElementsY, and numElementsZ must be >= 1.");
  }
  return checkedProduct(numElementsX, numElementsY, numElementsZ,
                        "Cartesian hexahedron element count overflows int.");
}

MeshTopology3D CartesianHexMeshGenerator3D::buildTopology(
    double xMin, double xMax, double yMin, double yMax, double zMin,
    double zMax, int numElementsX, int numElementsY, int numElementsZ,
    int numFaceNodes) {
  validateCartesianSpecification(xMin, xMax, yMin, yMax, zMin, zMax,
                                 numElementsX, numElementsY, numElementsZ,
                                 numFaceNodes);

  MeshTopology3D topology;
  topology.numElements = numElements(numElementsX, numElementsY,
                                     numElementsZ);
  topology.numGlobalNodes = checkedProduct(
      static_cast<long long>(numElementsX) + 1,
      static_cast<long long>(numElementsY) + 1,
      static_cast<long long>(numElementsZ) + 1,
      "Cartesian hexahedron node count overflows int.");
  const int numXFaces = checkedProduct(
      static_cast<long long>(numElementsX) + 1, numElementsY, numElementsZ,
      "Cartesian hexahedron x-face count overflows int.");
  const int numYFaces = checkedProduct(
      numElementsX, static_cast<long long>(numElementsY) + 1, numElementsZ,
      "Cartesian hexahedron y-face count overflows int.");
  const int numZFaces = checkedProduct(
      numElementsX, numElementsY, static_cast<long long>(numElementsZ) + 1,
      "Cartesian hexahedron z-face count overflows int.");
  if (static_cast<long long>(numXFaces) + numYFaces + numZFaces >
      std::numeric_limits<int>::max()) {
    throw std::overflow_error("Cartesian hexahedron face count overflows int.");
  }
  topology.numFaces = numXFaces + numYFaces + numZFaces;
  topology.numFacesPerElement = OrthonormalLegendre3D::kNumFaces;
  topology.numFaceNodes = numFaceNodes;

  const double dx = (xMax - xMin) / static_cast<double>(numElementsX);
  const double dy = (yMax - yMin) / static_cast<double>(numElementsY);
  const double dz = (zMax - zMin) / static_cast<double>(numElementsZ);
  const int numNodesX = numElementsX + 1;
  const int numNodesY = numElementsY + 1;

  topology.nodeX.setZero(topology.numGlobalNodes);
  topology.nodeY.setZero(topology.numGlobalNodes);
  topology.nodeZ.setZero(topology.numGlobalNodes);
  topology.elementToNode.setZero(8, topology.numElements);
  topology.faceToNode.setZero(4, topology.numFaces);
  topology.faceToElement = Eigen::MatrixXi::Constant(2, topology.numFaces, -1);
  topology.elementToFace = Eigen::MatrixXi::Constant(
      topology.numFacesPerElement, topology.numElements, -1);
  topology.faceBoundaryNames.assign(topology.numFaces, "");
  topology.faceSecondaryPermutations.assign(topology.numFaces, {});

  for (int k = 0; k <= numElementsZ; ++k) {
    for (int j = 0; j <= numElementsY; ++j) {
      for (int i = 0; i <= numElementsX; ++i) {
        const int node = nodeIndex(i, j, k, numNodesX, numNodesY);
        topology.nodeX(node) = xMin + dx * static_cast<double>(i);
        topology.nodeY(node) = yMin + dy * static_cast<double>(j);
        topology.nodeZ(node) = zMin + dz * static_cast<double>(k);
      }
    }
  }

  for (int k = 0; k < numElementsZ; ++k) {
    for (int j = 0; j < numElementsY; ++j) {
      for (int i = 0; i < numElementsX; ++i) {
        const int element = elementIndex(i, j, k, numElementsX, numElementsY);
        topology.elementToNode.col(element) <<
            nodeIndex(i, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j + 1, k, numNodesX, numNodesY),
            nodeIndex(i, j + 1, k, numNodesX, numNodesY),
            nodeIndex(i, j, k + 1, numNodesX, numNodesY),
            nodeIndex(i + 1, j, k + 1, numNodesX, numNodesY),
            nodeIndex(i + 1, j + 1, k + 1, numNodesX, numNodesY),
            nodeIndex(i, j + 1, k + 1, numNodesX, numNodesY);
      }
    }
  }

  // x-normal faces; face coordinates are (u, v) = (s, t).
  for (int k = 0; k < numElementsZ; ++k) {
    for (int j = 0; j < numElementsY; ++j) {
      for (int i = 0; i <= numElementsX; ++i) {
        const int face = xFaceIndex(i, j, k, numElementsX, numElementsY);
        topology.faceToNode.col(face) <<
            nodeIndex(i, j, k, numNodesX, numNodesY),
            nodeIndex(i, j + 1, k, numNodesX, numNodesY),
            nodeIndex(i, j + 1, k + 1, numNodesX, numNodesY),
            nodeIndex(i, j, k + 1, numNodesX, numNodesY);

        const int minusElement =
            i > 0 ? elementIndex(i - 1, j, k, numElementsX, numElementsY) : -1;
        const int plusElement =
            i < numElementsX ? elementIndex(i, j, k, numElementsX, numElementsY) : -1;
        topology.faceToElement.col(face) << minusElement, plusElement;
        if (minusElement < 0) {
          topology.faceBoundaryNames[face] = "left";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kRightFace, minusElement) = face;
        }
        if (plusElement < 0) {
          topology.faceBoundaryNames[face] = "right";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kLeftFace, plusElement) = face;
        }
      }
    }
  }

  // y-normal faces; face coordinates are (u, v) = (r, t).
  for (int k = 0; k < numElementsZ; ++k) {
    for (int j = 0; j <= numElementsY; ++j) {
      for (int i = 0; i < numElementsX; ++i) {
        const int face = yFaceIndex(i, j, k, numElementsX, numElementsY,
                                    numXFaces);
        topology.faceToNode.col(face) <<
            nodeIndex(i, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j, k + 1, numNodesX, numNodesY),
            nodeIndex(i, j, k + 1, numNodesX, numNodesY);

        const int minusElement =
            j > 0 ? elementIndex(i, j - 1, k, numElementsX, numElementsY) : -1;
        const int plusElement =
            j < numElementsY ? elementIndex(i, j, k, numElementsX, numElementsY) : -1;
        topology.faceToElement.col(face) << minusElement, plusElement;
        if (minusElement < 0) {
          topology.faceBoundaryNames[face] = "bottom";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kTopFace, minusElement) = face;
        }
        if (plusElement < 0) {
          topology.faceBoundaryNames[face] = "top";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kBottomFace, plusElement) = face;
        }
      }
    }
  }

  // z-normal faces; face coordinates are (u, v) = (r, s).
  for (int k = 0; k <= numElementsZ; ++k) {
    for (int j = 0; j < numElementsY; ++j) {
      for (int i = 0; i < numElementsX; ++i) {
        const int face = zFaceIndex(i, j, k, numElementsX, numElementsY,
                                    numXFaces, numYFaces);
        topology.faceToNode.col(face) <<
            nodeIndex(i, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j, k, numNodesX, numNodesY),
            nodeIndex(i + 1, j + 1, k, numNodesX, numNodesY),
            nodeIndex(i, j + 1, k, numNodesX, numNodesY);

        const int minusElement =
            k > 0 ? elementIndex(i, j, k - 1, numElementsX, numElementsY) : -1;
        const int plusElement =
            k < numElementsZ ? elementIndex(i, j, k, numElementsX, numElementsY) : -1;
        topology.faceToElement.col(face) << minusElement, plusElement;
        if (minusElement < 0) {
          topology.faceBoundaryNames[face] = "back";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kFrontFace, minusElement) = face;
        }
        if (plusElement < 0) {
          topology.faceBoundaryNames[face] = "front";
        } else {
          topology.elementToFace(OrthonormalLegendre3D::kBackFace, plusElement) = face;
        }
      }
    }
  }

  return topology;
}

}  // namespace dgsem
