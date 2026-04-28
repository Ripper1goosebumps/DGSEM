#include "dgsem/core/2d/mesh_2d.hpp"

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

void validateFaceQuery(const CartesianQuadMesh2D& mesh, int element, int localFace) {
  if (element < 0 || element >= mesh.numElements()) {
    throw std::out_of_range("faceGeometry element index out of range.");
  }
  if (localFace < 0 || localFace >= mesh.numFacesPerElement()) {
    throw std::out_of_range("faceGeometry localFace index out of range.");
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

CartesianQuadMesh2D::CartesianQuadMesh2D(double xMin, double xMax, double yMin, double yMax,
                                         int numElementsX, int numElementsY,
                                         const OrthonormalLegendre2D& reference)
    : xMin_(xMin),
      xMax_(xMax),
      yMin_(yMin),
      yMax_(yMax),
      numElementsX_(numElementsX),
      numElementsY_(numElementsY),
      numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      dx_(0.0),
      dy_(0.0) {
  validateCartesianSpecification(xMin_, xMax_, yMin_, yMax_, numElementsX_, numElementsY_,
                                 numFaceNodes_);

  dx_ = (xMax_ - xMin_) / static_cast<double>(numElementsX_);
  dy_ = (yMax_ - yMin_) / static_cast<double>(numElementsY_);
  topology_ = CartesianQuadMeshGenerator2D::buildTopology(xMin_, xMax_, yMin_, yMax_,
                                                          numElementsX_, numElementsY_,
                                                          numFaceNodes_);

  x_.setZero(numNodesPerElement_, topology_.numElements);
  y_.setZero(numNodesPerElement_, topology_.numElements);
  xr_.setZero(numNodesPerElement_, topology_.numElements);
  xs_.setZero(numNodesPerElement_, topology_.numElements);
  yr_.setZero(numNodesPerElement_, topology_.numElements);
  ys_.setZero(numNodesPerElement_, topology_.numElements);
  J_.setZero(numNodesPerElement_, topology_.numElements);
  rx_.setZero(numNodesPerElement_, topology_.numElements);
  sx_.setZero(numNodesPerElement_, topology_.numElements);
  ry_.setZero(numNodesPerElement_, topology_.numElements);
  sy_.setZero(numNodesPerElement_, topology_.numElements);

  const int faceRows = OrthonormalLegendre2D::kNumFaces * numFaceNodes_;
  faceNodeX_.setZero(faceRows, topology_.numElements);
  faceNodeY_.setZero(faceRows, topology_.numElements);
  faceNormalsX_.setZero(faceRows, topology_.numElements);
  faceNormalsY_.setZero(faceRows, topology_.numElements);
  faceJacobians_.setZero(faceRows, topology_.numElements);

  buildPhysicalGeometry(reference);
}

int CartesianQuadMesh2D::numElements() const noexcept { return topology_.numElements; }

int CartesianQuadMesh2D::numGlobalNodes() const noexcept { return topology_.numGlobalNodes; }

int CartesianQuadMesh2D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry2D CartesianQuadMesh2D::faceGeometry(int element, int localFace) const {
  validateFaceQuery(*this, element, localFace);

  FaceGeometry2D geometry;
  geometry.x.setZero(numFaceNodes_);
  geometry.y.setZero(numFaceNodes_);
  geometry.nx.setZero(numFaceNodes_);
  geometry.ny.setZero(numFaceNodes_);
  geometry.sJ.setZero(numFaceNodes_);

  const int rowOffset = localFace * numFaceNodes_;
  geometry.x = faceNodeX_.block(rowOffset, element, numFaceNodes_, 1);
  geometry.y = faceNodeY_.block(rowOffset, element, numFaceNodes_, 1);
  geometry.nx = faceNormalsX_.block(rowOffset, element, numFaceNodes_, 1);
  geometry.ny = faceNormalsY_.block(rowOffset, element, numFaceNodes_, 1);
  geometry.sJ = faceJacobians_.block(rowOffset, element, numFaceNodes_, 1);
  return geometry;
}

void CartesianQuadMesh2D::buildPhysicalGeometry(const OrthonormalLegendre2D& reference) {
  const Eigen::ArrayXd r = reference.rNodes().array();
  const Eigen::ArrayXd s = reference.sNodes().array();
  const auto& faceNodeIndices = reference.faceNodeIndices();

  for (int element = 0; element < topology_.numElements; ++element) {
    const int node0 = topology_.elementToNode(0, element);
    const int node1 = topology_.elementToNode(1, element);
    const int node3 = topology_.elementToNode(3, element);

    const double xLeft = topology_.nodeX(node0);
    const double xRight = topology_.nodeX(node1);
    const double yBottom = topology_.nodeY(node0);
    const double yTop = topology_.nodeY(node3);
    const double hx = xRight - xLeft;
    const double hy = yTop - yBottom;
    const double xCenter = 0.5 * (xLeft + xRight);
    const double yCenter = 0.5 * (yBottom + yTop);

    const double xrValue = 0.5 * hx;
    const double xsValue = 0.0;
    const double yrValue = 0.0;
    const double ysValue = 0.5 * hy;
    const double jacobian = xrValue * ysValue - xsValue * yrValue;
    const double rxValue = ysValue / jacobian;
    const double sxValue = -yrValue / jacobian;
    const double ryValue = -xsValue / jacobian;
    const double syValue = xrValue / jacobian;

    x_.col(element) = (xCenter + xrValue * r).matrix();
    y_.col(element) = (yCenter + ysValue * s).matrix();
    xr_.col(element).setConstant(xrValue);
    xs_.col(element).setConstant(xsValue);
    yr_.col(element).setConstant(yrValue);
    ys_.col(element).setConstant(ysValue);
    J_.col(element).setConstant(jacobian);
    rx_.col(element).setConstant(rxValue);
    sx_.col(element).setConstant(sxValue);
    ry_.col(element).setConstant(ryValue);
    sy_.col(element).setConstant(syValue);

    for (int local = 0; local < numFaceNodes_; ++local) {
      const int leftRow = OrthonormalLegendre2D::kLeftFace * numFaceNodes_ + local;
      const int rightRow = OrthonormalLegendre2D::kRightFace * numFaceNodes_ + local;
      const int bottomRow = OrthonormalLegendre2D::kBottomFace * numFaceNodes_ + local;
      const int topRow = OrthonormalLegendre2D::kTopFace * numFaceNodes_ + local;

      const int leftNode = faceNodeIndices(OrthonormalLegendre2D::kLeftFace, local);
      const int rightNode = faceNodeIndices(OrthonormalLegendre2D::kRightFace, local);
      const int bottomNode = faceNodeIndices(OrthonormalLegendre2D::kBottomFace, local);
      const int topNode = faceNodeIndices(OrthonormalLegendre2D::kTopFace, local);

      faceNodeX_(leftRow, element) = x_(leftNode, element);
      faceNodeY_(leftRow, element) = y_(leftNode, element);
      faceNormalsX_(leftRow, element) = -1.0;
      faceNormalsY_(leftRow, element) = 0.0;
      faceJacobians_(leftRow, element) = 0.5 * hy;

      faceNodeX_(rightRow, element) = x_(rightNode, element);
      faceNodeY_(rightRow, element) = y_(rightNode, element);
      faceNormalsX_(rightRow, element) = 1.0;
      faceNormalsY_(rightRow, element) = 0.0;
      faceJacobians_(rightRow, element) = 0.5 * hy;

      faceNodeX_(bottomRow, element) = x_(bottomNode, element);
      faceNodeY_(bottomRow, element) = y_(bottomNode, element);
      faceNormalsX_(bottomRow, element) = 0.0;
      faceNormalsY_(bottomRow, element) = -1.0;
      faceJacobians_(bottomRow, element) = 0.5 * hx;

      faceNodeX_(topRow, element) = x_(topNode, element);
      faceNodeY_(topRow, element) = y_(topNode, element);
      faceNormalsX_(topRow, element) = 0.0;
      faceNormalsY_(topRow, element) = 1.0;
      faceJacobians_(topRow, element) = 0.5 * hx;
    }
  }
}

}  // namespace dgsem
