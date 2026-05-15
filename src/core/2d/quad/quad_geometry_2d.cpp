#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

void validateQuadGeometryInput(const MeshTopology2D& topology,
                               const OrthonormalLegendre2D& reference) {
  if (topology.numElements < 1 || topology.numGlobalNodes < 4) {
    throw std::invalid_argument("Quad geometry requires a non-empty topology.");
  }
  if (topology.numFacesPerElement != OrthonormalLegendre2D::kNumFaces) {
    throw std::invalid_argument("Quad geometry requires quadrilateral topology.");
  }
  if (topology.numFaceNodes != reference.numFaceNodes()) {
    throw std::invalid_argument("Quad geometry topology/reference face-node mismatch.");
  }
  if (topology.elementToNode.rows() != 4 ||
      topology.elementToNode.cols() != topology.numElements) {
    throw std::invalid_argument("Quad geometry elementToNode shape mismatch.");
  }
}

void validatePointId(int pointId, int numPoints) {
  if (pointId < 0 || pointId >= numPoints) {
    throw std::out_of_range("Quad geometry element references an invalid point id.");
  }
}

double checkSurfaceJacobian(double tangentX, double tangentY) {
  const double surfaceJacobian = std::hypot(tangentX, tangentY);
  if (surfaceJacobian <= 0.0) {
    throw std::invalid_argument("Quad geometry has a degenerate face.");
  }
  return surfaceJacobian;
}

void assignFaceNormal(int localFace, double tangentX, double tangentY,
                      double& normalX, double& normalY, double& surfaceJacobian) {
  surfaceJacobian = checkSurfaceJacobian(tangentX, tangentY);

  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      normalX = -tangentY / surfaceJacobian;
      normalY = tangentX / surfaceJacobian;
      return;
    case OrthonormalLegendre2D::kRightFace:
      normalX = tangentY / surfaceJacobian;
      normalY = -tangentX / surfaceJacobian;
      return;
    case OrthonormalLegendre2D::kBottomFace:
      normalX = tangentY / surfaceJacobian;
      normalY = -tangentX / surfaceJacobian;
      return;
    case OrthonormalLegendre2D::kTopFace:
      normalX = -tangentY / surfaceJacobian;
      normalY = tangentX / surfaceJacobian;
      return;
    default:
      throw std::out_of_range("Unknown quadrilateral local face.");
  }
}

}  // namespace

ElementGeometryCache2D buildStraightSidedQuadGeometry2D(
    const MeshTopology2D& topology, const OrthonormalLegendre2D& reference) {
  validateQuadGeometryInput(topology, reference);

  ElementGeometryCache2D geometry;
  const int numNodesPerElement = reference.numNodes();
  const int numFaceNodes = reference.numFaceNodes();
  const int numFaceRows = OrthonormalLegendre2D::kNumFaces * numFaceNodes;

  geometry.x.setZero(numNodesPerElement, topology.numElements);
  geometry.y.setZero(numNodesPerElement, topology.numElements);
  geometry.xr.setZero(numNodesPerElement, topology.numElements);
  geometry.xs.setZero(numNodesPerElement, topology.numElements);
  geometry.yr.setZero(numNodesPerElement, topology.numElements);
  geometry.ys.setZero(numNodesPerElement, topology.numElements);
  geometry.jacobian.setZero(numNodesPerElement, topology.numElements);
  geometry.rx.setZero(numNodesPerElement, topology.numElements);
  geometry.sx.setZero(numNodesPerElement, topology.numElements);
  geometry.ry.setZero(numNodesPerElement, topology.numElements);
  geometry.sy.setZero(numNodesPerElement, topology.numElements);
  geometry.faceNodeX.setZero(numFaceRows, topology.numElements);
  geometry.faceNodeY.setZero(numFaceRows, topology.numElements);
  geometry.faceNormalsX.setZero(numFaceRows, topology.numElements);
  geometry.faceNormalsY.setZero(numFaceRows, topology.numElements);
  geometry.faceJacobians.setZero(numFaceRows, topology.numElements);

  const Eigen::VectorXd& rNodes = reference.rNodes();
  const Eigen::VectorXd& sNodes = reference.sNodes();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();

  for (int element = 0; element < topology.numElements; ++element) {
    const int node0 = topology.elementToNode(0, element);
    const int node1 = topology.elementToNode(1, element);
    const int node2 = topology.elementToNode(2, element);
    const int node3 = topology.elementToNode(3, element);
    validatePointId(node0, topology.numGlobalNodes);
    validatePointId(node1, topology.numGlobalNodes);
    validatePointId(node2, topology.numGlobalNodes);
    validatePointId(node3, topology.numGlobalNodes);

    const double x0 = topology.nodeX(node0);
    const double x1 = topology.nodeX(node1);
    const double x2 = topology.nodeX(node2);
    const double x3 = topology.nodeX(node3);
    const double y0 = topology.nodeY(node0);
    const double y1 = topology.nodeY(node1);
    const double y2 = topology.nodeY(node2);
    const double y3 = topology.nodeY(node3);

    for (int node = 0; node < numNodesPerElement; ++node) {
      const double r = rNodes(node);
      const double s = sNodes(node);
      const double oneMinusR = 1.0 - r;
      const double onePlusR = 1.0 + r;
      const double oneMinusS = 1.0 - s;
      const double onePlusS = 1.0 + s;

      const double N0 = 0.25 * oneMinusR * oneMinusS;
      const double N1 = 0.25 * onePlusR * oneMinusS;
      const double N2 = 0.25 * onePlusR * onePlusS;
      const double N3 = 0.25 * oneMinusR * onePlusS;

      geometry.x(node, element) = N0 * x0 + N1 * x1 + N2 * x2 + N3 * x3;
      geometry.y(node, element) = N0 * y0 + N1 * y1 + N2 * y2 + N3 * y3;

      geometry.xr(node, element) =
          0.25 * (-(oneMinusS) * x0 + oneMinusS * x1 + onePlusS * x2 -
                  onePlusS * x3);
      geometry.xs(node, element) =
          0.25 * (-(oneMinusR) * x0 - onePlusR * x1 + onePlusR * x2 +
                  oneMinusR * x3);
      geometry.yr(node, element) =
          0.25 * (-(oneMinusS) * y0 + oneMinusS * y1 + onePlusS * y2 -
                  onePlusS * y3);
      geometry.ys(node, element) =
          0.25 * (-(oneMinusR) * y0 - onePlusR * y1 + onePlusR * y2 +
                  oneMinusR * y3);

      geometry.jacobian(node, element) =
          geometry.xr(node, element) * geometry.ys(node, element) -
          geometry.xs(node, element) * geometry.yr(node, element);
      if (geometry.jacobian(node, element) <= 0.0) {
        throw std::invalid_argument("Quad geometry requires positive bilinear Jacobians.");
      }

      geometry.rx(node, element) = geometry.ys(node, element) /
                                   geometry.jacobian(node, element);
      geometry.sx(node, element) = -geometry.yr(node, element) /
                                   geometry.jacobian(node, element);
      geometry.ry(node, element) = -geometry.xs(node, element) /
                                   geometry.jacobian(node, element);
      geometry.sy(node, element) = geometry.xr(node, element) /
                                   geometry.jacobian(node, element);
    }

    for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
      for (int localFace = 0; localFace < OrthonormalLegendre2D::kNumFaces; ++localFace) {
        const int faceRow = localFace * numFaceNodes + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        geometry.faceNodeX(faceRow, element) = geometry.x(volumeNode, element);
        geometry.faceNodeY(faceRow, element) = geometry.y(volumeNode, element);

        const bool verticalFace =
            localFace == OrthonormalLegendre2D::kLeftFace ||
            localFace == OrthonormalLegendre2D::kRightFace;
        const double tangentX =
            verticalFace ? geometry.xs(volumeNode, element) : geometry.xr(volumeNode, element);
        const double tangentY =
            verticalFace ? geometry.ys(volumeNode, element) : geometry.yr(volumeNode, element);

        assignFaceNormal(localFace, tangentX, tangentY,
                         geometry.faceNormalsX(faceRow, element),
                         geometry.faceNormalsY(faceRow, element),
                         geometry.faceJacobians(faceRow, element));
      }
    }
  }

  return geometry;
}

FaceGeometry2D extractQuadFaceGeometry2D(const ElementGeometryCache2D& geometry,
                                         int element, int localFace,
                                         int numFaceNodes) {
  if (numFaceNodes < 1) {
    throw std::invalid_argument("extractQuadFaceGeometry2D requires numFaceNodes >= 1.");
  }
  if (element < 0 || element >= geometry.faceNodeX.cols()) {
    throw std::out_of_range("extractQuadFaceGeometry2D element index out of range.");
  }
  if (localFace < 0 || localFace >= OrthonormalLegendre2D::kNumFaces) {
    throw std::out_of_range("extractQuadFaceGeometry2D localFace index out of range.");
  }

  FaceGeometry2D faceGeometry;
  faceGeometry.x.setZero(numFaceNodes);
  faceGeometry.y.setZero(numFaceNodes);
  faceGeometry.nx.setZero(numFaceNodes);
  faceGeometry.ny.setZero(numFaceNodes);
  faceGeometry.sJ.setZero(numFaceNodes);

  const int rowOffset = localFace * numFaceNodes;
  faceGeometry.x = geometry.faceNodeX.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.y = geometry.faceNodeY.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.nx = geometry.faceNormalsX.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.ny = geometry.faceNormalsY.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.sJ = geometry.faceJacobians.block(rowOffset, element, numFaceNodes, 1);
  return faceGeometry;
}

}  // namespace dgsem
