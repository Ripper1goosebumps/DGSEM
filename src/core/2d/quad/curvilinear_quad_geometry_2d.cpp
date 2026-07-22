#include "dgsem/core/2d/quad/curvilinear_quad_geometry_2d.hpp"

#include "dgsem/core/2d/mesh_2d.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {
namespace {

struct FaceCurve2D {
  const CurvedQuadFace2D* face = nullptr;
  bool reversed = false;
};

Eigen::Vector2d toVector(const MeshPoint2D& point) {
  return Eigen::Vector2d(point.x, point.y);
}

int curveIndex(int element, int localFace) {
  return element * OrthonormalLegendre2D::kNumFaces + localFace;
}

void validateReferenceCompatibility(const MeshTopology2D& topology,
                                    const OrthonormalLegendre2D& reference) {
  if (topology.numElements < 1 || topology.numGlobalNodes < 4) {
    throw std::invalid_argument("Curvilinear quad geometry requires a non-empty topology.");
  }
  if (topology.numFacesPerElement != OrthonormalLegendre2D::kNumFaces) {
    throw std::invalid_argument("Curvilinear quad geometry requires quadrilateral topology.");
  }
  if (topology.numFaceNodes != reference.numFaceNodes()) {
    throw std::invalid_argument(
        "Curvilinear quad geometry topology/reference face-node mismatch.");
  }
  if (topology.elementToNode.rows() != 4 ||
      topology.elementToNode.cols() != topology.numElements) {
    throw std::invalid_argument("Curvilinear quad geometry elementToNode shape mismatch.");
  }
}

void validatePointId(int pointId, int numPoints) {
  if (pointId < 0 || pointId >= numPoints) {
    throw std::out_of_range("Curvilinear quad geometry references an invalid point id.");
  }
}

bool pointsAreNear(const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
  const double scale =
      std::max({1.0, a.cwiseAbs().maxCoeff(), b.cwiseAbs().maxCoeff()});
  return (a - b).cwiseAbs().maxCoeff() <= 1.0e-10 * scale;
}

double checkSurfaceJacobian(double tangentX, double tangentY) {
  const double surfaceJacobian = std::hypot(tangentX, tangentY);
  if (surfaceJacobian <= 0.0) {
    throw std::invalid_argument("Curvilinear quad geometry has a degenerate face.");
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

std::pair<int, int> localFaceEndpointNodes(const MeshTopology2D& topology, int element,
                                           int localFace) {
  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      return {topology.elementToNode(0, element), topology.elementToNode(3, element)};
    case OrthonormalLegendre2D::kRightFace:
      return {topology.elementToNode(1, element), topology.elementToNode(2, element)};
    case OrthonormalLegendre2D::kBottomFace:
      return {topology.elementToNode(0, element), topology.elementToNode(1, element)};
    case OrthonormalLegendre2D::kTopFace:
      return {topology.elementToNode(3, element), topology.elementToNode(2, element)};
    default:
      throw std::out_of_range("Unknown quadrilateral local face.");
  }
}

std::vector<FaceCurve2D> buildFaceCurveLookup(const CurvilinearQuadMeshData2D& data,
                                              const MeshTopology2D& topology) {
  std::vector<FaceCurve2D> curves(
      topology.numElements * OrthonormalLegendre2D::kNumFaces);

  for (const CurvedQuadFace2D& curvedFace : data.curvedFaces) {
    if (curvedFace.element < 0 || curvedFace.element >= topology.numElements) {
      throw std::out_of_range("Curved face element index is out of range.");
    }
    if (curvedFace.localFace < 0 ||
        curvedFace.localFace >= OrthonormalLegendre2D::kNumFaces) {
      throw std::out_of_range("Curved face local face index is out of range.");
    }
    if (curvedFace.interpolationPoints.size() < 2) {
      throw std::invalid_argument("Curved face requires at least two interpolation points.");
    }

    const int index = curveIndex(curvedFace.element, curvedFace.localFace);
    if (curves[index].face != nullptr) {
      throw std::invalid_argument("Duplicate curved face entry.");
    }

    const auto endpoints =
        localFaceEndpointNodes(topology, curvedFace.element, curvedFace.localFace);
    const Eigen::Vector2d start(topology.nodeX(endpoints.first),
                                topology.nodeY(endpoints.first));
    const Eigen::Vector2d end(topology.nodeX(endpoints.second),
                              topology.nodeY(endpoints.second));
    const Eigen::Vector2d curveStart = toVector(curvedFace.interpolationPoints.front());
    const Eigen::Vector2d curveEnd = toVector(curvedFace.interpolationPoints.back());

    if (pointsAreNear(curveStart, start) && pointsAreNear(curveEnd, end)) {
      curves[index] = FaceCurve2D{&curvedFace, false};
      continue;
    }
    if (pointsAreNear(curveStart, end) && pointsAreNear(curveEnd, start)) {
      curves[index] = FaceCurve2D{&curvedFace, true};
      continue;
    }

    throw std::invalid_argument(
        "Curved face interpolation endpoints do not match the local face endpoints.");
  }

  return curves;
}

double lagrangeNode(int node, int numNodes) {
  if (numNodes == 1) {
    return 0.0;
  }
  // HOHQMesh stores curved-face interpolation points on Chebyshev-Lobatto nodes.
  const double pi = std::acos(-1.0);
  return -std::cos(pi * static_cast<double>(node) /
                   static_cast<double>(numNodes - 1));
}

double lagrangeBasis(int basis, int numNodes, double coordinate) {
  const double basisNode = lagrangeNode(basis, numNodes);
  double value = 1.0;
  for (int node = 0; node < numNodes; ++node) {
    if (node == basis) {
      continue;
    }
    const double otherNode = lagrangeNode(node, numNodes);
    value *= (coordinate - otherNode) / (basisNode - otherNode);
  }
  return value;
}

double lagrangeBasisDerivative(int basis, int numNodes, double coordinate) {
  const double basisNode = lagrangeNode(basis, numNodes);
  double derivative = 0.0;
  for (int omitted = 0; omitted < numNodes; ++omitted) {
    if (omitted == basis) {
      continue;
    }

    const double omittedNode = lagrangeNode(omitted, numNodes);
    double term = 1.0 / (basisNode - omittedNode);
    for (int node = 0; node < numNodes; ++node) {
      if (node == basis || node == omitted) {
        continue;
      }
      const double otherNode = lagrangeNode(node, numNodes);
      term *= (coordinate - otherNode) / (basisNode - otherNode);
    }
    derivative += term;
  }
  return derivative;
}

const MeshPoint2D& orderedCurvePoint(const CurvedQuadFace2D& curve, int node,
                                     bool reversed) {
  const int numNodes = static_cast<int>(curve.interpolationPoints.size());
  return curve.interpolationPoints[reversed ? (numNodes - 1 - node) : node];
}

std::pair<Eigen::Vector2d, Eigen::Vector2d> evaluateCurve(
    const FaceCurve2D& curve, const Eigen::Vector2d& start,
    const Eigen::Vector2d& end, double coordinate) {
  if (curve.face == nullptr) {
    const Eigen::Vector2d value =
        0.5 * (1.0 - coordinate) * start + 0.5 * (1.0 + coordinate) * end;
    const Eigen::Vector2d derivative = 0.5 * (end - start);
    return {value, derivative};
  }

  const CurvedQuadFace2D& curvedFace = *curve.face;
  const int numNodes = static_cast<int>(curvedFace.interpolationPoints.size());
  Eigen::Vector2d value = Eigen::Vector2d::Zero();
  Eigen::Vector2d derivative = Eigen::Vector2d::Zero();
  for (int node = 0; node < numNodes; ++node) {
    const Eigen::Vector2d point =
        toVector(orderedCurvePoint(curvedFace, node, curve.reversed));
    value += lagrangeBasis(node, numNodes, coordinate) * point;
    derivative += lagrangeBasisDerivative(node, numNodes, coordinate) * point;
  }
  return {value, derivative};
}

}  // namespace

void rebuildDiscreteCurvilinearMetricTerms2D(
    ElementGeometryCache2D& geometry,
    const OrthonormalLegendre2D& reference) {
  const int numNodesPerElement = reference.numNodes();
  const int numFaceNodes = reference.numFaceNodes();
  const int numFaceRows =
      OrthonormalLegendre2D::kNumFaces * numFaceNodes;
  if (geometry.x.rows() != numNodesPerElement ||
      geometry.y.rows() != numNodesPerElement ||
      geometry.x.cols() < 1 || geometry.y.cols() != geometry.x.cols()) {
    throw std::invalid_argument(
        "Discrete curvilinear metrics require compatible non-empty nodal "
        "coordinate arrays.");
  }

  const int numElements = static_cast<int>(geometry.x.cols());
  const Eigen::MatrixXd& Dr = reference.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference.differentiationMatrixS();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();

  // Using the tensor-product DG derivative on the nodal coordinates gives
  // J a^1 = (y_s, -x_s) and J a^2 = (-y_r, x_r). Since Dr and Ds commute,
  // Dr(J a^1) + Ds(J a^2) vanishes discretely up to roundoff.
  geometry.xr = Dr * geometry.x;
  geometry.xs = Ds * geometry.x;
  geometry.yr = Dr * geometry.y;
  geometry.ys = Ds * geometry.y;
  geometry.jacobian.setZero(numNodesPerElement, numElements);
  geometry.rx.setZero(numNodesPerElement, numElements);
  geometry.sx.setZero(numNodesPerElement, numElements);
  geometry.ry.setZero(numNodesPerElement, numElements);
  geometry.sy.setZero(numNodesPerElement, numElements);
  geometry.faceNodeX.setZero(numFaceRows, numElements);
  geometry.faceNodeY.setZero(numFaceRows, numElements);
  geometry.faceNormalsX.setZero(numFaceRows, numElements);
  geometry.faceNormalsY.setZero(numFaceRows, numElements);
  geometry.faceJacobians.setZero(numFaceRows, numElements);

  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < numNodesPerElement; ++node) {
      const double jacobian =
          geometry.xr(node, element) * geometry.ys(node, element) -
          geometry.xs(node, element) * geometry.yr(node, element);
      if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
        std::ostringstream message;
        message << "Discrete curvilinear metrics require positive finite "
                   "Jacobians (element="
                << element << ", node=" << node << ", J=" << jacobian
                << ").";
        throw std::invalid_argument(message.str());
      }
      geometry.jacobian(node, element) = jacobian;
      geometry.rx(node, element) = geometry.ys(node, element) / jacobian;
      geometry.sx(node, element) = -geometry.yr(node, element) / jacobian;
      geometry.ry(node, element) = -geometry.xs(node, element) / jacobian;
      geometry.sy(node, element) = geometry.xr(node, element) / jacobian;
    }

    for (int localFace = 0;
         localFace < OrthonormalLegendre2D::kNumFaces; ++localFace) {
      const bool verticalFace =
          localFace == OrthonormalLegendre2D::kLeftFace ||
          localFace == OrthonormalLegendre2D::kRightFace;
      for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
        const int faceRow = localFace * numFaceNodes + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        geometry.faceNodeX(faceRow, element) =
            geometry.x(volumeNode, element);
        geometry.faceNodeY(faceRow, element) =
            geometry.y(volumeNode, element);
        const double tangentX =
            verticalFace ? geometry.xs(volumeNode, element)
                         : geometry.xr(volumeNode, element);
        const double tangentY =
            verticalFace ? geometry.ys(volumeNode, element)
                         : geometry.yr(volumeNode, element);
        assignFaceNormal(localFace, tangentX, tangentY,
                         geometry.faceNormalsX(faceRow, element),
                         geometry.faceNormalsY(faceRow, element),
                         geometry.faceJacobians(faceRow, element));
      }
    }
  }
}

double maxDiscreteMetricIdentityResidual2D(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh) {
  if (mesh.numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "Discrete metric identity check mesh/reference shape mismatch.");
  }
  const Eigen::MatrixXd& Dr = reference.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference.differentiationMatrixS();
  const Eigen::MatrixXd residualX = Dr * mesh.ys() - Ds * mesh.yr();
  const Eigen::MatrixXd residualY = -Dr * mesh.xs() + Ds * mesh.xr();
  return std::max(residualX.cwiseAbs().maxCoeff(),
                  residualY.cwiseAbs().maxCoeff());
}

ElementGeometryCache2D buildCurvilinearQuadGeometry2D(
    const CurvilinearQuadMeshData2D& data, const MeshTopology2D& topology,
    const OrthonormalLegendre2D& reference) {
  validateReferenceCompatibility(topology, reference);
  if (static_cast<int>(data.cornerPoints.size()) != topology.numGlobalNodes) {
    throw std::invalid_argument(
        "Curvilinear quad geometry data/topology point count mismatch.");
  }

  const std::vector<FaceCurve2D> curves = buildFaceCurveLookup(data, topology);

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

    const Eigen::Vector2d p00(topology.nodeX(node0), topology.nodeY(node0));
    const Eigen::Vector2d p10(topology.nodeX(node1), topology.nodeY(node1));
    const Eigen::Vector2d p11(topology.nodeX(node2), topology.nodeY(node2));
    const Eigen::Vector2d p01(topology.nodeX(node3), topology.nodeY(node3));

    const FaceCurve2D& left =
        curves[curveIndex(element, OrthonormalLegendre2D::kLeftFace)];
    const FaceCurve2D& right =
        curves[curveIndex(element, OrthonormalLegendre2D::kRightFace)];
    const FaceCurve2D& bottom =
        curves[curveIndex(element, OrthonormalLegendre2D::kBottomFace)];
    const FaceCurve2D& top =
        curves[curveIndex(element, OrthonormalLegendre2D::kTopFace)];

    for (int node = 0; node < numNodesPerElement; ++node) {
      const double r = rNodes(node);
      const double s = sNodes(node);

      const auto leftValue = evaluateCurve(left, p00, p01, s);
      const auto rightValue = evaluateCurve(right, p10, p11, s);
      const auto bottomValue = evaluateCurve(bottom, p00, p10, r);
      const auto topValue = evaluateCurve(top, p01, p11, r);

      const Eigen::Vector2d bilinear =
          0.25 * (1.0 - r) * (1.0 - s) * p00 +
          0.25 * (1.0 + r) * (1.0 - s) * p10 +
          0.25 * (1.0 + r) * (1.0 + s) * p11 +
          0.25 * (1.0 - r) * (1.0 + s) * p01;

      const Eigen::Vector2d mapped =
          0.5 * (1.0 - r) * leftValue.first +
          0.5 * (1.0 + r) * rightValue.first +
          0.5 * (1.0 - s) * bottomValue.first +
          0.5 * (1.0 + s) * topValue.first - bilinear;

      const Eigen::Vector2d bilinearR =
          -0.25 * (1.0 - s) * p00 + 0.25 * (1.0 - s) * p10 +
          0.25 * (1.0 + s) * p11 - 0.25 * (1.0 + s) * p01;
      const Eigen::Vector2d bilinearS =
          -0.25 * (1.0 - r) * p00 - 0.25 * (1.0 + r) * p10 +
          0.25 * (1.0 + r) * p11 + 0.25 * (1.0 - r) * p01;

      const Eigen::Vector2d mappedR =
          -0.5 * leftValue.first + 0.5 * rightValue.first +
          0.5 * (1.0 - s) * bottomValue.second +
          0.5 * (1.0 + s) * topValue.second - bilinearR;
      const Eigen::Vector2d mappedS =
          0.5 * (1.0 - r) * leftValue.second +
          0.5 * (1.0 + r) * rightValue.second -
          0.5 * bottomValue.first + 0.5 * topValue.first - bilinearS;

      geometry.x(node, element) = mapped(0);
      geometry.y(node, element) = mapped(1);
      geometry.xr(node, element) = mappedR(0);
      geometry.xs(node, element) = mappedS(0);
      geometry.yr(node, element) = mappedR(1);
      geometry.ys(node, element) = mappedS(1);
      geometry.jacobian(node, element) =
          geometry.xr(node, element) * geometry.ys(node, element) -
          geometry.xs(node, element) * geometry.yr(node, element);
      if (geometry.jacobian(node, element) <= 0.0) {
        std::ostringstream message;
        message << "Curvilinear quad geometry requires positive Jacobians "
                << "(element=" << element << ", node=" << node
                << ", r=" << r << ", s=" << s
                << ", J=" << geometry.jacobian(node, element) << ").";
        throw std::invalid_argument(message.str());
      }

      geometry.rx(node, element) =
          geometry.ys(node, element) / geometry.jacobian(node, element);
      geometry.sx(node, element) =
          -geometry.yr(node, element) / geometry.jacobian(node, element);
      geometry.ry(node, element) =
          -geometry.xs(node, element) / geometry.jacobian(node, element);
      geometry.sy(node, element) =
          geometry.xr(node, element) / geometry.jacobian(node, element);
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

  rebuildDiscreteCurvilinearMetricTerms2D(geometry, reference);

  return geometry;
}

}  // namespace dgsem
