#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"

#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"

#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

constexpr std::array<double, 8> kCornerR = {-1.0, 1.0, 1.0, -1.0,
                                            -1.0, 1.0, 1.0, -1.0};
constexpr std::array<double, 8> kCornerS = {-1.0, -1.0, 1.0, 1.0,
                                            -1.0, -1.0, 1.0, 1.0};
constexpr std::array<double, 8> kCornerT = {-1.0, -1.0, -1.0, -1.0,
                                            1.0, 1.0, 1.0, 1.0};

void validateHexGeometryInput(const MeshTopology3D& topology,
                              const OrthonormalLegendre3D& reference) {
  if (topology.numElements < 1 || topology.numGlobalNodes < 8) {
    throw std::invalid_argument("Hex geometry requires a non-empty topology.");
  }
  if (topology.numFacesPerElement != OrthonormalLegendre3D::kNumFaces) {
    throw std::invalid_argument("Hex geometry requires hexahedral topology.");
  }
  if (topology.numFaceNodes != reference.numFaceNodes()) {
    throw std::invalid_argument("Hex geometry topology/reference face-node mismatch.");
  }
  if (topology.elementToNode.rows() != 8 ||
      topology.elementToNode.cols() != topology.numElements) {
    throw std::invalid_argument("Hex geometry elementToNode shape mismatch.");
  }
  if (topology.nodeX.size() != topology.numGlobalNodes ||
      topology.nodeY.size() != topology.numGlobalNodes ||
      topology.nodeZ.size() != topology.numGlobalNodes) {
    throw std::invalid_argument("Hex geometry coordinate-array shape mismatch.");
  }
}

void validatePointId(int pointId, int numPoints) {
  if (pointId < 0 || pointId >= numPoints) {
    throw std::out_of_range("Hex geometry element references an invalid point id.");
  }
}

void resizeGeometry(ElementGeometryCache3D& geometry, int numNodesPerElement,
                    int numElements, int numFaceRows) {
  auto resizeVolume = [numNodesPerElement, numElements](Eigen::MatrixXd& values) {
    values.setZero(numNodesPerElement, numElements);
  };
  auto resizeFaces = [numFaceRows, numElements](Eigen::MatrixXd& values) {
    values.setZero(numFaceRows, numElements);
  };

  resizeVolume(geometry.x);
  resizeVolume(geometry.y);
  resizeVolume(geometry.z);
  resizeVolume(geometry.xr);
  resizeVolume(geometry.xs);
  resizeVolume(geometry.xt);
  resizeVolume(geometry.yr);
  resizeVolume(geometry.ys);
  resizeVolume(geometry.yt);
  resizeVolume(geometry.zr);
  resizeVolume(geometry.zs);
  resizeVolume(geometry.zt);
  resizeVolume(geometry.jacobian);
  resizeVolume(geometry.rx);
  resizeVolume(geometry.sx);
  resizeVolume(geometry.tx);
  resizeVolume(geometry.ry);
  resizeVolume(geometry.sy);
  resizeVolume(geometry.ty);
  resizeVolume(geometry.rz);
  resizeVolume(geometry.sz);
  resizeVolume(geometry.tz);
  resizeVolume(geometry.ja1x);
  resizeVolume(geometry.ja1y);
  resizeVolume(geometry.ja1z);
  resizeVolume(geometry.ja2x);
  resizeVolume(geometry.ja2y);
  resizeVolume(geometry.ja2z);
  resizeVolume(geometry.ja3x);
  resizeVolume(geometry.ja3y);
  resizeVolume(geometry.ja3z);

  resizeFaces(geometry.faceNodeX);
  resizeFaces(geometry.faceNodeY);
  resizeFaces(geometry.faceNodeZ);
  resizeFaces(geometry.faceNormalsX);
  resizeFaces(geometry.faceNormalsY);
  resizeFaces(geometry.faceNormalsZ);
  resizeFaces(geometry.faceJacobians);
  resizeFaces(geometry.faceScaledNormalsX);
  resizeFaces(geometry.faceScaledNormalsY);
  resizeFaces(geometry.faceScaledNormalsZ);
}

Eigen::Vector3d scaledFaceNormal(const ElementGeometryCache3D& geometry,
                                 int node, int element, int localFace) {
  switch (localFace) {
    case OrthonormalLegendre3D::kLeftFace:
      return {-geometry.ja1x(node, element), -geometry.ja1y(node, element),
              -geometry.ja1z(node, element)};
    case OrthonormalLegendre3D::kRightFace:
      return {geometry.ja1x(node, element), geometry.ja1y(node, element),
              geometry.ja1z(node, element)};
    case OrthonormalLegendre3D::kBottomFace:
      return {-geometry.ja2x(node, element), -geometry.ja2y(node, element),
              -geometry.ja2z(node, element)};
    case OrthonormalLegendre3D::kTopFace:
      return {geometry.ja2x(node, element), geometry.ja2y(node, element),
              geometry.ja2z(node, element)};
    case OrthonormalLegendre3D::kBackFace:
      return {-geometry.ja3x(node, element), -geometry.ja3y(node, element),
              -geometry.ja3z(node, element)};
    case OrthonormalLegendre3D::kFrontFace:
      return {geometry.ja3x(node, element), geometry.ja3y(node, element),
              geometry.ja3z(node, element)};
    default:
      throw std::out_of_range("Unknown hexahedron local face.");
  }
}

}  // namespace

ElementGeometryCache3D buildStraightSidedHexGeometry3D(
    const MeshTopology3D& topology, const OrthonormalLegendre3D& reference) {
  validateHexGeometryInput(topology, reference);

  ElementGeometryCache3D geometry;
  const int numNodesPerElement = reference.numNodes();
  const int numFaceNodes = reference.numFaceNodes();
  const int numFaceRows = OrthonormalLegendre3D::kNumFaces * numFaceNodes;
  resizeGeometry(geometry, numNodesPerElement, topology.numElements, numFaceRows);

  const Eigen::VectorXd& rNodes = reference.rNodes();
  const Eigen::VectorXd& sNodes = reference.sNodes();
  const Eigen::VectorXd& tNodes = reference.tNodes();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();

  for (int element = 0; element < topology.numElements; ++element) {
    std::array<Eigen::Vector3d, 8> corners;
    for (int corner = 0; corner < 8; ++corner) {
      const int point = topology.elementToNode(corner, element);
      validatePointId(point, topology.numGlobalNodes);
      corners[corner] = {topology.nodeX(point), topology.nodeY(point),
                         topology.nodeZ(point)};
      if (!corners[corner].allFinite()) {
        throw std::invalid_argument("Hex geometry coordinates must be finite.");
      }
    }

    for (int node = 0; node < numNodesPerElement; ++node) {
      const double r = rNodes(node);
      const double s = sNodes(node);
      const double t = tNodes(node);
      Eigen::Vector3d position = Eigen::Vector3d::Zero();
      Eigen::Vector3d derivativeR = Eigen::Vector3d::Zero();
      Eigen::Vector3d derivativeS = Eigen::Vector3d::Zero();
      Eigen::Vector3d derivativeT = Eigen::Vector3d::Zero();

      for (int corner = 0; corner < 8; ++corner) {
        const double rFactor = 1.0 + kCornerR[corner] * r;
        const double sFactor = 1.0 + kCornerS[corner] * s;
        const double tFactor = 1.0 + kCornerT[corner] * t;
        const double shape = 0.125 * rFactor * sFactor * tFactor;
        const double shapeR =
            0.125 * kCornerR[corner] * sFactor * tFactor;
        const double shapeS =
            0.125 * kCornerS[corner] * rFactor * tFactor;
        const double shapeT =
            0.125 * kCornerT[corner] * rFactor * sFactor;
        position += shape * corners[corner];
        derivativeR += shapeR * corners[corner];
        derivativeS += shapeS * corners[corner];
        derivativeT += shapeT * corners[corner];
      }
      if (!position.allFinite() || !derivativeR.allFinite() ||
          !derivativeS.allFinite() || !derivativeT.allFinite()) {
        throw std::invalid_argument("Hex geometry mapping must remain finite.");
      }

      geometry.x(node, element) = position.x();
      geometry.y(node, element) = position.y();
      geometry.z(node, element) = position.z();
      geometry.xr(node, element) = derivativeR.x();
      geometry.yr(node, element) = derivativeR.y();
      geometry.zr(node, element) = derivativeR.z();
      geometry.xs(node, element) = derivativeS.x();
      geometry.ys(node, element) = derivativeS.y();
      geometry.zs(node, element) = derivativeS.z();
      geometry.xt(node, element) = derivativeT.x();
      geometry.yt(node, element) = derivativeT.y();
      geometry.zt(node, element) = derivativeT.z();

      const Eigen::Vector3d ja1 = derivativeS.cross(derivativeT);
      const Eigen::Vector3d ja2 = derivativeT.cross(derivativeR);
      const Eigen::Vector3d ja3 = derivativeR.cross(derivativeS);
      const double jacobian = derivativeR.dot(ja1);
      if (!ja1.allFinite() || !ja2.allFinite() || !ja3.allFinite() ||
          !std::isfinite(jacobian) || jacobian <= 0.0) {
        throw std::invalid_argument(
            "Hex geometry requires positive trilinear Jacobians at all DG nodes.");
      }

      geometry.jacobian(node, element) = jacobian;
      geometry.ja1x(node, element) = ja1.x();
      geometry.ja1y(node, element) = ja1.y();
      geometry.ja1z(node, element) = ja1.z();
      geometry.ja2x(node, element) = ja2.x();
      geometry.ja2y(node, element) = ja2.y();
      geometry.ja2z(node, element) = ja2.z();
      geometry.ja3x(node, element) = ja3.x();
      geometry.ja3y(node, element) = ja3.y();
      geometry.ja3z(node, element) = ja3.z();

      geometry.rx(node, element) = ja1.x() / jacobian;
      geometry.ry(node, element) = ja1.y() / jacobian;
      geometry.rz(node, element) = ja1.z() / jacobian;
      geometry.sx(node, element) = ja2.x() / jacobian;
      geometry.sy(node, element) = ja2.y() / jacobian;
      geometry.sz(node, element) = ja2.z() / jacobian;
      geometry.tx(node, element) = ja3.x() / jacobian;
      geometry.ty(node, element) = ja3.y() / jacobian;
      geometry.tz(node, element) = ja3.z() / jacobian;
    }

    for (int localFace = 0; localFace < OrthonormalLegendre3D::kNumFaces;
         ++localFace) {
      for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
        const int faceRow = localFace * numFaceNodes + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        geometry.faceNodeX(faceRow, element) = geometry.x(volumeNode, element);
        geometry.faceNodeY(faceRow, element) = geometry.y(volumeNode, element);
        geometry.faceNodeZ(faceRow, element) = geometry.z(volumeNode, element);

        const Eigen::Vector3d scaledNormal =
            scaledFaceNormal(geometry, volumeNode, element, localFace);
        const double surfaceJacobian = scaledNormal.norm();
        if (!std::isfinite(surfaceJacobian) || surfaceJacobian <= 0.0) {
          throw std::invalid_argument("Hex geometry has a degenerate face.");
        }
        const Eigen::Vector3d normal = scaledNormal / surfaceJacobian;
        geometry.faceNormalsX(faceRow, element) = normal.x();
        geometry.faceNormalsY(faceRow, element) = normal.y();
        geometry.faceNormalsZ(faceRow, element) = normal.z();
        geometry.faceJacobians(faceRow, element) = surfaceJacobian;
        geometry.faceScaledNormalsX(faceRow, element) = scaledNormal.x();
        geometry.faceScaledNormalsY(faceRow, element) = scaledNormal.y();
        geometry.faceScaledNormalsZ(faceRow, element) = scaledNormal.z();
      }
    }
  }

  synchronizeConformingFaceMetrics3D(geometry, topology, reference);
  return geometry;
}

FaceGeometry3D extractHexFaceGeometry3D(const ElementGeometryCache3D& geometry,
                                        int element, int localFace,
                                        int numFaceNodes) {
  if (numFaceNodes < 1) {
    throw std::invalid_argument("extractHexFaceGeometry3D requires numFaceNodes >= 1.");
  }
  if (element < 0 || element >= geometry.faceNodeX.cols()) {
    throw std::out_of_range("extractHexFaceGeometry3D element index out of range.");
  }
  if (localFace < 0 || localFace >= OrthonormalLegendre3D::kNumFaces) {
    throw std::out_of_range("extractHexFaceGeometry3D localFace index out of range.");
  }

  FaceGeometry3D faceGeometry;
  const int rowOffset = localFace * numFaceNodes;
  faceGeometry.x = geometry.faceNodeX.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.y = geometry.faceNodeY.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.z = geometry.faceNodeZ.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.nx = geometry.faceNormalsX.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.ny = geometry.faceNormalsY.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.nz = geometry.faceNormalsZ.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.sJ = geometry.faceJacobians.block(rowOffset, element, numFaceNodes, 1);
  faceGeometry.scaledNormalX = geometry.faceScaledNormalsX.block(
      rowOffset, element, numFaceNodes, 1);
  faceGeometry.scaledNormalY = geometry.faceScaledNormalsY.block(
      rowOffset, element, numFaceNodes, 1);
  faceGeometry.scaledNormalZ = geometry.faceScaledNormalsZ.block(
      rowOffset, element, numFaceNodes, 1);
  return faceGeometry;
}

}  // namespace dgsem
