#include "dgsem/core/3d/hexa/unstructured_hex_mesh_3d.hpp"

#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"
#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) return localFace;
  }
  throw std::invalid_argument(
      "Unstructured hex topology does not cover every element face.");
}

Eigen::Vector3d geometryPoint(const ElementGeometryCache3D& geometry,
                              int node, int element) {
  return {geometry.x(node, element), geometry.y(node, element),
          geometry.z(node, element)};
}

bool pointsNear(const Eigen::Vector3d& first, const Eigen::Vector3d& second,
                double tolerance) {
  const double coordinateScale =
      std::max(first.cwiseAbs().maxCoeff(), second.cwiseAbs().maxCoeff());
  const double scale = std::max(1.0, coordinateScale);
  const double roundoff =
      64.0 * std::numeric_limits<double>::epsilon() * coordinateScale;
  return (first - second).cwiseAbs().maxCoeff() <=
         tolerance * scale + roundoff;
}

void validateSourceCorners(const MeshTopology3D& topology,
                           const Eigen::MatrixXd& x,
                           const Eigen::MatrixXd& y,
                           const Eigen::MatrixXd& z,
                           const OrthonormalLegendre3D& reference,
                           double tolerance) {
  const int last = reference.numNodes1D() - 1;
  const std::array<std::array<int, 3>, 8> coordinates{{
      {{0, 0, 0}}, {{last, 0, 0}}, {{last, last, 0}}, {{0, last, 0}},
      {{0, 0, last}}, {{last, 0, last}}, {{last, last, last}},
      {{0, last, last}},
  }};
  for (int element = 0; element < topology.numElements; ++element) {
    for (int corner = 0; corner < 8; ++corner) {
      const auto& index = coordinates[static_cast<std::size_t>(corner)];
      const int volumeNode = reference.volumeNodeIndex(
          index[0], index[1], index[2]);
      const int topologyNode = topology.elementToNode(corner, element);
      const Eigen::Vector3d source(x(volumeNode, element),
                                   y(volumeNode, element),
                                   z(volumeNode, element));
      const Eigen::Vector3d stored(topology.nodeX(topologyNode),
                                   topology.nodeY(topologyNode),
                                   topology.nodeZ(topologyNode));
      if (!source.allFinite() || !pointsNear(source, stored, tolerance)) {
        throw std::invalid_argument(
            "External high-order geometry corner disagrees with topology.");
      }
    }
  }
}

void validateConformingCoordinates(
    const MeshTopology3D& topology, const ElementGeometryCache3D& geometry,
    const OrthonormalLegendre3D& reference, double tolerance) {
  const int n = reference.numNodes1D();
  const int numFaceNodes = reference.numFaceNodes();
  const Eigen::MatrixXi& faceNodes = reference.faceNodeIndices();
  for (int face = 0; face < topology.numFaces; ++face) {
    const int primary = topology.faceToElement(0, face);
    const int secondary = topology.faceToElement(1, face);
    if (primary < 0 || secondary < 0) continue;
    const int primaryLocalFace = findLocalFace(topology, primary, face);
    const int secondaryLocalFace = findLocalFace(topology, secondary, face);
    const FacePermutation3D& permutation =
        topology.faceSecondaryPermutations[static_cast<std::size_t>(face)];
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryFaceNode = reference.faceLocalNodeIndex(u, v);
        const int secondaryFaceNode =
            permutation.matchedSecondaryNode(u, v, n);
        const Eigen::Vector3d first = geometryPoint(
            geometry, faceNodes(primaryLocalFace, primaryFaceNode), primary);
        const Eigen::Vector3d second = geometryPoint(
            geometry, faceNodes(secondaryLocalFace, secondaryFaceNode),
            secondary);
        if (!pointsNear(first, second, tolerance)) {
          throw std::invalid_argument(
              "External high-order hexahedra have mismatched conforming "
              "face coordinates.");
        }
      }
    }
  }
  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryFaceNode = reference.faceLocalNodeIndex(u, v);
        const int secondaryFaceNode =
            pair.secondaryPermutation.matchedSecondaryNode(u, v, n);
        const Eigen::Vector3d first = geometryPoint(
            geometry,
            faceNodes(pair.primaryLocalFace, primaryFaceNode),
            pair.primaryElement) + pair.translation;
        const Eigen::Vector3d second = geometryPoint(
            geometry,
            faceNodes(pair.secondaryLocalFace, secondaryFaceNode),
            pair.secondaryElement);
        if (!pointsNear(first, second, tolerance)) {
          throw std::invalid_argument(
              "External high-order periodic faces do not match their "
              "declared translation.");
        }
      }
    }
  }
  (void)numFaceNodes;
}

}  // namespace

UnstructuredHexMesh3D::UnstructuredHexMesh3D(
    const std::vector<MeshPoint3D>& points,
    const std::vector<HexElementNodes3D>& elements,
    const std::vector<HexBoundaryFace3D>& boundaryFaces,
    const OrthonormalLegendre3D& reference)
    : UnstructuredHexMesh3D(
          UnstructuredHexTopologyBuilder3D::build(
              points, elements, boundaryFaces, reference.numFaceNodes()),
          reference) {}

UnstructuredHexMesh3D::UnstructuredHexMesh3D(
    MeshTopology3D topology, const OrthonormalLegendre3D& reference)
    : geometryDegree_(1),
      numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      topology_(std::move(topology)) {
  validateTopology();
  geometry_ = buildStraightSidedHexGeometry3D(topology_, reference);
}

UnstructuredHexMesh3D::UnstructuredHexMesh3D(
    MeshTopology3D topology, const Eigen::MatrixXd& geometryX,
    const Eigen::MatrixXd& geometryY, const Eigen::MatrixXd& geometryZ,
    const OrthonormalLegendre3D& geometryReference,
    const OrthonormalLegendre3D& solutionReference,
    double faceCoordinateTolerance)
    : geometryDegree_(geometryReference.degree()),
      numNodesPerElement_(solutionReference.numNodes()),
      numFaceNodes_(solutionReference.numFaceNodes()),
      topology_(std::move(topology)) {
  if (!std::isfinite(faceCoordinateTolerance) ||
      !(faceCoordinateTolerance > 0.0)) {
    throw std::invalid_argument(
        "External face-coordinate tolerance must be positive.");
  }
  topology_.numFaceNodes = solutionReference.numFaceNodes();
  validateTopology();
  if (geometryX.rows() != geometryReference.numNodes() ||
      geometryX.cols() != topology_.numElements ||
      geometryY.rows() != geometryReference.numNodes() ||
      geometryY.cols() != topology_.numElements ||
      geometryZ.rows() != geometryReference.numNodes() ||
      geometryZ.cols() != topology_.numElements) {
    throw std::invalid_argument(
        "External high-order geometry array dimensions are inconsistent.");
  }
  validateSourceCorners(topology_, geometryX, geometryY, geometryZ,
                        geometryReference, faceCoordinateTolerance);
  geometry_ = buildCurvilinearHexGeometry3D(
      geometryX, geometryY, geometryZ, geometryReference,
      solutionReference);
  validateConformingCoordinates(topology_, geometry_, solutionReference,
                                faceCoordinateTolerance);
  synchronizeConformingFaceMetrics3D(geometry_, topology_,
                                     solutionReference);
}

FaceGeometry3D UnstructuredHexMesh3D::faceGeometry(
    int element, int localFace) const {
  return extractHexFaceGeometry3D(geometry_, element, localFace,
                                  numFaceNodes_);
}

void UnstructuredHexMesh3D::validateTopology() const {
  if (topology_.numElements < 1 || topology_.numGlobalNodes < 8 ||
      topology_.numFaces < 6) {
    throw std::invalid_argument(
        "UnstructuredHexMesh3D requires a nonempty hexahedron topology.");
  }
  if (topology_.numFacesPerElement != OrthonormalLegendre3D::kNumFaces ||
      topology_.numFaceNodes != numFaceNodes_) {
    throw std::invalid_argument(
        "UnstructuredHexMesh3D topology/reference dimensions mismatch.");
  }
  if (topology_.elementToNode.rows() != 8 ||
      topology_.elementToNode.cols() != topology_.numElements ||
      topology_.elementToFace.rows() != topology_.numFacesPerElement ||
      topology_.elementToFace.cols() != topology_.numElements ||
      topology_.faceToNode.rows() != 4 ||
      topology_.faceToNode.cols() != topology_.numFaces ||
      topology_.faceToElement.rows() != 2 ||
      topology_.faceToElement.cols() != topology_.numFaces ||
      static_cast<int>(topology_.faceBoundaryNames.size()) !=
          topology_.numFaces ||
      static_cast<int>(topology_.faceSecondaryPermutations.size()) !=
          topology_.numFaces) {
    throw std::invalid_argument(
        "UnstructuredHexMesh3D topology array shape mismatch.");
  }
  if ((!topology_.globalNodeIds.empty() &&
       static_cast<int>(topology_.globalNodeIds.size()) !=
           topology_.numGlobalNodes) ||
      (!topology_.globalElementIds.empty() &&
       static_cast<int>(topology_.globalElementIds.size()) !=
           topology_.numElements) ||
      (!topology_.globalFaceIds.empty() &&
       static_cast<int>(topology_.globalFaceIds.size()) !=
           topology_.numFaces)) {
    throw std::invalid_argument(
        "External persistent-id array size does not match topology.");
  }
  for (int element = 0; element < topology_.numElements; ++element) {
    for (int localFace = 0; localFace < topology_.numFacesPerElement;
         ++localFace) {
      const int face = topology_.elementToFace(localFace, element);
      if (face < 0 || face >= topology_.numFaces) {
        throw std::invalid_argument(
            "UnstructuredHexMesh3D has an uncovered element face.");
      }
    }
  }
}

}  // namespace dgsem
