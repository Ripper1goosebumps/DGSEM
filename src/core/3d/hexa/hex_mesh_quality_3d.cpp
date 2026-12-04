#include "dgsem/core/3d/hexa/hex_mesh_quality_3d.hpp"

#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <unordered_set>

namespace dgsem {
namespace {

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) return localFace;
  }
  throw std::invalid_argument(
      "Mesh quality analysis could not find an element-local face.");
}

Eigen::Vector3d facePoint(const Mesh3D& mesh, int element, int localFace,
                          int faceNode) {
  const int row = localFace * mesh.numFaceNodes() + faceNode;
  return {mesh.faceNodeX()(row, element), mesh.faceNodeY()(row, element),
          mesh.faceNodeZ()(row, element)};
}

}  // namespace

HexMeshQualityReport3D analyzeHexMeshQuality3D(
    const Mesh3D& mesh, const OrthonormalLegendre3D& reference) {
  if (mesh.numNodesPerElement() != reference.numNodes() ||
      mesh.numFaceNodes() != reference.numFaceNodes()) {
    throw std::invalid_argument(
        "Hex mesh quality reference/mesh dimensions mismatch.");
  }
  HexMeshQualityReport3D report;
  report.numElements = mesh.numElements();
  report.numFaces = mesh.numFaces();
  report.numPeriodicPairs =
      static_cast<int>(mesh.topology().periodicFacePairs.size());
  report.minimumJacobian = std::numeric_limits<double>::infinity();
  report.maximumJacobian = -std::numeric_limits<double>::infinity();
  report.minimumScale = std::numeric_limits<double>::infinity();
  report.maximumAspectRatio = 0.0;

  std::unordered_set<int> invalidElements;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double jacobian = mesh.jacobians()(node, element);
      report.minimumJacobian = std::min(report.minimumJacobian, jacobian);
      report.maximumJacobian = std::max(report.maximumJacobian, jacobian);
      if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
        ++report.numNonPositiveJacobianNodes;
        invalidElements.insert(element);
      }
      Eigen::Matrix3d derivative;
      derivative << mesh.xr()(node, element), mesh.xs()(node, element),
          mesh.xt()(node, element), mesh.yr()(node, element),
          mesh.ys()(node, element), mesh.yt()(node, element),
          mesh.zr()(node, element), mesh.zs()(node, element),
          mesh.zt()(node, element);
      const Eigen::Vector3d singularValues =
          derivative.jacobiSvd().singularValues();
      const double maximum = singularValues.maxCoeff();
      const double minimum = singularValues.minCoeff();
      report.minimumScale = std::min(report.minimumScale, 2.0 * minimum);
      report.maximumAspectRatio = std::max(
          report.maximumAspectRatio,
          minimum > 0.0 ? maximum / minimum
                        : std::numeric_limits<double>::infinity());
    }
  }
  report.nonPositiveJacobianElements.assign(invalidElements.begin(),
                                             invalidElements.end());
  std::sort(report.nonPositiveJacobianElements.begin(),
            report.nonPositiveJacobianElements.end());

  const MeshTopology3D& topology = mesh.topology();
  const int n = reference.numNodes1D();
  for (int face = 0; face < topology.numFaces; ++face) {
    const int primary = topology.faceToElement(0, face);
    const int secondary = topology.faceToElement(1, face);
    if (primary >= 0 && secondary >= 0) {
      ++report.numInteriorFaces;
      const int primaryLocalFace = findLocalFace(topology, primary, face);
      const int secondaryLocalFace = findLocalFace(topology, secondary, face);
      const FacePermutation3D& permutation =
          topology.faceSecondaryPermutations[static_cast<std::size_t>(face)];
      for (int v = 0; v < n; ++v) {
        for (int u = 0; u < n; ++u) {
          const int primaryNode = reference.faceLocalNodeIndex(u, v);
          const int secondaryNode =
              permutation.matchedSecondaryNode(u, v, n);
          report.maximumConformingFaceMismatch = std::max(
              report.maximumConformingFaceMismatch,
              (facePoint(mesh, primary, primaryLocalFace, primaryNode) -
               facePoint(mesh, secondary, secondaryLocalFace, secondaryNode))
                  .norm());
        }
      }
    } else {
      ++report.numBoundaryFaces;
    }
  }
  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryNode = reference.faceLocalNodeIndex(u, v);
        const int secondaryNode =
            pair.secondaryPermutation.matchedSecondaryNode(u, v, n);
        report.maximumPeriodicFaceMismatch = std::max(
            report.maximumPeriodicFaceMismatch,
            (facePoint(mesh, pair.primaryElement, pair.primaryLocalFace,
                       primaryNode) +
             pair.translation -
             facePoint(mesh, pair.secondaryElement, pair.secondaryLocalFace,
                       secondaryNode))
                .norm());
      }
    }
  }
  report.metricIdentityResidual =
      maxDiscreteMetricIdentityResidual3D(reference, mesh);
  return report;
}

void writeHexMeshQualityReport3D(std::ostream& output,
                                 const HexMeshQualityReport3D& report) {
  output << std::scientific << std::setprecision(6)
         << "Elements                  : " << report.numElements << '\n'
         << "Faces                     : " << report.numFaces << " (interior="
         << report.numInteriorFaces << ", boundary="
         << report.numBoundaryFaces << ")\n"
         << "Periodic face pairs       : " << report.numPeriodicPairs << '\n'
         << "Jacobian range            : [" << report.minimumJacobian << ", "
         << report.maximumJacobian << "]\n"
         << "Non-positive J nodes      : "
         << report.numNonPositiveJacobianNodes << '\n'
         << "Minimum physical scale    : " << report.minimumScale << '\n'
         << "Maximum aspect ratio      : " << report.maximumAspectRatio << '\n'
         << "Conforming face mismatch  : "
         << report.maximumConformingFaceMismatch << '\n'
         << "Periodic face mismatch    : "
         << report.maximumPeriodicFaceMismatch << '\n'
         << "Metric identity residual  : "
         << report.metricIdentityResidual << '\n';
}

}  // namespace dgsem
