#include "dgsem/core/3d/hexa/curvilinear_hex_mesh_3d.hpp"

#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

double logicalCoordinate(int cell, int numCells, double referenceNode) {
  const double left =
      -1.0 + 2.0 * static_cast<double>(cell) / static_cast<double>(numCells);
  const double right = -1.0 +
      2.0 * static_cast<double>(cell + 1) / static_cast<double>(numCells);
  return 0.5 * ((1.0 - referenceNode) * left +
                (1.0 + referenceNode) * right);
}

int elementIndex(int i, int j, int k, int numElementsX,
                 int numElementsY) {
  return i + numElementsX * (j + numElementsY * k);
}

Eigen::Vector3d mappedPoint(const CurvilinearHexMapping3D& mapping,
                            double xi, double eta, double zeta) {
  const Eigen::Vector3d result = mapping(xi, eta, zeta);
  if (!result.allFinite()) {
    throw std::invalid_argument(
        "CurvilinearHexMesh3D mapping must return finite coordinates.");
  }
  return result;
}

Eigen::Vector3d geometryPoint(const ElementGeometryCache3D& geometry,
                              int node, int element) {
  return {geometry.x(node, element), geometry.y(node, element),
          geometry.z(node, element)};
}

void updateAndValidatePeriodicTranslations(
    MeshTopology3D& topology, const ElementGeometryCache3D& geometry,
    const OrthonormalLegendre3D& reference) {
  const int n = reference.numNodes1D();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  constexpr double tolerance = 3.0e-11;

  for (PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    const int primaryVolumeNode =
        faceNodeIndices(pair.primaryLocalFace, 0);
    const int firstSecondaryFaceNode =
        pair.secondaryPermutation.matchedSecondaryNode(0, 0, n);
    const int secondaryVolumeNode =
        faceNodeIndices(pair.secondaryLocalFace, firstSecondaryFaceNode);
    pair.translation =
        geometryPoint(geometry, secondaryVolumeNode, pair.secondaryElement) -
        geometryPoint(geometry, primaryVolumeNode, pair.primaryElement);

    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryFaceNode = reference.faceLocalNodeIndex(u, v);
        const int secondaryFaceNode =
            pair.secondaryPermutation.matchedSecondaryNode(u, v, n);
        const int primaryNode =
            faceNodeIndices(pair.primaryLocalFace, primaryFaceNode);
        const int secondaryNode =
            faceNodeIndices(pair.secondaryLocalFace, secondaryFaceNode);
        const Eigen::Vector3d primaryCoordinate =
            geometryPoint(geometry, primaryNode, pair.primaryElement);
        const Eigen::Vector3d secondaryCoordinate =
            geometryPoint(geometry, secondaryNode, pair.secondaryElement);
        const Eigen::Vector3d actualTranslation =
            secondaryCoordinate - primaryCoordinate;
        const double scale = std::max(
            {1.0, pair.translation.cwiseAbs().maxCoeff(),
             actualTranslation.cwiseAbs().maxCoeff()});
        const double coordinateScale = std::max(
            primaryCoordinate.cwiseAbs().maxCoeff(),
            secondaryCoordinate.cwiseAbs().maxCoeff());
        const double roundoffAllowance =
            64.0 * std::numeric_limits<double>::epsilon() * coordinateScale;
        if ((actualTranslation - pair.translation).cwiseAbs().maxCoeff() >
            tolerance * scale + roundoffAllowance) {
          throw std::invalid_argument(
              "CurvilinearHexMesh3D periodic faces must differ by a "
              "constant physical translation.");
        }
      }
    }
  }
}

}  // namespace

CurvilinearHexMesh3D::CurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    CurvilinearHexMapping3D mapping,
    CartesianPeriodicFaces3D periodicFaces)
    : CurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ, reference, reference,
          std::move(mapping), periodicFaces) {}

CurvilinearHexMesh3D::CurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& solutionReference,
    const OrthonormalLegendre3D& geometryReference,
    CurvilinearHexMapping3D mapping,
    CartesianPeriodicFaces3D periodicFaces)
    : numElementsX_(numElementsX),
      numElementsY_(numElementsY),
      numElementsZ_(numElementsZ),
      geometryDegree_(geometryReference.degree()),
      numNodesPerElement_(solutionReference.numNodes()),
      numFaceNodes_(solutionReference.numFaceNodes()),
      mapping_(std::move(mapping)),
      periodicFaces_(periodicFaces) {
  if (!mapping_) {
    throw std::invalid_argument(
        "CurvilinearHexMesh3D requires a non-empty mapping.");
  }

  // Reuse the Cartesian topology and periodic-face ordering in logical space.
  // Only nodal/corner coordinates and metric data are mapped to physical
  // space.
  const CartesianHexMesh3D logicalMesh(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, numElementsX_, numElementsY_,
      numElementsZ_, solutionReference, periodicFaces_);
  topology_ = logicalMesh.topology();

  for (int point = 0; point < topology_.numGlobalNodes; ++point) {
    const Eigen::Vector3d physical =
        mappedPoint(mapping_, topology_.nodeX(point), topology_.nodeY(point),
                    topology_.nodeZ(point));
    topology_.nodeX(point) = physical.x();
    topology_.nodeY(point) = physical.y();
    topology_.nodeZ(point) = physical.z();
  }

  Eigen::MatrixXd x(geometryReference.numNodes(), topology_.numElements);
  Eigen::MatrixXd y(geometryReference.numNodes(), topology_.numElements);
  Eigen::MatrixXd z(geometryReference.numNodes(), topology_.numElements);
  for (int cellK = 0; cellK < numElementsZ_; ++cellK) {
    for (int cellJ = 0; cellJ < numElementsY_; ++cellJ) {
      for (int cellI = 0; cellI < numElementsX_; ++cellI) {
        const int element = elementIndex(cellI, cellJ, cellK,
                                         numElementsX_, numElementsY_);
        for (int k = 0; k < geometryReference.numNodes1D(); ++k) {
          for (int j = 0; j < geometryReference.numNodes1D(); ++j) {
            for (int i = 0; i < geometryReference.numNodes1D(); ++i) {
              const int node = geometryReference.volumeNodeIndex(i, j, k);
              const Eigen::Vector3d physical = mappedPoint(
                  mapping_,
                  logicalCoordinate(cellI, numElementsX_,
                                    geometryReference.nodes1D()(i)),
                  logicalCoordinate(cellJ, numElementsY_,
                                    geometryReference.nodes1D()(j)),
                  logicalCoordinate(cellK, numElementsZ_,
                                    geometryReference.nodes1D()(k)));
              x(node, element) = physical.x();
              y(node, element) = physical.y();
              z(node, element) = physical.z();
            }
          }
        }
      }
    }
  }

  geometry_ = buildCurvilinearHexGeometry3D(
      x, y, z, geometryReference, solutionReference);
  synchronizeConformingFaceMetrics3D(geometry_, topology_,
                                     solutionReference);
  updateAndValidatePeriodicTranslations(topology_, geometry_,
                                        solutionReference);
}

int CurvilinearHexMesh3D::numElements() const noexcept {
  return topology_.numElements;
}

int CurvilinearHexMesh3D::numGlobalNodes() const noexcept {
  return topology_.numGlobalNodes;
}

int CurvilinearHexMesh3D::numFaces() const noexcept {
  return topology_.numFaces;
}

FaceGeometry3D CurvilinearHexMesh3D::faceGeometry(int element,
                                                  int localFace) const {
  return extractHexFaceGeometry3D(geometry_, element, localFace,
                                  numFaceNodes_);
}

}  // namespace dgsem
