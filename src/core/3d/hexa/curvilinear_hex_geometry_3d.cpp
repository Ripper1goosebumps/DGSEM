#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"

#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {
namespace {

using MatrixPointers3 = std::array<Eigen::MatrixXd*, 3>;
using ConstMatrixPointers3 = std::array<const Eigen::MatrixXd*, 3>;
using DerivativeMatrixPointers3 =
    std::array<std::array<Eigen::MatrixXd*, 3>, 3>;

void resizeVolume(Eigen::MatrixXd& values, int numNodes, int numElements) {
  values.setZero(numNodes, numElements);
}

void resizeFaces(Eigen::MatrixXd& values, int numFaceRows,
                 int numElements) {
  values.setZero(numFaceRows, numElements);
}

void resizeDerivedGeometry(ElementGeometryCache3D& geometry, int numNodes,
                           int numElements, int numFaceRows) {
  resizeVolume(geometry.xr, numNodes, numElements);
  resizeVolume(geometry.xs, numNodes, numElements);
  resizeVolume(geometry.xt, numNodes, numElements);
  resizeVolume(geometry.yr, numNodes, numElements);
  resizeVolume(geometry.ys, numNodes, numElements);
  resizeVolume(geometry.yt, numNodes, numElements);
  resizeVolume(geometry.zr, numNodes, numElements);
  resizeVolume(geometry.zs, numNodes, numElements);
  resizeVolume(geometry.zt, numNodes, numElements);
  resizeVolume(geometry.jacobian, numNodes, numElements);
  resizeVolume(geometry.rx, numNodes, numElements);
  resizeVolume(geometry.sx, numNodes, numElements);
  resizeVolume(geometry.tx, numNodes, numElements);
  resizeVolume(geometry.ry, numNodes, numElements);
  resizeVolume(geometry.sy, numNodes, numElements);
  resizeVolume(geometry.ty, numNodes, numElements);
  resizeVolume(geometry.rz, numNodes, numElements);
  resizeVolume(geometry.sz, numNodes, numElements);
  resizeVolume(geometry.tz, numNodes, numElements);
  resizeVolume(geometry.ja1x, numNodes, numElements);
  resizeVolume(geometry.ja1y, numNodes, numElements);
  resizeVolume(geometry.ja1z, numNodes, numElements);
  resizeVolume(geometry.ja2x, numNodes, numElements);
  resizeVolume(geometry.ja2y, numNodes, numElements);
  resizeVolume(geometry.ja2z, numNodes, numElements);
  resizeVolume(geometry.ja3x, numNodes, numElements);
  resizeVolume(geometry.ja3y, numNodes, numElements);
  resizeVolume(geometry.ja3z, numNodes, numElements);
  resizeFaces(geometry.faceNodeX, numFaceRows, numElements);
  resizeFaces(geometry.faceNodeY, numFaceRows, numElements);
  resizeFaces(geometry.faceNodeZ, numFaceRows, numElements);
  resizeFaces(geometry.faceNormalsX, numFaceRows, numElements);
  resizeFaces(geometry.faceNormalsY, numFaceRows, numElements);
  resizeFaces(geometry.faceNormalsZ, numFaceRows, numElements);
  resizeFaces(geometry.faceJacobians, numFaceRows, numElements);
  resizeFaces(geometry.faceScaledNormalsX, numFaceRows, numElements);
  resizeFaces(geometry.faceScaledNormalsY, numFaceRows, numElements);
  resizeFaces(geometry.faceScaledNormalsZ, numFaceRows, numElements);
}

void validateCoordinates(const ElementGeometryCache3D& geometry,
                         int numNodes) {
  if (geometry.x.rows() != numNodes || geometry.x.cols() < 1 ||
      geometry.y.rows() != numNodes ||
      geometry.y.cols() != geometry.x.cols() ||
      geometry.z.rows() != numNodes ||
      geometry.z.cols() != geometry.x.cols() ||
      !geometry.x.allFinite() || !geometry.y.allFinite() ||
      !geometry.z.allFinite()) {
    throw std::invalid_argument(
        "CurvilinearHexGeometry3D requires compatible, non-empty, finite "
        "nodal coordinate arrays.");
  }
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
      throw std::out_of_range("Unknown curvilinear hexahedron local face.");
  }
}

Eigen::MatrixXd interpolationMatrix(const Eigen::VectorXd& sourceNodes,
                                    const Eigen::VectorXd& targetNodes) {
  const int sourceSize = static_cast<int>(sourceNodes.size());
  const int targetSize = static_cast<int>(targetNodes.size());
  Eigen::VectorXd barycentricWeights(sourceSize);
  for (int source = 0; source < sourceSize; ++source) {
    double product = 1.0;
    for (int other = 0; other < sourceSize; ++other) {
      if (other != source) {
        product *= sourceNodes(source) - sourceNodes(other);
      }
    }
    barycentricWeights(source) = 1.0 / product;
  }

  Eigen::MatrixXd interpolation(targetSize, sourceSize);
  for (int target = 0; target < targetSize; ++target) {
    int coincident = -1;
    for (int source = 0; source < sourceSize; ++source) {
      if (targetNodes(target) == sourceNodes(source)) {
        coincident = source;
        break;
      }
    }
    if (coincident >= 0) {
      interpolation.row(target).setZero();
      interpolation(target, coincident) = 1.0;
      continue;
    }
    double denominator = 0.0;
    for (int source = 0; source < sourceSize; ++source) {
      const double value = barycentricWeights(source) /
                           (targetNodes(target) - sourceNodes(source));
      interpolation(target, source) = value;
      denominator += value;
    }
    interpolation.row(target) /= denominator;
  }
  return interpolation;
}

Eigen::MatrixXd tensorInterpolate(
    const Eigen::MatrixXd& source,
    const OrthonormalLegendre3D& sourceReference,
    const OrthonormalLegendre3D& targetReference) {
  if (source.rows() != sourceReference.numNodes() || source.cols() < 1 ||
      !source.allFinite()) {
    throw std::invalid_argument(
        "Curvilinear geometry interpolation requires finite source data.");
  }
  if (sourceReference.degree() == targetReference.degree()) {
    return source;
  }

  const int ng = sourceReference.numNodes1D();
  const int ns = targetReference.numNodes1D();
  const Eigen::MatrixXd interpolation = interpolationMatrix(
      sourceReference.nodes1D(), targetReference.nodes1D());
  Eigen::MatrixXd target(targetReference.numNodes(), source.cols());
  for (int element = 0; element < source.cols(); ++element) {
    std::vector<double> stageR(static_cast<std::size_t>(ns * ng * ng));
    std::vector<double> stageS(static_cast<std::size_t>(ns * ns * ng));
    const auto rIndex = [=](int i, int j, int k) {
      return i + ns * (j + ng * k);
    };
    const auto sIndex = [=](int i, int j, int k) {
      return i + ns * (j + ns * k);
    };
    for (int k = 0; k < ng; ++k) {
      for (int j = 0; j < ng; ++j) {
        for (int i = 0; i < ns; ++i) {
          double value = 0.0;
          for (int q = 0; q < ng; ++q) {
            value += interpolation(i, q) *
                     source(sourceReference.volumeNodeIndex(q, j, k),
                            element);
          }
          stageR[static_cast<std::size_t>(rIndex(i, j, k))] = value;
        }
      }
    }
    for (int k = 0; k < ng; ++k) {
      for (int j = 0; j < ns; ++j) {
        for (int i = 0; i < ns; ++i) {
          double value = 0.0;
          for (int q = 0; q < ng; ++q) {
            value += interpolation(j, q) *
                     stageR[static_cast<std::size_t>(rIndex(i, q, k))];
          }
          stageS[static_cast<std::size_t>(sIndex(i, j, k))] = value;
        }
      }
    }
    for (int k = 0; k < ns; ++k) {
      for (int j = 0; j < ns; ++j) {
        for (int i = 0; i < ns; ++i) {
          double value = 0.0;
          for (int q = 0; q < ng; ++q) {
            value += interpolation(k, q) *
                     stageS[static_cast<std::size_t>(sIndex(i, j, q))];
          }
          target(targetReference.volumeNodeIndex(i, j, k), element) = value;
        }
      }
    }
  }
  return target;
}

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument(
      "Curvilinear face metric synchronization could not find a local face.");
}

Eigen::Vector3d storedScaledNormal(const ElementGeometryCache3D& geometry,
                                   int faceRow, int element) {
  return {geometry.faceScaledNormalsX(faceRow, element),
          geometry.faceScaledNormalsY(faceRow, element),
          geometry.faceScaledNormalsZ(faceRow, element)};
}

void assignScaledNormal(ElementGeometryCache3D& geometry, int faceRow,
                        int element, const Eigen::Vector3d& scaledNormal) {
  const double surfaceJacobian = scaledNormal.norm();
  if (!scaledNormal.allFinite() || !std::isfinite(surfaceJacobian) ||
      !(surfaceJacobian > 0.0)) {
    throw std::invalid_argument(
        "Conforming face synchronization requires a finite nonzero metric.");
  }
  const Eigen::Vector3d normal = scaledNormal / surfaceJacobian;
  geometry.faceScaledNormalsX(faceRow, element) = scaledNormal.x();
  geometry.faceScaledNormalsY(faceRow, element) = scaledNormal.y();
  geometry.faceScaledNormalsZ(faceRow, element) = scaledNormal.z();
  geometry.faceNormalsX(faceRow, element) = normal.x();
  geometry.faceNormalsY(faceRow, element) = normal.y();
  geometry.faceNormalsZ(faceRow, element) = normal.z();
  geometry.faceJacobians(faceRow, element) = surfaceJacobian;
}

void synchronizeFacePair(ElementGeometryCache3D& geometry,
                         int primaryElement, int primaryLocalFace,
                         int secondaryElement, int secondaryLocalFace,
                         const FacePermutation3D& permutation,
                         const OrthonormalLegendre3D& reference) {
  const int n = reference.numNodes1D();
  const int numFaceNodes = reference.numFaceNodes();
  for (int v = 0; v < n; ++v) {
    for (int u = 0; u < n; ++u) {
      const int primaryNode = reference.faceLocalNodeIndex(u, v);
      const int secondaryNode =
          permutation.matchedSecondaryNode(u, v, n);
      const int primaryRow = primaryLocalFace * numFaceNodes + primaryNode;
      const int secondaryRow =
          secondaryLocalFace * numFaceNodes + secondaryNode;
      const Eigen::Vector3d common =
          storedScaledNormal(geometry, primaryRow, primaryElement);
      assignScaledNormal(geometry, primaryRow, primaryElement, common);
      assignScaledNormal(geometry, secondaryRow, secondaryElement, -common);
    }
  }
}

}  // namespace

ElementGeometryCache3D buildCurvilinearHexGeometry3D(
    const Eigen::MatrixXd& x, const Eigen::MatrixXd& y,
    const Eigen::MatrixXd& z,
    const OrthonormalLegendre3D& reference) {
  ElementGeometryCache3D geometry;
  geometry.x = x;
  geometry.y = y;
  geometry.z = z;
  rebuildDiscreteCurvilinearMetricTerms3D(geometry, reference);
  return geometry;
}

ElementGeometryCache3D buildCurvilinearHexGeometry3D(
    const Eigen::MatrixXd& geometryX,
    const Eigen::MatrixXd& geometryY,
    const Eigen::MatrixXd& geometryZ,
    const OrthonormalLegendre3D& geometryReference,
    const OrthonormalLegendre3D& solutionReference) {
  if (geometryX.rows() != geometryReference.numNodes() ||
      geometryY.rows() != geometryReference.numNodes() ||
      geometryZ.rows() != geometryReference.numNodes() ||
      geometryY.cols() != geometryX.cols() ||
      geometryZ.cols() != geometryX.cols()) {
    throw std::invalid_argument(
        "Curvilinear geometry/source-reference dimensions do not match.");
  }
  return buildCurvilinearHexGeometry3D(
      tensorInterpolate(geometryX, geometryReference, solutionReference),
      tensorInterpolate(geometryY, geometryReference, solutionReference),
      tensorInterpolate(geometryZ, geometryReference, solutionReference),
      solutionReference);
}

void rebuildDiscreteCurvilinearMetricTerms3D(
    ElementGeometryCache3D& geometry,
    const OrthonormalLegendre3D& reference) {
  const int numNodes = reference.numNodes();
  const int numFaceNodes = reference.numFaceNodes();
  const int numFaceRows =
      OrthonormalLegendre3D::kNumFaces * numFaceNodes;
  validateCoordinates(geometry, numNodes);
  const int numElements = static_cast<int>(geometry.x.cols());
  resizeDerivedGeometry(geometry, numNodes, numElements, numFaceRows);

  // The invariant-curl metric formula is analytically translation invariant.
  // Centering each element before applying it avoids subtracting products
  // containing a large absolute coordinate and a small element derivative.
  // This matters for fine affine-rotated meshes and also makes the metric
  // reconstruction less sensitive to compiler floating-point contraction.
  std::array<Eigen::MatrixXd, 3> metricCoordinates = {
      geometry.x, geometry.y, geometry.z};
  for (Eigen::MatrixXd& coordinate : metricCoordinates) {
    for (int element = 0; element < numElements; ++element) {
      // Evaluate the centroid before mutating the column. Keeping the mean as
      // a lazy Eigen expression would make it change during the in-place
      // subtraction and destroys translation invariance for large offsets.
      const double centroid = coordinate.col(element).mean();
      coordinate.col(element).array() -= centroid;
    }
  }
  MatrixPointers3 coordinates = {&metricCoordinates[0],
                                 &metricCoordinates[1],
                                 &metricCoordinates[2]};
  DerivativeMatrixPointers3 coordinateDerivatives = {{
      {{&geometry.xr, &geometry.xs, &geometry.xt}},
      {{&geometry.yr, &geometry.ys, &geometry.yt}},
      {{&geometry.zr, &geometry.zs, &geometry.zt}},
  }};
  std::array<std::array<Eigen::MatrixXd*, 3>, 3> contravariant = {{
      {{&geometry.ja1x, &geometry.ja1y, &geometry.ja1z}},
      {{&geometry.ja2x, &geometry.ja2y, &geometry.ja2z}},
      {{&geometry.ja3x, &geometry.ja3y, &geometry.ja3z}},
  }};

  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& derivative =
      reference.differentiationMatrix1D();
  for (int element = 0; element < numElements; ++element) {
    for (int k = 0; k < n; ++k) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          for (int component = 0; component < 3; ++component) {
            double derivativeR = 0.0;
            double derivativeS = 0.0;
            double derivativeT = 0.0;
            for (int q = 0; q < n; ++q) {
              derivativeR += derivative(i, q) *
                  (*coordinates[component])(
                      reference.volumeNodeIndex(q, j, k), element);
              derivativeS += derivative(j, q) *
                  (*coordinates[component])(
                      reference.volumeNodeIndex(i, q, k), element);
              derivativeT += derivative(k, q) *
                  (*coordinates[component])(
                      reference.volumeNodeIndex(i, j, q), element);
            }
            (*coordinateDerivatives[component][0])(node, element) =
                derivativeR;
            (*coordinateDerivatives[component][1])(node, element) =
                derivativeS;
            (*coordinateDerivatives[component][2])(node, element) =
                derivativeT;
          }
        }
      }
    }
  }

  // Kopriva invariant curl form:
  // Ja^i_n = 1/2 (curl(X_m grad(X_l) - X_l grad(X_m)))_i,
  // where (n, m, l) is cyclic. Since the tensor-product derivative
  // operators commute, div(Ja) is discretely zero up to roundoff.
  for (int element = 0; element < numElements; ++element) {
    for (int k = 0; k < n; ++k) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          for (int component = 0; component < 3; ++component) {
            const int m = (component + 1) % 3;
            const int l = (component + 2) % 3;
            double ja1 = 0.0;
            double ja2 = 0.0;
            double ja3 = 0.0;
            for (int q = 0; q < n; ++q) {
              const int nodeR = reference.volumeNodeIndex(q, j, k);
              const int nodeS = reference.volumeNodeIndex(i, q, k);
              const int nodeT = reference.volumeNodeIndex(i, j, q);

              const double potentialTOnS =
                  (*coordinates[m])(nodeS, element) *
                      (*coordinateDerivatives[l][2])(nodeS, element) -
                  (*coordinates[l])(nodeS, element) *
                      (*coordinateDerivatives[m][2])(nodeS, element);
              const double potentialSOnT =
                  (*coordinates[m])(nodeT, element) *
                      (*coordinateDerivatives[l][1])(nodeT, element) -
                  (*coordinates[l])(nodeT, element) *
                      (*coordinateDerivatives[m][1])(nodeT, element);
              ja1 += 0.5 * (derivative(j, q) * potentialTOnS -
                            derivative(k, q) * potentialSOnT);

              const double potentialROnT =
                  (*coordinates[m])(nodeT, element) *
                      (*coordinateDerivatives[l][0])(nodeT, element) -
                  (*coordinates[l])(nodeT, element) *
                      (*coordinateDerivatives[m][0])(nodeT, element);
              const double potentialTOnR =
                  (*coordinates[m])(nodeR, element) *
                      (*coordinateDerivatives[l][2])(nodeR, element) -
                  (*coordinates[l])(nodeR, element) *
                      (*coordinateDerivatives[m][2])(nodeR, element);
              ja2 += 0.5 * (derivative(k, q) * potentialROnT -
                            derivative(i, q) * potentialTOnR);

              const double potentialSOnR =
                  (*coordinates[m])(nodeR, element) *
                      (*coordinateDerivatives[l][1])(nodeR, element) -
                  (*coordinates[l])(nodeR, element) *
                      (*coordinateDerivatives[m][1])(nodeR, element);
              const double potentialROnS =
                  (*coordinates[m])(nodeS, element) *
                      (*coordinateDerivatives[l][0])(nodeS, element) -
                  (*coordinates[l])(nodeS, element) *
                      (*coordinateDerivatives[m][0])(nodeS, element);
              ja3 += 0.5 * (derivative(i, q) * potentialSOnR -
                            derivative(j, q) * potentialROnS);
            }
            (*contravariant[0][component])(node, element) = ja1;
            (*contravariant[1][component])(node, element) = ja2;
            (*contravariant[2][component])(node, element) = ja3;
          }

          const Eigen::Vector3d derivativeR(
              geometry.xr(node, element), geometry.yr(node, element),
              geometry.zr(node, element));
          const Eigen::Vector3d derivativeS(
              geometry.xs(node, element), geometry.ys(node, element),
              geometry.zs(node, element));
          const Eigen::Vector3d derivativeT(
              geometry.xt(node, element), geometry.yt(node, element),
              geometry.zt(node, element));
          const double jacobian =
              derivativeR.dot(derivativeS.cross(derivativeT));
          if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
            std::ostringstream message;
            message << "CurvilinearHexGeometry3D requires positive finite "
                       "Jacobians (element="
                    << element << ", node=" << node << ", J=" << jacobian
                    << ").";
            throw std::invalid_argument(message.str());
          }
          geometry.jacobian(node, element) = jacobian;
          geometry.rx(node, element) = geometry.ja1x(node, element) / jacobian;
          geometry.ry(node, element) = geometry.ja1y(node, element) / jacobian;
          geometry.rz(node, element) = geometry.ja1z(node, element) / jacobian;
          geometry.sx(node, element) = geometry.ja2x(node, element) / jacobian;
          geometry.sy(node, element) = geometry.ja2y(node, element) / jacobian;
          geometry.sz(node, element) = geometry.ja2z(node, element) / jacobian;
          geometry.tx(node, element) = geometry.ja3x(node, element) / jacobian;
          geometry.ty(node, element) = geometry.ja3y(node, element) / jacobian;
          geometry.tz(node, element) = geometry.ja3z(node, element) / jacobian;
        }
      }
    }
  }

  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  for (int element = 0; element < numElements; ++element) {
    for (int localFace = 0;
         localFace < OrthonormalLegendre3D::kNumFaces; ++localFace) {
      for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
        const int faceRow = localFace * numFaceNodes + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        geometry.faceNodeX(faceRow, element) =
            geometry.x(volumeNode, element);
        geometry.faceNodeY(faceRow, element) =
            geometry.y(volumeNode, element);
        geometry.faceNodeZ(faceRow, element) =
            geometry.z(volumeNode, element);
        const Eigen::Vector3d scaledNormal =
            scaledFaceNormal(geometry, volumeNode, element, localFace);
        const double surfaceJacobian = scaledNormal.norm();
        if (!scaledNormal.allFinite() ||
            !std::isfinite(surfaceJacobian) || !(surfaceJacobian > 0.0)) {
          throw std::invalid_argument(
              "CurvilinearHexGeometry3D has a degenerate face metric.");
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
}

void synchronizeConformingFaceMetrics3D(
    ElementGeometryCache3D& geometry, const MeshTopology3D& topology,
    const OrthonormalLegendre3D& reference) {
  if (geometry.faceScaledNormalsX.rows() !=
          OrthonormalLegendre3D::kNumFaces * reference.numFaceNodes() ||
      geometry.faceScaledNormalsX.cols() != topology.numElements) {
    throw std::invalid_argument(
        "Conforming face synchronization geometry/topology mismatch.");
  }
  for (int face = 0; face < topology.numFaces; ++face) {
    const int primaryElement = topology.faceToElement(0, face);
    const int secondaryElement = topology.faceToElement(1, face);
    if (primaryElement < 0 || secondaryElement < 0) {
      continue;
    }
    synchronizeFacePair(
        geometry, primaryElement,
        findLocalFace(topology, primaryElement, face), secondaryElement,
        findLocalFace(topology, secondaryElement, face),
        topology.faceSecondaryPermutations[face], reference);
  }
  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    synchronizeFacePair(geometry, pair.primaryElement,
                        pair.primaryLocalFace, pair.secondaryElement,
                        pair.secondaryLocalFace,
                        pair.secondaryPermutation, reference);
  }
}

double maxDiscreteMetricIdentityResidual3D(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh) {
  if (mesh.numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "3D metric identity check mesh/reference shape mismatch.");
  }
  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& derivative =
      reference.differentiationMatrix1D();
  const std::array<ConstMatrixPointers3, 3> contravariant = {{
      {{&mesh.ja1x(), &mesh.ja1y(), &mesh.ja1z()}},
      {{&mesh.ja2x(), &mesh.ja2y(), &mesh.ja2z()}},
      {{&mesh.ja3x(), &mesh.ja3y(), &mesh.ja3z()}},
  }};

  double maximum = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int component = 0; component < 3; ++component) {
      for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
          for (int i = 0; i < n; ++i) {
            double residual = 0.0;
            for (int q = 0; q < n; ++q) {
              residual += derivative(i, q) *
                              (*contravariant[0][component])(
                                  reference.volumeNodeIndex(q, j, k),
                                  element) +
                          derivative(j, q) *
                              (*contravariant[1][component])(
                                  reference.volumeNodeIndex(i, q, k),
                                  element) +
                          derivative(k, q) *
                              (*contravariant[2][component])(
                                  reference.volumeNodeIndex(i, j, q),
                                  element);
            }
            maximum = std::max(maximum, std::abs(residual));
          }
        }
      }
    }
  }
  return maximum;
}

}  // namespace dgsem
