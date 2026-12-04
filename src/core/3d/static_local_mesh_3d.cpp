#include "dgsem/core/3d/static_local_mesh_3d.hpp"

#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"
#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace dgsem {
namespace {

class LocalHexMesh3D final : public Mesh3D {
 public:
  LocalHexMesh3D(MeshTopology3D topology, ElementGeometryCache3D geometry,
                 int numNodesPerElement, int numFaceNodes)
      : topology_(std::move(topology)),
        geometry_(std::move(geometry)),
        numNodesPerElement_(numNodesPerElement),
        numFaceNodes_(numFaceNodes) {}

  int numElements() const noexcept override { return topology_.numElements; }
  int numGlobalNodes() const noexcept override {
    return topology_.numGlobalNodes;
  }
  int numFaces() const noexcept override { return topology_.numFaces; }
  int numNodesPerElement() const noexcept override {
    return numNodesPerElement_;
  }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override {
    return OrthonormalLegendre3D::kNumFaces;
  }
  const MeshTopology3D& topology() const noexcept override { return topology_; }

#define DGSEM_LOCAL_GEOMETRY_ACCESSOR(method, member)                       \
  const Eigen::MatrixXd& method() const noexcept override {                 \
    return geometry_.member;                                                \
  }
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(x, x)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(y, y)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(z, z)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(xr, xr)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(xs, xs)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(xt, xt)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(yr, yr)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ys, ys)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(yt, yt)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(zr, zr)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(zs, zs)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(zt, zt)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(jacobians, jacobian)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(rx, rx)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(sx, sx)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(tx, tx)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ry, ry)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(sy, sy)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ty, ty)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(rz, rz)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(sz, sz)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(tz, tz)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja1x, ja1x)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja1y, ja1y)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja1z, ja1z)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja2x, ja2x)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja2y, ja2y)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja2z, ja2z)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja3x, ja3x)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja3y, ja3y)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(ja3z, ja3z)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNodeX, faceNodeX)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNodeY, faceNodeY)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNodeZ, faceNodeZ)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNormalsX, faceNormalsX)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNormalsY, faceNormalsY)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceNormalsZ, faceNormalsZ)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceJacobians, faceJacobians)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceScaledNormalsX, faceScaledNormalsX)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceScaledNormalsY, faceScaledNormalsY)
  DGSEM_LOCAL_GEOMETRY_ACCESSOR(faceScaledNormalsZ, faceScaledNormalsZ)
#undef DGSEM_LOCAL_GEOMETRY_ACCESSOR

  FaceGeometry3D faceGeometry(int element, int localFace) const override {
    return extractHexFaceGeometry3D(geometry_, element, localFace,
                                    numFaceNodes_);
  }

 private:
  MeshTopology3D topology_;
  ElementGeometryCache3D geometry_;
  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
};

struct PeriodicSide3D {
  int partnerElement = -1;
  FacePermutation3D ownedToPartnerPermutation;
};

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument(
      "StaticLocalMesh3D could not infer an element local face.");
}

FacePermutation3D inversePermutation(const FacePermutation3D& forward) {
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const FacePermutation3D candidate{swap != 0, flipU != 0,
                                          flipV != 0};
        bool isInverse = true;
        for (int v = 0; v < 3; ++v) {
          for (int u = 0; u < 3; ++u) {
            const auto mapped =
                forward.matchedSecondaryCoordinates(u, v, 3);
            const auto roundTrip = candidate.matchedSecondaryCoordinates(
                mapped.first, mapped.second, 3);
            isInverse = isInverse && roundTrip.first == u &&
                        roundTrip.second == v;
          }
        }
        if (isInverse) {
          return candidate;
        }
      }
    }
  }
  throw std::logic_error(
      "StaticLocalMesh3D could not invert a face permutation.");
}

std::string mpiBoundaryName(int rank, bool periodic) {
  return std::string(periodic ? "mpi_periodic_rank_" : "mpi_rank_") +
         std::to_string(rank);
}

int checkedCartesianProduct(long long first, long long second,
                            long long third, const char* description) {
  if (first > std::numeric_limits<int>::max() / second ||
      first * second > std::numeric_limits<int>::max() / third) {
    throw std::overflow_error(description);
  }
  return static_cast<int>(first * second * third);
}

struct CartesianFaceData3D {
  std::array<int, 4> nodes{};
  int firstElement = -1;
  int secondElement = -1;
  int firstLocalFace = -1;
  int secondLocalFace = -1;
  std::string boundaryName;
};

struct CartesianPeriodicRelation3D {
  bool valid = false;
  int primaryFace = -1;
  int secondaryFace = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
};

// Lightweight global indexing metadata. It contains no arrays proportional to
// the global mesh size; every connectivity record is evaluated on demand.
class CartesianHexLayout3D final {
 public:
  CartesianHexLayout3D(double xMin, double xMax, double yMin, double yMax,
                       double zMin, double zMax, int numElementsX,
                       int numElementsY, int numElementsZ,
                       CartesianPeriodicFaces3D periodicFaces)
      : xMin_(xMin),
        xMax_(xMax),
        yMin_(yMin),
        yMax_(yMax),
        zMin_(zMin),
        zMax_(zMax),
        nx_(numElementsX),
        ny_(numElementsY),
        nz_(numElementsZ),
        periodicFaces_(periodicFaces) {
    if (nx_ < 1 || ny_ < 1 || nz_ < 1) {
      throw std::invalid_argument(
          "numElementsX, numElementsY, and numElementsZ must be >= 1.");
    }
    if (!std::isfinite(xMin_) || !std::isfinite(xMax_) ||
        !std::isfinite(yMin_) || !std::isfinite(yMax_) ||
        !std::isfinite(zMin_) || !std::isfinite(zMax_) || xMax_ <= xMin_ ||
        yMax_ <= yMin_ || zMax_ <= zMin_) {
      throw std::invalid_argument(
          "Local Cartesian hexahedron bounds must be finite and increasing.");
    }

    numElements_ = CartesianHexMeshGenerator3D::numElements(nx_, ny_, nz_);
    numGlobalNodes_ = checkedCartesianProduct(
        static_cast<long long>(nx_) + 1,
        static_cast<long long>(ny_) + 1,
        static_cast<long long>(nz_) + 1,
        "Cartesian hexahedron node count overflows int.");
    numXFaces_ = checkedCartesianProduct(
        static_cast<long long>(nx_) + 1, ny_, nz_,
        "Cartesian hexahedron x-face count overflows int.");
    numYFaces_ = checkedCartesianProduct(
        nx_, static_cast<long long>(ny_) + 1, nz_,
        "Cartesian hexahedron y-face count overflows int.");
    numZFaces_ = checkedCartesianProduct(
        nx_, ny_, static_cast<long long>(nz_) + 1,
        "Cartesian hexahedron z-face count overflows int.");
    const long long numFaces = static_cast<long long>(numXFaces_) +
                               numYFaces_ + numZFaces_;
    if (numFaces > std::numeric_limits<int>::max()) {
      throw std::overflow_error(
          "Cartesian hexahedron face count overflows int.");
    }
    numFaces_ = static_cast<int>(numFaces);
    dx_ = (xMax_ - xMin_) / static_cast<double>(nx_);
    dy_ = (yMax_ - yMin_) / static_cast<double>(ny_);
    dz_ = (zMax_ - zMin_) / static_cast<double>(nz_);
  }

  int numElements() const noexcept { return numElements_; }

  std::array<int, 3> elementCoordinates(int element) const {
    if (element < 0 || element >= numElements_) {
      throw std::out_of_range("Cartesian global element is out of range.");
    }
    const int i = element % nx_;
    const int planeIndex = element / nx_;
    const int j = planeIndex % ny_;
    const int k = planeIndex / ny_;
    return {i, j, k};
  }

  int elementIndex(int i, int j, int k) const noexcept {
    return i + nx_ * (j + ny_ * k);
  }

  int nodeIndex(int i, int j, int k) const noexcept {
    return i + (nx_ + 1) * (j + (ny_ + 1) * k);
  }

  int xFaceIndex(int i, int j, int k) const noexcept {
    return i + (nx_ + 1) * (j + ny_ * k);
  }

  int yFaceIndex(int i, int j, int k) const noexcept {
    return numXFaces_ + i + nx_ * (j + (ny_ + 1) * k);
  }

  int zFaceIndex(int i, int j, int k) const noexcept {
    return numXFaces_ + numYFaces_ + i + nx_ * (j + ny_ * k);
  }

  std::array<int, 8> elementNodes(int element) const {
    const auto [i, j, k] = elementCoordinates(element);
    return {nodeIndex(i, j, k),         nodeIndex(i + 1, j, k),
            nodeIndex(i + 1, j + 1, k), nodeIndex(i, j + 1, k),
            nodeIndex(i, j, k + 1),     nodeIndex(i + 1, j, k + 1),
            nodeIndex(i + 1, j + 1, k + 1),
            nodeIndex(i, j + 1, k + 1)};
  }

  int elementFace(int element, int localFace) const {
    const auto [i, j, k] = elementCoordinates(element);
    switch (localFace) {
      case OrthonormalLegendre3D::kLeftFace:
        return xFaceIndex(i, j, k);
      case OrthonormalLegendre3D::kRightFace:
        return xFaceIndex(i + 1, j, k);
      case OrthonormalLegendre3D::kBottomFace:
        return yFaceIndex(i, j, k);
      case OrthonormalLegendre3D::kTopFace:
        return yFaceIndex(i, j + 1, k);
      case OrthonormalLegendre3D::kBackFace:
        return zFaceIndex(i, j, k);
      case OrthonormalLegendre3D::kFrontFace:
        return zFaceIndex(i, j, k + 1);
      default:
        throw std::out_of_range(
            "Cartesian hexahedron local face is out of range.");
    }
  }

  Eigen::Vector3d nodeCoordinate(int node) const {
    if (node < 0 || node >= numGlobalNodes_) {
      throw std::out_of_range("Cartesian global node is out of range.");
    }
    const int i = node % (nx_ + 1);
    const int planeIndex = node / (nx_ + 1);
    const int j = planeIndex % (ny_ + 1);
    const int k = planeIndex / (ny_ + 1);
    return {xMin_ + dx_ * static_cast<double>(i),
            yMin_ + dy_ * static_cast<double>(j),
            zMin_ + dz_ * static_cast<double>(k)};
  }

  CartesianFaceData3D faceData(int face) const {
    if (face < 0 || face >= numFaces_) {
      throw std::out_of_range("Cartesian global face is out of range.");
    }

    CartesianFaceData3D result;
    if (face < numXFaces_) {
      const int i = face % (nx_ + 1);
      const int slabIndex = face / (nx_ + 1);
      const int j = slabIndex % ny_;
      const int k = slabIndex / ny_;
      result.nodes = {nodeIndex(i, j, k), nodeIndex(i, j + 1, k),
                      nodeIndex(i, j + 1, k + 1),
                      nodeIndex(i, j, k + 1)};
      result.firstElement =
          i > 0 ? elementIndex(i - 1, j, k) : -1;
      result.secondElement =
          i < nx_ ? elementIndex(i, j, k) : -1;
      result.firstLocalFace = OrthonormalLegendre3D::kRightFace;
      result.secondLocalFace = OrthonormalLegendre3D::kLeftFace;
      if (i == 0) {
        result.boundaryName =
            periodicFaces_.x ? "periodic_x_minus" : "left";
      } else if (i == nx_) {
        result.boundaryName =
            periodicFaces_.x ? "periodic_x_plus" : "right";
      }
      return result;
    }

    if (face < numXFaces_ + numYFaces_) {
      const int offset = face - numXFaces_;
      const int i = offset % nx_;
      const int slabIndex = offset / nx_;
      const int j = slabIndex % (ny_ + 1);
      const int k = slabIndex / (ny_ + 1);
      result.nodes = {nodeIndex(i, j, k), nodeIndex(i + 1, j, k),
                      nodeIndex(i + 1, j, k + 1),
                      nodeIndex(i, j, k + 1)};
      result.firstElement =
          j > 0 ? elementIndex(i, j - 1, k) : -1;
      result.secondElement =
          j < ny_ ? elementIndex(i, j, k) : -1;
      result.firstLocalFace = OrthonormalLegendre3D::kTopFace;
      result.secondLocalFace = OrthonormalLegendre3D::kBottomFace;
      if (j == 0) {
        result.boundaryName =
            periodicFaces_.y ? "periodic_y_minus" : "bottom";
      } else if (j == ny_) {
        result.boundaryName =
            periodicFaces_.y ? "periodic_y_plus" : "top";
      }
      return result;
    }

    const int offset = face - numXFaces_ - numYFaces_;
    const int i = offset % nx_;
    const int slabIndex = offset / nx_;
    const int j = slabIndex % ny_;
    const int k = slabIndex / ny_;
    result.nodes = {nodeIndex(i, j, k), nodeIndex(i + 1, j, k),
                    nodeIndex(i + 1, j + 1, k),
                    nodeIndex(i, j + 1, k)};
    result.firstElement =
        k > 0 ? elementIndex(i, j, k - 1) : -1;
    result.secondElement =
        k < nz_ ? elementIndex(i, j, k) : -1;
    result.firstLocalFace = OrthonormalLegendre3D::kFrontFace;
    result.secondLocalFace = OrthonormalLegendre3D::kBackFace;
    if (k == 0) {
      result.boundaryName =
          periodicFaces_.z ? "periodic_z_minus" : "back";
    } else if (k == nz_) {
      result.boundaryName =
          periodicFaces_.z ? "periodic_z_plus" : "front";
    }
    return result;
  }

  CartesianPeriodicRelation3D periodicRelation(int face) const {
    CartesianPeriodicRelation3D relation;
    if (face < 0 || face >= numFaces_) {
      throw std::out_of_range("Cartesian global face is out of range.");
    }

    if (face < numXFaces_) {
      const int i = face % (nx_ + 1);
      if (!periodicFaces_.x || (i != 0 && i != nx_)) {
        return relation;
      }
      const int slabIndex = face / (nx_ + 1);
      const int j = slabIndex % ny_;
      const int k = slabIndex / ny_;
      relation.valid = true;
      relation.primaryFace = xFaceIndex(0, j, k);
      relation.secondaryFace = xFaceIndex(nx_, j, k);
      relation.primaryElement = elementIndex(0, j, k);
      relation.secondaryElement = elementIndex(nx_ - 1, j, k);
      relation.primaryLocalFace = OrthonormalLegendre3D::kLeftFace;
      relation.secondaryLocalFace = OrthonormalLegendre3D::kRightFace;
      relation.translation = Eigen::Vector3d(xMax_ - xMin_, 0.0, 0.0);
      return relation;
    }

    if (face < numXFaces_ + numYFaces_) {
      const int offset = face - numXFaces_;
      const int i = offset % nx_;
      const int slabIndex = offset / nx_;
      const int j = slabIndex % (ny_ + 1);
      if (!periodicFaces_.y || (j != 0 && j != ny_)) {
        return relation;
      }
      const int k = slabIndex / (ny_ + 1);
      relation.valid = true;
      relation.primaryFace = yFaceIndex(i, 0, k);
      relation.secondaryFace = yFaceIndex(i, ny_, k);
      relation.primaryElement = elementIndex(i, 0, k);
      relation.secondaryElement = elementIndex(i, ny_ - 1, k);
      relation.primaryLocalFace = OrthonormalLegendre3D::kBottomFace;
      relation.secondaryLocalFace = OrthonormalLegendre3D::kTopFace;
      relation.translation = Eigen::Vector3d(0.0, yMax_ - yMin_, 0.0);
      return relation;
    }

    const int offset = face - numXFaces_ - numYFaces_;
    const int i = offset % nx_;
    const int slabIndex = offset / nx_;
    const int j = slabIndex % ny_;
    const int k = slabIndex / ny_;
    if (!periodicFaces_.z || (k != 0 && k != nz_)) {
      return relation;
    }
    relation.valid = true;
    relation.primaryFace = zFaceIndex(i, j, 0);
    relation.secondaryFace = zFaceIndex(i, j, nz_);
    relation.primaryElement = elementIndex(i, j, 0);
    relation.secondaryElement = elementIndex(i, j, nz_ - 1);
    relation.primaryLocalFace = OrthonormalLegendre3D::kBackFace;
    relation.secondaryLocalFace = OrthonormalLegendre3D::kFrontFace;
    relation.translation = Eigen::Vector3d(0.0, 0.0, zMax_ - zMin_);
    return relation;
  }

 private:
  double xMin_ = 0.0;
  double xMax_ = 0.0;
  double yMin_ = 0.0;
  double yMax_ = 0.0;
  double zMin_ = 0.0;
  double zMax_ = 0.0;
  int nx_ = 0;
  int ny_ = 0;
  int nz_ = 0;
  CartesianPeriodicFaces3D periodicFaces_;
  int numElements_ = 0;
  int numGlobalNodes_ = 0;
  int numXFaces_ = 0;
  int numYFaces_ = 0;
  int numZFaces_ = 0;
  int numFaces_ = 0;
  double dx_ = 0.0;
  double dy_ = 0.0;
  double dz_ = 0.0;
};

std::unordered_map<int, PeriodicSide3D> buildPeriodicSideMap(
    const MeshTopology3D& topology) {
  std::unordered_map<int, PeriodicSide3D> result;
  result.reserve(2 * topology.periodicFacePairs.size());
  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    result.emplace(pair.primaryFace,
                   PeriodicSide3D{pair.secondaryElement,
                                  pair.secondaryPermutation});
    result.emplace(pair.secondaryFace,
                   PeriodicSide3D{
                       pair.primaryElement,
                       inversePermutation(pair.secondaryPermutation)});
  }
  return result;
}

ElementGeometryCache3D extractGeometry(
    const Mesh3D& globalMesh,
    const std::vector<int>& localToGlobalElement) {
  ElementGeometryCache3D geometry;
  const auto subset = [&](const Eigen::MatrixXd& global) {
    Eigen::MatrixXd local(global.rows(),
                          static_cast<int>(localToGlobalElement.size()));
    for (int localElement = 0;
         localElement < static_cast<int>(localToGlobalElement.size());
         ++localElement) {
      local.col(localElement) =
          global.col(localToGlobalElement[localElement]);
    }
    return local;
  };
#define DGSEM_COPY_GEOMETRY(member, accessor) \
  geometry.member = subset(globalMesh.accessor())
  DGSEM_COPY_GEOMETRY(x, x);
  DGSEM_COPY_GEOMETRY(y, y);
  DGSEM_COPY_GEOMETRY(z, z);
  DGSEM_COPY_GEOMETRY(xr, xr);
  DGSEM_COPY_GEOMETRY(xs, xs);
  DGSEM_COPY_GEOMETRY(xt, xt);
  DGSEM_COPY_GEOMETRY(yr, yr);
  DGSEM_COPY_GEOMETRY(ys, ys);
  DGSEM_COPY_GEOMETRY(yt, yt);
  DGSEM_COPY_GEOMETRY(zr, zr);
  DGSEM_COPY_GEOMETRY(zs, zs);
  DGSEM_COPY_GEOMETRY(zt, zt);
  DGSEM_COPY_GEOMETRY(jacobian, jacobians);
  DGSEM_COPY_GEOMETRY(rx, rx);
  DGSEM_COPY_GEOMETRY(sx, sx);
  DGSEM_COPY_GEOMETRY(tx, tx);
  DGSEM_COPY_GEOMETRY(ry, ry);
  DGSEM_COPY_GEOMETRY(sy, sy);
  DGSEM_COPY_GEOMETRY(ty, ty);
  DGSEM_COPY_GEOMETRY(rz, rz);
  DGSEM_COPY_GEOMETRY(sz, sz);
  DGSEM_COPY_GEOMETRY(tz, tz);
  DGSEM_COPY_GEOMETRY(ja1x, ja1x);
  DGSEM_COPY_GEOMETRY(ja1y, ja1y);
  DGSEM_COPY_GEOMETRY(ja1z, ja1z);
  DGSEM_COPY_GEOMETRY(ja2x, ja2x);
  DGSEM_COPY_GEOMETRY(ja2y, ja2y);
  DGSEM_COPY_GEOMETRY(ja2z, ja2z);
  DGSEM_COPY_GEOMETRY(ja3x, ja3x);
  DGSEM_COPY_GEOMETRY(ja3y, ja3y);
  DGSEM_COPY_GEOMETRY(ja3z, ja3z);
  DGSEM_COPY_GEOMETRY(faceNodeX, faceNodeX);
  DGSEM_COPY_GEOMETRY(faceNodeY, faceNodeY);
  DGSEM_COPY_GEOMETRY(faceNodeZ, faceNodeZ);
  DGSEM_COPY_GEOMETRY(faceNormalsX, faceNormalsX);
  DGSEM_COPY_GEOMETRY(faceNormalsY, faceNormalsY);
  DGSEM_COPY_GEOMETRY(faceNormalsZ, faceNormalsZ);
  DGSEM_COPY_GEOMETRY(faceJacobians, faceJacobians);
  DGSEM_COPY_GEOMETRY(faceScaledNormalsX, faceScaledNormalsX);
  DGSEM_COPY_GEOMETRY(faceScaledNormalsY, faceScaledNormalsY);
  DGSEM_COPY_GEOMETRY(faceScaledNormalsZ, faceScaledNormalsZ);
#undef DGSEM_COPY_GEOMETRY
  return geometry;
}

double curvilinearLogicalCoordinate(int cell, int numCells,
                                    double referenceNode) {
  const double left =
      -1.0 + 2.0 * static_cast<double>(cell) / static_cast<double>(numCells);
  const double right = -1.0 +
      2.0 * static_cast<double>(cell + 1) / static_cast<double>(numCells);
  return 0.5 * ((1.0 - referenceNode) * left +
                (1.0 + referenceNode) * right);
}

std::array<int, 3> curvilinearElementCoordinates(
    int globalElement, int numElementsX, int numElementsY) {
  const int i = globalElement % numElementsX;
  const int plane = globalElement / numElementsX;
  return {i, plane % numElementsY, plane / numElementsY};
}

Eigen::Vector3d checkedCurvilinearMap(
    const CurvilinearHexMapping3D& mapping, double xi, double eta,
    double zeta) {
  const Eigen::Vector3d physical = mapping(xi, eta, zeta);
  if (!physical.allFinite()) {
    throw std::invalid_argument(
        "Local curvilinear mapping must return finite coordinates.");
  }
  return physical;
}

Eigen::Vector3d mappedGlobalVolumeNode(
    int globalElement, int volumeNode, int numElementsX, int numElementsY,
    int numElementsZ, const OrthonormalLegendre3D& reference,
    const CurvilinearHexMapping3D& mapping) {
  const int n = reference.numNodes1D();
  const int localI = volumeNode % n;
  const int plane = volumeNode / n;
  const int localJ = plane % n;
  const int localK = plane / n;
  const auto [cellI, cellJ, cellK] = curvilinearElementCoordinates(
      globalElement, numElementsX, numElementsY);
  return checkedCurvilinearMap(
      mapping,
      curvilinearLogicalCoordinate(cellI, numElementsX,
                                   reference.nodes1D()(localI)),
      curvilinearLogicalCoordinate(cellJ, numElementsY,
                                   reference.nodes1D()(localJ)),
      curvilinearLogicalCoordinate(cellK, numElementsZ,
                                   reference.nodes1D()(localK)));
}

Eigen::Vector3d localGeometryPoint(
    const ElementGeometryCache3D& geometry, int volumeNode,
    int localElement) {
  return {geometry.x(volumeNode, localElement),
          geometry.y(volumeNode, localElement),
          geometry.z(volumeNode, localElement)};
}

bool translationsAgree(const Eigen::Vector3d& first,
                       const Eigen::Vector3d& second,
                       double coordinateScale) {
  const double scale = std::max(
      {1.0, first.cwiseAbs().maxCoeff(), second.cwiseAbs().maxCoeff()});
  const double roundoffAllowance =
      64.0 * std::numeric_limits<double>::epsilon() * coordinateScale;
  return (first - second).cwiseAbs().maxCoeff() <=
         3.0e-11 * scale + roundoffAllowance;
}

void updateLocalCurvilinearPeriodicData(
    MeshTopology3D& topology, ElementGeometryCache3D& geometry,
    std::vector<StaticMeshMPIInterfaceFace3D>& mpiInterfaces,
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    const CurvilinearHexMapping3D& mapping) {
  const int n = reference.numNodes1D();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();

  for (PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    bool firstNode = true;
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryFaceNode = reference.faceLocalNodeIndex(u, v);
        const int secondaryFaceNode =
            pair.secondaryPermutation.matchedSecondaryNode(u, v, n);
        const Eigen::Vector3d primaryCoordinate = localGeometryPoint(
            geometry,
            faceNodeIndices(pair.primaryLocalFace, primaryFaceNode),
            pair.primaryElement);
        const Eigen::Vector3d secondaryCoordinate = localGeometryPoint(
            geometry,
            faceNodeIndices(pair.secondaryLocalFace, secondaryFaceNode),
            pair.secondaryElement);
        const Eigen::Vector3d actual =
            secondaryCoordinate - primaryCoordinate;
        const double coordinateScale = std::max(
            primaryCoordinate.cwiseAbs().maxCoeff(),
            secondaryCoordinate.cwiseAbs().maxCoeff());
        if (firstNode) {
          translation = actual;
          firstNode = false;
        } else if (!translationsAgree(actual, translation,
                                      coordinateScale)) {
          throw std::invalid_argument(
              "Local curvilinear periodic faces must differ by a constant "
              "physical translation.");
        }
      }
    }
    pair.translation = translation;
  }

  for (StaticMeshMPIInterfaceFace3D& face : mpiInterfaces) {
    if (!face.periodic) {
      continue;
    }
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    bool firstNode = true;
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int localFaceNode = reference.faceLocalNodeIndex(u, v);
        const int neighborFaceNode =
            face.neighborPermutation.matchedSecondaryNode(u, v, n);
        const int localVolumeNode =
            faceNodeIndices(face.localFaceInElement, localFaceNode);
        const int neighborVolumeNode =
            faceNodeIndices(face.neighborLocalFaceInElement,
                            neighborFaceNode);
        const Eigen::Vector3d localCoordinate = localGeometryPoint(
            geometry, localVolumeNode, face.localElement);
        const Eigen::Vector3d neighborCoordinate = mappedGlobalVolumeNode(
            face.neighborGlobalElement, neighborVolumeNode, numElementsX,
            numElementsY, numElementsZ, reference, mapping);
        const Eigen::Vector3d actual =
            neighborCoordinate - localCoordinate;
        const double coordinateScale = std::max(
            localCoordinate.cwiseAbs().maxCoeff(),
            neighborCoordinate.cwiseAbs().maxCoeff());
        if (firstNode) {
          translation = actual;
          firstNode = false;
        } else if (!translationsAgree(actual, translation,
                                      coordinateScale)) {
          throw std::invalid_argument(
              "MPI curvilinear periodic faces must differ by a constant "
              "physical translation.");
        }
      }
    }
    face.ownedToNeighborTranslation = translation;
  }
}

}  // namespace

StaticLocalMesh3D::StaticLocalMesh3D(
    StaticElementPartition3D partition, std::shared_ptr<Mesh3D> mesh,
    std::vector<int> localToGlobalElement,
    std::vector<int> localToGlobalNode,
    std::vector<int> localToGlobalFace,
    std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaceFaces)
    : partition_(partition),
      mesh_(std::move(mesh)),
      localToGlobalElement_(std::move(localToGlobalElement)),
      localToGlobalNode_(std::move(localToGlobalNode)),
      localToGlobalFace_(std::move(localToGlobalFace)),
      mpiInterfaceFaces_(std::move(mpiInterfaceFaces)) {}

const Mesh3D& StaticLocalMesh3D::mesh() const {
  if (!mesh_) {
    throw std::logic_error("StaticLocalMesh3D has no local mesh.");
  }
  return *mesh_;
}

int StaticLocalMesh3D::globalElement(int localElement) const {
  if (localElement < 0 || localElement >= numLocalElements()) {
    throw std::out_of_range("StaticLocalMesh3D local element out of range.");
  }
  return localToGlobalElement_[localElement];
}

int StaticLocalMesh3D::localElement(int globalElement) const {
  return partition_.localIndex(globalElement);
}

int StaticLocalMesh3D::globalNode(int localNode) const {
  if (localNode < 0 ||
      localNode >= static_cast<int>(localToGlobalNode_.size())) {
    throw std::out_of_range("StaticLocalMesh3D local node out of range.");
  }
  return localToGlobalNode_[localNode];
}

int StaticLocalMesh3D::globalFace(int localFace) const {
  if (localFace < 0 ||
      localFace >= static_cast<int>(localToGlobalFace_.size())) {
    throw std::out_of_range("StaticLocalMesh3D local face out of range.");
  }
  return localToGlobalFace_[localFace];
}

StaticLocalMesh3D buildStaticLocalMesh3D(
    const Mesh3D& globalMesh, const StaticElementPartition3D& partition,
    const OrthonormalLegendre3D& reference) {
  if (globalMesh.numElements() != partition.numGlobalElements()) {
    throw std::invalid_argument(
        "StaticLocalMesh3D partition/global mesh element count mismatch.");
  }
  if (globalMesh.numNodesPerElement() != reference.numNodes() ||
      globalMesh.numFaceNodes() != reference.numFaceNodes()) {
    throw std::invalid_argument(
        "StaticLocalMesh3D global mesh/reference dimensions mismatch.");
  }

  std::vector<int> localToGlobalElement;
  localToGlobalElement.reserve(partition.localNumElements());
  for (int element : partition.globalElements()) {
    localToGlobalElement.push_back(element);
  }
  if (localToGlobalElement.empty()) {
    return StaticLocalMesh3D(partition, nullptr,
                             std::move(localToGlobalElement), {}, {}, {});
  }

  const MeshTopology3D& global = globalMesh.topology();
  const auto periodicSides = buildPeriodicSideMap(global);
  std::unordered_map<int, int> globalToLocalNode;
  std::vector<int> localToGlobalNode;
  auto localNode = [&](int globalNode) {
    const auto existing = globalToLocalNode.find(globalNode);
    if (existing != globalToLocalNode.end()) {
      return existing->second;
    }
    const int result = static_cast<int>(localToGlobalNode.size());
    globalToLocalNode.emplace(globalNode, result);
    localToGlobalNode.push_back(globalNode);
    return result;
  };

  std::vector<int> localToGlobalFace;
  std::unordered_map<int, int> globalToLocalFace;
  for (int face = 0; face < global.numFaces; ++face) {
    const int first = global.faceToElement(0, face);
    const int second = global.faceToElement(1, face);
    if ((first >= 0 && partition.ownsGlobalElement(first)) ||
        (second >= 0 && partition.ownsGlobalElement(second))) {
      globalToLocalFace.emplace(face,
                                static_cast<int>(localToGlobalFace.size()));
      localToGlobalFace.push_back(face);
    }
  }

  MeshTopology3D local;
  local.numElements = partition.localNumElements();
  local.numFaces = static_cast<int>(localToGlobalFace.size());
  local.numFacesPerElement = OrthonormalLegendre3D::kNumFaces;
  local.numFaceNodes = reference.numFaceNodes();
  local.elementToNode.resize(8, local.numElements);
  local.elementToFace.resize(local.numFacesPerElement, local.numElements);
  local.faceToNode.resize(4, local.numFaces);
  local.faceToElement = Eigen::MatrixXi::Constant(2, local.numFaces, -1);
  local.faceBoundaryNames.assign(local.numFaces, "");
  local.faceSecondaryPermutations.assign(local.numFaces, {});
  if (!global.globalElementIds.empty()) {
    local.globalElementIds.reserve(local.numElements);
    for (int globalElement : localToGlobalElement) {
      local.globalElementIds.push_back(
          global.globalElementIds[static_cast<std::size_t>(globalElement)]);
    }
  }

  for (int localElementIndex = 0; localElementIndex < local.numElements;
       ++localElementIndex) {
    const int globalElement = localToGlobalElement[localElementIndex];
    for (int corner = 0; corner < 8; ++corner) {
      local.elementToNode(corner, localElementIndex) =
          localNode(global.elementToNode(corner, globalElement));
    }
    for (int localFaceIndex = 0;
         localFaceIndex < local.numFacesPerElement; ++localFaceIndex) {
      local.elementToFace(localFaceIndex, localElementIndex) =
          globalToLocalFace.at(
              global.elementToFace(localFaceIndex, globalElement));
    }
  }

  for (int localFaceIndex = 0; localFaceIndex < local.numFaces;
       ++localFaceIndex) {
    const int globalFace = localToGlobalFace[localFaceIndex];
    for (int corner = 0; corner < 4; ++corner) {
      local.faceToNode(corner, localFaceIndex) =
          localNode(global.faceToNode(corner, globalFace));
    }
    for (int side = 0; side < 2; ++side) {
      const int globalElement = global.faceToElement(side, globalFace);
      if (globalElement >= 0 && partition.ownsGlobalElement(globalElement)) {
        local.faceToElement(side, localFaceIndex) =
            partition.localIndex(globalElement);
      }
    }
    local.faceSecondaryPermutations[localFaceIndex] =
        global.faceSecondaryPermutations[globalFace];

    const int first = global.faceToElement(0, globalFace);
    const int second = global.faceToElement(1, globalFace);
    const bool firstOwned = first >= 0 && partition.ownsGlobalElement(first);
    const bool secondOwned = second >= 0 && partition.ownsGlobalElement(second);
    if (first >= 0 && second >= 0 && firstOwned != secondOwned) {
      local.faceBoundaryNames[localFaceIndex] = mpiBoundaryName(
          partition.ownerOf(firstOwned ? second : first), false);
    } else if (first < 0 || second < 0) {
      const auto periodic = periodicSides.find(globalFace);
      if (periodic != periodicSides.end() &&
          !partition.ownsGlobalElement(periodic->second.partnerElement)) {
        local.faceBoundaryNames[localFaceIndex] = mpiBoundaryName(
            partition.ownerOf(periodic->second.partnerElement), true);
      } else {
        local.faceBoundaryNames[localFaceIndex] =
            global.faceBoundaryNames[globalFace];
      }
    }
  }

  local.numGlobalNodes = static_cast<int>(localToGlobalNode.size());
  local.nodeX.resize(local.numGlobalNodes);
  local.nodeY.resize(local.numGlobalNodes);
  local.nodeZ.resize(local.numGlobalNodes);
  for (int node = 0; node < local.numGlobalNodes; ++node) {
    const int globalNode = localToGlobalNode[node];
    local.nodeX(node) = global.nodeX(globalNode);
    local.nodeY(node) = global.nodeY(globalNode);
    local.nodeZ(node) = global.nodeZ(globalNode);
    if (!global.globalNodeIds.empty()) {
      local.globalNodeIds.push_back(
          global.globalNodeIds[static_cast<std::size_t>(globalNode)]);
    }
  }
  if (!global.globalFaceIds.empty()) {
    local.globalFaceIds.reserve(local.numFaces);
    for (int globalFace : localToGlobalFace) {
      local.globalFaceIds.push_back(
          global.globalFaceIds[static_cast<std::size_t>(globalFace)]);
    }
  }

  for (const PeriodicFacePair3D& pair : global.periodicFacePairs) {
    if (partition.ownsGlobalElement(pair.primaryElement) &&
        partition.ownsGlobalElement(pair.secondaryElement)) {
      PeriodicFacePair3D localPair = pair;
      localPair.primaryFace = globalToLocalFace.at(pair.primaryFace);
      localPair.secondaryFace = globalToLocalFace.at(pair.secondaryFace);
      localPair.primaryElement = partition.localIndex(pair.primaryElement);
      localPair.secondaryElement = partition.localIndex(pair.secondaryElement);
      local.periodicFacePairs.push_back(localPair);
    }
  }

  std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaces;
  for (int globalFace = 0; globalFace < global.numFaces; ++globalFace) {
    const int first = global.faceToElement(0, globalFace);
    const int second = global.faceToElement(1, globalFace);
    if (first < 0 || second < 0) {
      continue;
    }
    const bool firstOwned = partition.ownsGlobalElement(first);
    const bool secondOwned = partition.ownsGlobalElement(second);
    if (firstOwned == secondOwned) {
      continue;
    }
    const int owned = firstOwned ? first : second;
    const int neighbor = firstOwned ? second : first;
    StaticMeshMPIInterfaceFace3D interfaceFace;
    interfaceFace.localFace = globalToLocalFace.at(globalFace);
    interfaceFace.globalFace = globalFace;
    interfaceFace.localElement = partition.localIndex(owned);
    interfaceFace.localFaceInElement = findLocalFace(global, owned, globalFace);
    interfaceFace.neighborRank = partition.ownerOf(neighbor);
    interfaceFace.neighborGlobalElement = neighbor;
    interfaceFace.neighborLocalFaceInElement =
        findLocalFace(global, neighbor, globalFace);
    interfaceFace.neighborPermutation =
        firstOwned ? global.faceSecondaryPermutations[globalFace]
                   : inversePermutation(
                         global.faceSecondaryPermutations[globalFace]);
    interfaceFace.ownsCanonicalMetric = firstOwned;
    interfaceFace.boundaryName =
        mpiBoundaryName(interfaceFace.neighborRank, false);
    mpiInterfaces.push_back(std::move(interfaceFace));
  }

  for (const PeriodicFacePair3D& pair : global.periodicFacePairs) {
    const bool primaryOwned =
        partition.ownsGlobalElement(pair.primaryElement);
    const bool secondaryOwned =
        partition.ownsGlobalElement(pair.secondaryElement);
    if (primaryOwned == secondaryOwned) {
      continue;
    }
    StaticMeshMPIInterfaceFace3D interfaceFace;
    interfaceFace.globalFace =
        primaryOwned ? pair.primaryFace : pair.secondaryFace;
    interfaceFace.localFace = globalToLocalFace.at(interfaceFace.globalFace);
    const int owned =
        primaryOwned ? pair.primaryElement : pair.secondaryElement;
    const int neighbor =
        primaryOwned ? pair.secondaryElement : pair.primaryElement;
    interfaceFace.localElement = partition.localIndex(owned);
    interfaceFace.localFaceInElement =
        primaryOwned ? pair.primaryLocalFace : pair.secondaryLocalFace;
    interfaceFace.neighborRank = partition.ownerOf(neighbor);
    interfaceFace.neighborGlobalElement = neighbor;
    interfaceFace.neighborLocalFaceInElement =
        primaryOwned ? pair.secondaryLocalFace : pair.primaryLocalFace;
    interfaceFace.neighborPermutation =
        primaryOwned ? pair.secondaryPermutation
                     : inversePermutation(pair.secondaryPermutation);
    interfaceFace.ownsCanonicalMetric = primaryOwned;
    interfaceFace.periodic = true;
    interfaceFace.ownedToNeighborTranslation =
        primaryOwned ? pair.translation : -pair.translation;
    interfaceFace.boundaryName =
        mpiBoundaryName(interfaceFace.neighborRank, true);
    mpiInterfaces.push_back(std::move(interfaceFace));
  }

  ElementGeometryCache3D geometry =
      extractGeometry(globalMesh, localToGlobalElement);
  auto mesh = std::make_shared<LocalHexMesh3D>(
      std::move(local), std::move(geometry), reference.numNodes(),
      reference.numFaceNodes());
  return StaticLocalMesh3D(
      partition, std::move(mesh), std::move(localToGlobalElement),
      std::move(localToGlobalNode), std::move(localToGlobalFace),
      std::move(mpiInterfaces));
}

StaticLocalMesh3D buildStaticLocalCartesianMesh3D(
    double xMin, double xMax, double yMin, double yMax, double zMin,
    double zMax, int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    const StaticElementPartition3D& partition,
    CartesianPeriodicFaces3D periodicFaces) {
  const CartesianHexLayout3D layout(
      xMin, xMax, yMin, yMax, zMin, zMax, numElementsX, numElementsY,
      numElementsZ, periodicFaces);
  if (partition.numGlobalElements() != layout.numElements()) {
    throw std::invalid_argument(
        "Local Cartesian mesh partition/element count mismatch.");
  }

  std::vector<int> localToGlobalElement;
  localToGlobalElement.reserve(partition.localNumElements());
  for (int element : partition.globalElements()) {
    localToGlobalElement.push_back(element);
  }
  if (localToGlobalElement.empty()) {
    return StaticLocalMesh3D(partition, nullptr,
                             std::move(localToGlobalElement), {}, {}, {});
  }

  MeshTopology3D local;
  local.numElements = partition.localNumElements();
  local.numFacesPerElement = OrthonormalLegendre3D::kNumFaces;
  local.numFaceNodes = reference.numFaceNodes();
  local.elementToNode.resize(8, local.numElements);
  local.elementToFace.resize(local.numFacesPerElement, local.numElements);

  std::unordered_map<int, int> globalToLocalNode;
  globalToLocalNode.reserve(8 * local.numElements);
  std::vector<int> localToGlobalNode;
  localToGlobalNode.reserve(8 * local.numElements);
  const auto localNode = [&](int globalNode) {
    const auto existing = globalToLocalNode.find(globalNode);
    if (existing != globalToLocalNode.end()) {
      return existing->second;
    }
    const int result = static_cast<int>(localToGlobalNode.size());
    globalToLocalNode.emplace(globalNode, result);
    localToGlobalNode.push_back(globalNode);
    return result;
  };

  std::vector<int> localToGlobalFace;
  localToGlobalFace.reserve(local.numFacesPerElement * local.numElements);
  for (int localElement = 0; localElement < local.numElements;
       ++localElement) {
    const int globalElement = localToGlobalElement[localElement];
    const std::array<int, 8> nodes = layout.elementNodes(globalElement);
    for (int corner = 0; corner < 8; ++corner) {
      local.elementToNode(corner, localElement) = localNode(nodes[corner]);
    }
    for (int localFace = 0; localFace < local.numFacesPerElement;
         ++localFace) {
      localToGlobalFace.push_back(
          layout.elementFace(globalElement, localFace));
    }
  }
  std::sort(localToGlobalFace.begin(), localToGlobalFace.end());
  localToGlobalFace.erase(
      std::unique(localToGlobalFace.begin(), localToGlobalFace.end()),
      localToGlobalFace.end());

  std::unordered_map<int, int> globalToLocalFace;
  globalToLocalFace.reserve(localToGlobalFace.size());
  for (int localFace = 0;
       localFace < static_cast<int>(localToGlobalFace.size()); ++localFace) {
    globalToLocalFace.emplace(localToGlobalFace[localFace], localFace);
  }
  for (int localElement = 0; localElement < local.numElements;
       ++localElement) {
    const int globalElement = localToGlobalElement[localElement];
    for (int localFace = 0; localFace < local.numFacesPerElement;
         ++localFace) {
      local.elementToFace(localFace, localElement) = globalToLocalFace.at(
          layout.elementFace(globalElement, localFace));
    }
  }

  local.numFaces = static_cast<int>(localToGlobalFace.size());
  local.faceToNode.resize(4, local.numFaces);
  local.faceToElement = Eigen::MatrixXi::Constant(2, local.numFaces, -1);
  local.faceBoundaryNames.assign(local.numFaces, "");
  local.faceSecondaryPermutations.assign(local.numFaces, {});
  for (int localFace = 0; localFace < local.numFaces; ++localFace) {
    const CartesianFaceData3D face =
        layout.faceData(localToGlobalFace[localFace]);
    for (int corner = 0; corner < 4; ++corner) {
      local.faceToNode(corner, localFace) = localNode(face.nodes[corner]);
    }
    if (face.firstElement >= 0 &&
        partition.ownsGlobalElement(face.firstElement)) {
      local.faceToElement(0, localFace) =
          partition.localIndex(face.firstElement);
    }
    if (face.secondElement >= 0 &&
        partition.ownsGlobalElement(face.secondElement)) {
      local.faceToElement(1, localFace) =
          partition.localIndex(face.secondElement);
    }
    local.faceBoundaryNames[localFace] = face.boundaryName;

    const bool firstOwned =
        face.firstElement >= 0 &&
        partition.ownsGlobalElement(face.firstElement);
    const bool secondOwned =
        face.secondElement >= 0 &&
        partition.ownsGlobalElement(face.secondElement);
    if (face.firstElement >= 0 && face.secondElement >= 0 &&
        firstOwned != secondOwned) {
      const int neighbor =
          firstOwned ? face.secondElement : face.firstElement;
      local.faceBoundaryNames[localFace] =
          mpiBoundaryName(partition.ownerOf(neighbor), false);
    }
  }

  local.numGlobalNodes = static_cast<int>(localToGlobalNode.size());
  local.nodeX.resize(local.numGlobalNodes);
  local.nodeY.resize(local.numGlobalNodes);
  local.nodeZ.resize(local.numGlobalNodes);
  for (int localNodeIndex = 0; localNodeIndex < local.numGlobalNodes;
       ++localNodeIndex) {
    const Eigen::Vector3d coordinate =
        layout.nodeCoordinate(localToGlobalNode[localNodeIndex]);
    local.nodeX(localNodeIndex) = coordinate.x();
    local.nodeY(localNodeIndex) = coordinate.y();
    local.nodeZ(localNodeIndex) = coordinate.z();
  }

  std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaces;
  for (int localFace = 0; localFace < local.numFaces; ++localFace) {
    const int globalFace = localToGlobalFace[localFace];
    const CartesianFaceData3D face = layout.faceData(globalFace);
    if (face.firstElement < 0 || face.secondElement < 0) {
      continue;
    }
    const bool firstOwned =
        partition.ownsGlobalElement(face.firstElement);
    const bool secondOwned =
        partition.ownsGlobalElement(face.secondElement);
    if (firstOwned == secondOwned) {
      continue;
    }

    const int owned = firstOwned ? face.firstElement : face.secondElement;
    const int neighbor =
        firstOwned ? face.secondElement : face.firstElement;
    StaticMeshMPIInterfaceFace3D interfaceFace;
    interfaceFace.localFace = localFace;
    interfaceFace.globalFace = globalFace;
    interfaceFace.localElement = partition.localIndex(owned);
    interfaceFace.localFaceInElement =
        firstOwned ? face.firstLocalFace : face.secondLocalFace;
    interfaceFace.neighborRank = partition.ownerOf(neighbor);
    interfaceFace.neighborGlobalElement = neighbor;
    interfaceFace.neighborLocalFaceInElement =
        firstOwned ? face.secondLocalFace : face.firstLocalFace;
    interfaceFace.ownsCanonicalMetric = firstOwned;
    interfaceFace.boundaryName =
        mpiBoundaryName(interfaceFace.neighborRank, false);
    mpiInterfaces.push_back(std::move(interfaceFace));
  }

  for (int localFace = 0; localFace < local.numFaces; ++localFace) {
    const int globalFace = localToGlobalFace[localFace];
    const CartesianPeriodicRelation3D relation =
        layout.periodicRelation(globalFace);
    if (!relation.valid) {
      continue;
    }

    const bool primaryOwned =
        partition.ownsGlobalElement(relation.primaryElement);
    const bool secondaryOwned =
        partition.ownsGlobalElement(relation.secondaryElement);
    if (primaryOwned && secondaryOwned) {
      if (globalFace != relation.primaryFace) {
        continue;
      }
      PeriodicFacePair3D pair;
      pair.primaryFace = globalToLocalFace.at(relation.primaryFace);
      pair.secondaryFace = globalToLocalFace.at(relation.secondaryFace);
      pair.primaryElement =
          partition.localIndex(relation.primaryElement);
      pair.secondaryElement =
          partition.localIndex(relation.secondaryElement);
      pair.primaryLocalFace = relation.primaryLocalFace;
      pair.secondaryLocalFace = relation.secondaryLocalFace;
      pair.translation = relation.translation;
      local.periodicFacePairs.push_back(std::move(pair));
      continue;
    }
    if (primaryOwned == secondaryOwned) {
      throw std::logic_error(
          "Local Cartesian periodic face has no owned element.");
    }

    const bool ownsPrimary = primaryOwned;
    const int owned = ownsPrimary ? relation.primaryElement
                                  : relation.secondaryElement;
    const int neighbor = ownsPrimary ? relation.secondaryElement
                                     : relation.primaryElement;
    const int ownedFace =
        ownsPrimary ? relation.primaryFace : relation.secondaryFace;
    if (globalFace != ownedFace) {
      continue;
    }

    StaticMeshMPIInterfaceFace3D interfaceFace;
    interfaceFace.localFace = localFace;
    interfaceFace.globalFace = ownedFace;
    interfaceFace.localElement = partition.localIndex(owned);
    interfaceFace.localFaceInElement =
        ownsPrimary ? relation.primaryLocalFace
                    : relation.secondaryLocalFace;
    interfaceFace.neighborRank = partition.ownerOf(neighbor);
    interfaceFace.neighborGlobalElement = neighbor;
    interfaceFace.neighborLocalFaceInElement =
        ownsPrimary ? relation.secondaryLocalFace
                    : relation.primaryLocalFace;
    interfaceFace.ownsCanonicalMetric = ownsPrimary;
    interfaceFace.periodic = true;
    interfaceFace.ownedToNeighborTranslation =
        ownsPrimary ? relation.translation : -relation.translation;
    interfaceFace.boundaryName =
        mpiBoundaryName(interfaceFace.neighborRank, true);
    local.faceBoundaryNames[localFace] = interfaceFace.boundaryName;
    mpiInterfaces.push_back(std::move(interfaceFace));
  }

  ElementGeometryCache3D geometry =
      buildStraightSidedHexGeometry3D(local, reference);
  auto mesh = std::make_shared<LocalHexMesh3D>(
      std::move(local), std::move(geometry), reference.numNodes(),
      reference.numFaceNodes());
  return StaticLocalMesh3D(
      partition, std::move(mesh), std::move(localToGlobalElement),
      std::move(localToGlobalNode), std::move(localToGlobalFace),
      std::move(mpiInterfaces));
}

StaticLocalMesh3D buildStaticLocalCurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    const StaticElementPartition3D& partition,
    const CurvilinearHexMapping3D& mapping,
    CartesianPeriodicFaces3D periodicFaces) {
  return buildStaticLocalCurvilinearHexMesh3D(
      numElementsX, numElementsY, numElementsZ, reference, reference,
      partition, mapping, periodicFaces);
}

StaticLocalMesh3D buildStaticLocalCurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& solutionReference,
    const OrthonormalLegendre3D& geometryReference,
    const StaticElementPartition3D& partition,
    const CurvilinearHexMapping3D& mapping,
    CartesianPeriodicFaces3D periodicFaces) {
  if (!mapping) {
    throw std::invalid_argument(
        "Local curvilinear mesh requires a non-empty mapping.");
  }
  const StaticLocalMesh3D logicalLocal = buildStaticLocalCartesianMesh3D(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, numElementsX, numElementsY,
      numElementsZ, solutionReference, partition, periodicFaces);
  if (!logicalLocal.hasMesh()) {
    return logicalLocal;
  }

  MeshTopology3D topology = logicalLocal.mesh().topology();
  for (int node = 0; node < topology.numGlobalNodes; ++node) {
    const Eigen::Vector3d physical = checkedCurvilinearMap(
        mapping, topology.nodeX(node), topology.nodeY(node),
        topology.nodeZ(node));
    topology.nodeX(node) = physical.x();
    topology.nodeY(node) = physical.y();
    topology.nodeZ(node) = physical.z();
  }

  Eigen::MatrixXd x(geometryReference.numNodes(),
                    logicalLocal.numLocalElements());
  Eigen::MatrixXd y(geometryReference.numNodes(),
                    logicalLocal.numLocalElements());
  Eigen::MatrixXd z(geometryReference.numNodes(),
                    logicalLocal.numLocalElements());
  for (int localElement = 0;
       localElement < logicalLocal.numLocalElements(); ++localElement) {
    const int globalElement = logicalLocal.globalElement(localElement);
    for (int node = 0; node < geometryReference.numNodes(); ++node) {
      const Eigen::Vector3d physical = mappedGlobalVolumeNode(
          globalElement, node, numElementsX, numElementsY, numElementsZ,
          geometryReference, mapping);
      x(node, localElement) = physical.x();
      y(node, localElement) = physical.y();
      z(node, localElement) = physical.z();
    }
  }
  ElementGeometryCache3D geometry =
      buildCurvilinearHexGeometry3D(x, y, z, geometryReference,
                                    solutionReference);
  synchronizeConformingFaceMetrics3D(geometry, topology,
                                     solutionReference);
  std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaces =
      logicalLocal.mpiInterfaceFaces();
  updateLocalCurvilinearPeriodicData(
      topology, geometry, mpiInterfaces, numElementsX, numElementsY,
      numElementsZ, solutionReference, mapping);

  auto mesh = std::make_shared<LocalHexMesh3D>(
      std::move(topology), std::move(geometry), solutionReference.numNodes(),
      solutionReference.numFaceNodes());
  return StaticLocalMesh3D(
      partition, std::move(mesh), logicalLocal.localToGlobalElement(),
      logicalLocal.localToGlobalNode(), logicalLocal.localToGlobalFace(),
      std::move(mpiInterfaces));
}

Field3D extractLocalField3D(const Field3D& globalField,
                            const StaticLocalMesh3D& localMesh) {
  if (globalField.numElements() !=
      localMesh.partition().numGlobalElements()) {
    throw std::invalid_argument(
        "extractLocalField3D global field element count mismatch.");
  }
  if (localMesh.numLocalElements() == 0) {
    return Field3D();
  }
  Field3D localField(globalField.numVars(), globalField.numNodesPerElement(),
                     localMesh.numLocalElements());
  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    for (int variable = 0; variable < globalField.numVars(); ++variable) {
      localField.var(variable).col(element) =
          globalField.var(variable).col(localMesh.globalElement(element));
    }
  }
  return localField;
}

void scatterLocalField3D(const Field3D& localField,
                         const StaticLocalMesh3D& localMesh,
                         Field3D& globalField) {
  if (globalField.numElements() !=
      localMesh.partition().numGlobalElements()) {
    throw std::invalid_argument(
        "scatterLocalField3D global field element count mismatch.");
  }
  if (localMesh.numLocalElements() == 0) {
    return;
  }
  if (localField.numVars() != globalField.numVars() ||
      localField.numNodesPerElement() != globalField.numNodesPerElement() ||
      localField.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "scatterLocalField3D local/global field shape mismatch.");
  }
  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    for (int variable = 0; variable < localField.numVars(); ++variable) {
      globalField.var(variable).col(localMesh.globalElement(element)) =
          localField.var(variable).col(element);
    }
  }
}

}  // namespace dgsem
