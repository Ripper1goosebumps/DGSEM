#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/core/3d/hexa/curvilinear_hex_mesh_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/core/3d/static_element_partition_3d.hpp"

#include <Eigen/Dense>

#include <memory>
#include <string>
#include <vector>

namespace dgsem {

struct StaticMeshMPIInterfaceFace3D {
  int localFace = -1;
  int globalFace = -1;
  int localElement = -1;
  int localFaceInElement = -1;
  int neighborRank = -1;
  int neighborGlobalElement = -1;
  int neighborLocalFaceInElement = -1;
  FacePermutation3D neighborPermutation;
  // True on the side whose face metric is the canonical common metric.
  // The remote side uses its exact negative after the one-time geometry
  // exchange in MPIInterfaceExchangeCache3D.
  bool ownsCanonicalMetric = false;
  bool periodic = false;
  Eigen::Vector3d ownedToNeighborTranslation = Eigen::Vector3d::Zero();
  std::string boundaryName;

  int matchedNeighborNode(int localU, int localV,
                          int numNodes1D) const {
    return neighborPermutation.matchedSecondaryNode(localU, localV,
                                                     numNodes1D);
  }
};

class StaticLocalMesh3D final {
 public:
  StaticLocalMesh3D(
      StaticElementPartition3D partition, std::shared_ptr<Mesh3D> mesh,
      std::vector<int> localToGlobalElement,
      std::vector<int> localToGlobalNode,
      std::vector<int> localToGlobalFace,
      std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaceFaces);

  const StaticElementPartition3D& partition() const noexcept {
    return partition_;
  }
  bool hasMesh() const noexcept { return static_cast<bool>(mesh_); }
  const Mesh3D& mesh() const;
  std::shared_ptr<Mesh3D> meshPtr() const noexcept { return mesh_; }
  const std::vector<int>& localToGlobalElement() const noexcept {
    return localToGlobalElement_;
  }
  const std::vector<int>& localToGlobalNode() const noexcept {
    return localToGlobalNode_;
  }
  const std::vector<int>& localToGlobalFace() const noexcept {
    return localToGlobalFace_;
  }
  const std::vector<StaticMeshMPIInterfaceFace3D>& mpiInterfaceFaces()
      const noexcept {
    return mpiInterfaceFaces_;
  }

  int numLocalElements() const noexcept {
    return static_cast<int>(localToGlobalElement_.size());
  }
  int globalElement(int localElement) const;
  int localElement(int globalElement) const;
  int globalNode(int localNode) const;
  int globalFace(int localFace) const;

 private:
  StaticElementPartition3D partition_;
  std::shared_ptr<Mesh3D> mesh_;
  std::vector<int> localToGlobalElement_;
  std::vector<int> localToGlobalNode_;
  std::vector<int> localToGlobalFace_;
  std::vector<StaticMeshMPIInterfaceFace3D> mpiInterfaceFaces_;
};

// The copied local mesh retains only owned geometry columns. This also keeps
// the partition path applicable to future curved Mesh3D implementations.
StaticLocalMesh3D buildStaticLocalMesh3D(
    const Mesh3D& globalMesh, const StaticElementPartition3D& partition,
    const OrthonormalLegendre3D& reference);

// Constructs only the topology and geometry owned by this rank. Global
// Cartesian element/node/face ids remain identical to CartesianHexMesh3D, so
// MPI communication and visualization ordering stay deterministic.
StaticLocalMesh3D buildStaticLocalCartesianMesh3D(
    double xMin, double xMax, double yMin, double yMax, double zMin,
    double zMax, int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    const StaticElementPartition3D& partition,
    CartesianPeriodicFaces3D periodicFaces = {});

// Curvilinear counterpart of buildStaticLocalCartesianMesh3D. Only geometry
// owned by this rank is sampled and constructed; no rank materializes the
// global high-order coordinate arrays.
StaticLocalMesh3D buildStaticLocalCurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    const StaticElementPartition3D& partition,
    const CurvilinearHexMapping3D& mapping,
    CartesianPeriodicFaces3D periodicFaces = {});

StaticLocalMesh3D buildStaticLocalCurvilinearHexMesh3D(
    int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& solutionReference,
    const OrthonormalLegendre3D& geometryReference,
    const StaticElementPartition3D& partition,
    const CurvilinearHexMapping3D& mapping,
    CartesianPeriodicFaces3D periodicFaces = {});

Field3D extractLocalField3D(const Field3D& globalField,
                            const StaticLocalMesh3D& localMesh);
void scatterLocalField3D(const Field3D& localField,
                         const StaticLocalMesh3D& localMesh,
                         Field3D& globalField);

}  // namespace dgsem
