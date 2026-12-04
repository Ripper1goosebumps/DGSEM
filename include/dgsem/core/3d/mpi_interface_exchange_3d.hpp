#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

// Immutable communication schedule for the n^2 nodal traces on every remote
// quadrilateral face. Construct once and reuse at every Runge--Kutta stage.
class MPIInterfaceExchangeCache3D final {
 public:
  MPIInterfaceExchangeCache3D(
      const StaticLocalMesh3D& localMesh,
      const OrthonormalLegendre3D& reference,
      MPI_Comm communicator = MPI_COMM_WORLD);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int numInterfaces() const noexcept { return numInterfaces_; }
  int numLocalElements() const noexcept { return numLocalElements_; }
  int numVolumeNodes() const noexcept { return numVolumeNodes_; }
  int numFaceNodes() const noexcept { return numFaceNodes_; }
  int numNeighbors() const noexcept {
    return static_cast<int>(neighborRanks_.size());
  }
  MPI_Comm communicator() const noexcept { return communicator_; }

  // Split-phase exchange used to overlap remote face communication with
  // element-local work. Only one exchange may be active on a cache at a
  // time. The returned storage belongs to this cache and is reused by the
  // next exchange.
  void beginExchangeFaceStates(const Field3D& localField) const;
  const std::vector<Eigen::MatrixXd>& finishExchangeFaceStates() const;
  const std::vector<Eigen::MatrixXd>& exchangeFaceStates(
      const Field3D& localField) const;
  // Face-only data in local interface/node ordering. Used for projected
  // viscous fluxes without allocating redundant volume fields. Reception
  // applies exactly the same neighbor permutation as conservative traces.
  const std::vector<Eigen::MatrixXd>& exchangeFaceData(
      int numVariables, const std::vector<Eigen::MatrixXd>& localFaces) const;
  void validateFor(const StaticLocalMesh3D& localMesh,
                   const OrthonormalLegendre3D& reference) const;
  bool exchangeInProgress() const noexcept { return exchangeInProgress_; }
  const std::vector<Eigen::MatrixXd>& canonicalScaledNormals() const
      noexcept {
    return canonicalScaledNormals_;
  }

 private:
  struct ExchangeEntry3D {
    int rank = -1;
    int keyElement = -1;
    int keyLocalFace = -1;
    int interfaceIndex = -1;
    int localElement = -1;
    int localFaceInElement = -1;
    FacePermutation3D neighborPermutation;
  };

  MPI_Comm communicator_ = MPI_COMM_WORLD;
  const Mesh3D* meshIdentity_ = nullptr;
  void startPackedExchange(int numVariables) const;
  int rank_ = 0;
  int size_ = 1;
  int numInterfaces_ = 0;
  int numLocalElements_ = 0;
  int numVolumeNodes_ = 0;
  int numNodes1D_ = 0;
  int numFaceNodes_ = 0;
  Eigen::MatrixXi faceNodeIndices_;
  std::vector<ExchangeEntry3D> sendEntries_;
  std::vector<ExchangeEntry3D> receiveEntries_;
  std::vector<int> sendFaceCounts_;
  std::vector<int> receiveFaceCounts_;
  std::vector<int> sendFaceDisplacements_;
  std::vector<int> receiveFaceDisplacements_;
  std::vector<int> neighborRanks_;
  mutable bool exchangeInProgress_ = false;
  mutable int activeNumVars_ = 0;
  mutable std::vector<double> sendData_;
  mutable std::vector<double> receiveData_;
#if DGSEM_USE_MPI
  mutable std::vector<MPI_Request> requests_;
#endif
  mutable std::vector<Eigen::MatrixXd> ghostFaceStates_;
  std::vector<Eigen::MatrixXd> canonicalScaledNormals_;
};

const std::vector<Eigen::MatrixXd>& exchangeMPIInterfaceFaceStates3D(
    const Field3D& localField,
    const MPIInterfaceExchangeCache3D& exchangeCache);

}  // namespace dgsem
