#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

class MPIInterfaceExchangeCache2D final {
 public:
  MPIInterfaceExchangeCache2D(
      const StaticLocalMesh2D& localMesh,
      const OrthonormalLegendre2D& reference,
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

  std::vector<Eigen::MatrixXd> exchangeFaceField(
      const Field2D& localField) const;

  std::vector<Eigen::MatrixXd> exchangeFaceMatrices(
      const std::vector<Eigen::MatrixXd>& localFaceMatrices) const;

  std::vector<Eigen::MatrixXd> exchangeFaceStates(
      const Field2D& localField) const;

 private:
  struct ExchangeEntry2D {
    int rank = -1;
    int keyElement = -1;
    int keyLocalFace = -1;
    int interfaceIndex = -1;
    int localElement = -1;
    int localFaceInElement = -1;
    int neighborStartNode = 0;
    int neighborNodeIncrement = 1;
  };

  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
  int numInterfaces_ = 0;
  int numLocalElements_ = 0;
  int numVolumeNodes_ = 0;
  int numFaceNodes_ = 0;
  Eigen::MatrixXi faceNodeIndices_;
  std::vector<ExchangeEntry2D> sendEntries_;
  std::vector<ExchangeEntry2D> receiveEntries_;
  std::vector<int> sendFaceCounts_;
  std::vector<int> receiveFaceCounts_;
  std::vector<int> sendFaceDisplacements_;
  std::vector<int> receiveFaceDisplacements_;
  std::vector<int> neighborRanks_;
};

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache);

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator = MPI_COMM_WORLD);

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceMatrices2D(
    const std::vector<Eigen::MatrixXd>& localFaceMatrices,
    const MPIInterfaceExchangeCache2D& exchangeCache);

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache);

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
