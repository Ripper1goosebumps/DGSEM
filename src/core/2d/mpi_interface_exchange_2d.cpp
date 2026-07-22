#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {

#if DGSEM_USE_MPI
namespace {

void checkMpiError(int errorCode, const char* context) {
  if (errorCode == MPI_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(context) + " failed.");
}

std::vector<int> scaledCounts(const std::vector<int>& counts, int scale) {
  std::vector<int> scaled(counts.size(), 0);
  for (int i = 0; i < static_cast<int>(counts.size()); ++i) {
    scaled[i] = counts[i] * scale;
  }
  return scaled;
}

std::vector<int> displacementsFromCounts(const std::vector<int>& counts) {
  std::vector<int> displacements(counts.size(), 0);
  for (int i = 1; i < static_cast<int>(counts.size()); ++i) {
    displacements[i] = displacements[i - 1] + counts[i - 1];
  }
  return displacements;
}

int totalCount(const std::vector<int>& counts) {
  int total = 0;
  for (int count : counts) {
    total += count;
  }
  return total;
}

void validateInterfaceFace(const StaticMeshMPIInterfaceFace2D& face,
                           const StaticLocalMesh2D& localMesh,
                           int interfaceIndex, int rank, int size,
                           int numFaceNodes) {
  if (face.localElement < 0 ||
      face.localElement >= localMesh.numLocalElements()) {
    throw std::out_of_range(
        "MPI interface face local element is out of range.");
  }
  if (face.neighborRank < 0 || face.neighborRank >= size ||
      face.neighborRank == rank) {
    throw std::invalid_argument(
        "MPI interface face has an invalid neighbor rank.");
  }
  if (face.localFaceInElement < 0 ||
      face.localFaceInElement >= OrthonormalLegendre2D::kNumFaces ||
      face.neighborLocalFaceInElement < 0 ||
      face.neighborLocalFaceInElement >= OrthonormalLegendre2D::kNumFaces) {
    throw std::out_of_range(
        "MPI interface face local face index is out of range.");
  }
  for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
    const int neighborNode = face.matchedNeighborNode(localNode);
    if (neighborNode < 0 || neighborNode >= numFaceNodes) {
      throw std::out_of_range(
          "MPI interface face neighbor node traversal is out of range.");
    }
  }
  if (interfaceIndex < 0) {
    throw std::out_of_range("MPI interface face index is out of range.");
  }
}

void exchangeNeighborData(const std::vector<double>& sendData,
                          std::vector<double>& receiveData,
                          const std::vector<int>& sendCounts,
                          const std::vector<int>& receiveCounts,
                          const std::vector<int>& sendDisplacements,
                          const std::vector<int>& receiveDisplacements,
                          const std::vector<int>& neighborRanks, int stride,
                          int tag, MPI_Comm communicator) {
  std::vector<MPI_Request> requests;
  requests.reserve(2 * neighborRanks.size());

  for (int neighbor : neighborRanks) {
    const int count = receiveCounts[neighbor] * stride;
    if (count == 0) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Irecv(receiveData.data() + receiveDisplacements[neighbor] * stride,
                  count, MPI_DOUBLE, neighbor, tag, communicator, &request),
        "MPI_Irecv interface data");
    requests.push_back(request);
  }
  for (int neighbor : neighborRanks) {
    const int count = sendCounts[neighbor] * stride;
    if (count == 0) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Isend(sendData.data() + sendDisplacements[neighbor] * stride,
                  count, MPI_DOUBLE, neighbor, tag, communicator, &request),
        "MPI_Isend interface data");
    requests.push_back(request);
  }
  if (!requests.empty()) {
    checkMpiError(
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE),
        "MPI_Waitall interface data");
  }
}

}  // namespace

MPIInterfaceExchangeCache2D::MPIInterfaceExchangeCache2D(
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator)
    : communicator_(communicator),
      numInterfaces_(
          static_cast<int>(localMesh.mpiInterfaceFaces().size())),
      numLocalElements_(localMesh.numLocalElements()),
      numVolumeNodes_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      faceNodeIndices_(reference.faceNodeIndices()) {
  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");

  sendFaceCounts_.assign(size_, 0);
  receiveFaceCounts_.assign(size_, 0);
  std::vector<int> expectedReceiveFaceCounts(size_, 0);
  sendEntries_.reserve(numInterfaces_);
  receiveEntries_.reserve(numInterfaces_);

  for (int interfaceIndex = 0; interfaceIndex < numInterfaces_;
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& face =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    validateInterfaceFace(face, localMesh, interfaceIndex, rank_, size_,
                          numFaceNodes_);

    const int ownedGlobalElement = localMesh.globalElement(face.localElement);
    sendEntries_.push_back({face.neighborRank,
                            ownedGlobalElement,
                            face.localFaceInElement,
                            interfaceIndex,
                            face.localElement,
                            face.localFaceInElement,
                            0,
                            1});
    receiveEntries_.push_back({face.neighborRank,
                               face.neighborGlobalElement,
                               face.neighborLocalFaceInElement,
                               interfaceIndex,
                               face.localElement,
                               face.localFaceInElement,
                               face.neighborStartNode,
                               face.neighborNodeIncrement});
    ++sendFaceCounts_[face.neighborRank];
    ++expectedReceiveFaceCounts[face.neighborRank];
  }

  const auto entryLess = [](const ExchangeEntry2D& lhs,
                            const ExchangeEntry2D& rhs) {
    if (lhs.rank != rhs.rank) {
      return lhs.rank < rhs.rank;
    }
    if (lhs.keyElement != rhs.keyElement) {
      return lhs.keyElement < rhs.keyElement;
    }
    if (lhs.keyLocalFace != rhs.keyLocalFace) {
      return lhs.keyLocalFace < rhs.keyLocalFace;
    }
    return lhs.interfaceIndex < rhs.interfaceIndex;
  };
  std::sort(sendEntries_.begin(), sendEntries_.end(), entryLess);
  std::sort(receiveEntries_.begin(), receiveEntries_.end(), entryLess);

  checkMpiError(MPI_Alltoall(sendFaceCounts_.data(), 1, MPI_INT,
                             receiveFaceCounts_.data(), 1, MPI_INT,
                             communicator_),
                "MPI_Alltoall interface face counts");
  for (int sourceRank = 0; sourceRank < size_; ++sourceRank) {
    if (receiveFaceCounts_[sourceRank] !=
        expectedReceiveFaceCounts[sourceRank]) {
      throw std::invalid_argument(
          "MPI interface exchange face count mismatch.");
    }
    if (sourceRank != rank_ &&
        (sendFaceCounts_[sourceRank] > 0 ||
         receiveFaceCounts_[sourceRank] > 0)) {
      neighborRanks_.push_back(sourceRank);
    }
  }

  sendFaceDisplacements_ = displacementsFromCounts(sendFaceCounts_);
  receiveFaceDisplacements_ = displacementsFromCounts(receiveFaceCounts_);

  std::vector<int> sendKeys(2 * sendEntries_.size(), 0);
  int keyOffset = 0;
  for (const ExchangeEntry2D& entry : sendEntries_) {
    sendKeys[keyOffset++] = entry.keyElement;
    sendKeys[keyOffset++] = entry.keyLocalFace;
  }
  if (keyOffset != totalCount(sendFaceCounts_) * 2) {
    throw std::logic_error("MPI interface key packing count mismatch.");
  }

  const std::vector<int> sendKeyCounts = scaledCounts(sendFaceCounts_, 2);
  const std::vector<int> receiveKeyCounts =
      scaledCounts(receiveFaceCounts_, 2);
  const std::vector<int> sendKeyDisplacements =
      scaledCounts(sendFaceDisplacements_, 2);
  const std::vector<int> receiveKeyDisplacements =
      scaledCounts(receiveFaceDisplacements_, 2);
  std::vector<int> receiveKeys(totalCount(receiveKeyCounts), 0);

  checkMpiError(MPI_Alltoallv(
                    sendKeys.empty() ? nullptr : sendKeys.data(),
                    sendKeyCounts.data(), sendKeyDisplacements.data(), MPI_INT,
                    receiveKeys.empty() ? nullptr : receiveKeys.data(),
                    receiveKeyCounts.data(), receiveKeyDisplacements.data(),
                    MPI_INT, communicator_),
                "MPI_Alltoallv interface keys");

  if (static_cast<int>(receiveKeys.size()) !=
      2 * static_cast<int>(receiveEntries_.size())) {
    throw std::invalid_argument(
        "MPI interface key exchange returned an unexpected size.");
  }
  keyOffset = 0;
  for (const ExchangeEntry2D& entry : receiveEntries_) {
    const int receivedElement = receiveKeys[keyOffset++];
    const int receivedLocalFace = receiveKeys[keyOffset++];
    if (receivedElement != entry.keyElement ||
        receivedLocalFace != entry.keyLocalFace) {
      throw std::invalid_argument(
          "MPI interface ghost exchange key mismatch.");
    }
  }
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceField(
    const Field2D& localField) const {
  if (numLocalElements_ == 0) {
    if (!localField.empty()) {
      throw std::invalid_argument(
          "MPI interface exchange expected an empty local field.");
    }
  } else if (localField.numElements() != numLocalElements_ ||
             localField.numNodesPerElement() != numVolumeNodes_) {
    throw std::invalid_argument(
        "MPI interface exchange local field shape mismatch.");
  }

  const int numVars = localField.numVars();
  const int faceStateStride = numVars * numFaceNodes_;
  std::vector<double> sendData(faceStateStride * sendEntries_.size(), 0.0);

  int offset = 0;
  for (const ExchangeEntry2D& entry : sendEntries_) {
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      const int volumeNode =
          faceNodeIndices_(entry.localFaceInElement, localNode);
      for (int variable = 0; variable < numVars; ++variable) {
        sendData[offset++] =
            localField.var(variable)(volumeNode, entry.localElement);
      }
    }
  }
  if (offset != faceStateStride * static_cast<int>(sendEntries_.size())) {
    throw std::logic_error("MPI interface state packing count mismatch.");
  }

  std::vector<double> receiveData(
      faceStateStride * receiveEntries_.size(), 0.0);
  exchangeNeighborData(
      sendData, receiveData, sendFaceCounts_, receiveFaceCounts_,
      sendFaceDisplacements_, receiveFaceDisplacements_, neighborRanks_,
      faceStateStride, 27001, communicator_);

  if (static_cast<int>(receiveData.size()) !=
      faceStateStride * static_cast<int>(receiveEntries_.size())) {
    throw std::invalid_argument(
        "MPI interface state exchange returned an unexpected size.");
  }

  std::vector<Eigen::MatrixXd> states(numInterfaces_);
  for (Eigen::MatrixXd& state : states) {
    state = Eigen::MatrixXd::Zero(numFaceNodes_, numVars);
  }

  offset = 0;
  for (const ExchangeEntry2D& entry : receiveEntries_) {
    Eigen::MatrixXd& state = states[entry.interfaceIndex];
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      const int neighborNode =
          entry.neighborStartNode + localNode * entry.neighborNodeIncrement;
      for (int variable = 0; variable < numVars; ++variable) {
        state(localNode, variable) =
            receiveData[offset + neighborNode * numVars + variable];
      }
    }
    offset += faceStateStride;
  }

  return states;
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceMatrices(
    const std::vector<Eigen::MatrixXd>& localFaceMatrices) const {
  if (static_cast<int>(localFaceMatrices.size()) != numInterfaces_) {
    throw std::invalid_argument(
        "MPI interface matrix exchange face count mismatch.");
  }
  if (numInterfaces_ == 0) {
    return {};
  }

  const int numVars = static_cast<int>(localFaceMatrices.front().cols());
  if (numVars < 0) {
    throw std::invalid_argument(
        "MPI interface matrix exchange variable count mismatch.");
  }
  for (const Eigen::MatrixXd& faceMatrix : localFaceMatrices) {
    if (faceMatrix.rows() != numFaceNodes_ || faceMatrix.cols() != numVars) {
      throw std::invalid_argument(
          "MPI interface matrix exchange local matrix shape mismatch.");
    }
  }

  const int faceStateStride = numVars * numFaceNodes_;
  std::vector<double> sendData(faceStateStride * sendEntries_.size(), 0.0);

  int offset = 0;
  for (const ExchangeEntry2D& entry : sendEntries_) {
    const Eigen::MatrixXd& faceMatrix =
        localFaceMatrices[entry.interfaceIndex];
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      for (int variable = 0; variable < numVars; ++variable) {
        sendData[offset++] = faceMatrix(localNode, variable);
      }
    }
  }
  if (offset != faceStateStride * static_cast<int>(sendEntries_.size())) {
    throw std::logic_error(
        "MPI interface matrix exchange packing count mismatch.");
  }

  std::vector<double> receiveData(
      faceStateStride * receiveEntries_.size(), 0.0);
  exchangeNeighborData(
      sendData, receiveData, sendFaceCounts_, receiveFaceCounts_,
      sendFaceDisplacements_, receiveFaceDisplacements_, neighborRanks_,
      faceStateStride, 27002, communicator_);

  if (static_cast<int>(receiveData.size()) !=
      faceStateStride * static_cast<int>(receiveEntries_.size())) {
    throw std::invalid_argument(
        "MPI interface matrix exchange returned an unexpected size.");
  }

  std::vector<Eigen::MatrixXd> matrices(numInterfaces_);
  for (Eigen::MatrixXd& matrix : matrices) {
    matrix = Eigen::MatrixXd::Zero(numFaceNodes_, numVars);
  }

  offset = 0;
  for (const ExchangeEntry2D& entry : receiveEntries_) {
    Eigen::MatrixXd& matrix = matrices[entry.interfaceIndex];
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      const int neighborNode =
          entry.neighborStartNode + localNode * entry.neighborNodeIncrement;
      for (int variable = 0; variable < numVars; ++variable) {
        matrix(localNode, variable) =
            receiveData[offset + neighborNode * numVars + variable];
      }
    }
    offset += faceStateStride;
  }

  return matrices;
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceStates(
    const Field2D& localField) const {
  return exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator) {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return exchangeCache.exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceMatrices2D(
    const std::vector<Eigen::MatrixXd>& localFaceMatrices,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceMatrices(localFaceMatrices);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceStates(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator) {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return exchangeCache.exchangeFaceStates(localField);
}

#else

MPIInterfaceExchangeCache2D::MPIInterfaceExchangeCache2D(
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator)
    : communicator_(communicator),
      numInterfaces_(
          static_cast<int>(localMesh.mpiInterfaceFaces().size())),
      numLocalElements_(localMesh.numLocalElements()),
      numVolumeNodes_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      faceNodeIndices_(reference.faceNodeIndices()) {
  if (!localMesh.mpiInterfaceFaces().empty()) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache2D requires DGSEM_ENABLE_MPI=ON when "
        "the local mesh contains MPI interface faces.");
  }
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceField(
    const Field2D& localField) const {
  if (numLocalElements_ == 0) {
    if (!localField.empty()) {
      throw std::invalid_argument(
          "MPI interface exchange expected an empty local field.");
    }
  } else if (localField.numElements() != numLocalElements_ ||
             localField.numNodesPerElement() != numVolumeNodes_) {
    throw std::invalid_argument(
        "MPI interface exchange local field shape mismatch.");
  }
  return {};
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceMatrices(
    const std::vector<Eigen::MatrixXd>& localFaceMatrices) const {
  if (static_cast<int>(localFaceMatrices.size()) != numInterfaces_) {
    throw std::invalid_argument(
        "MPI interface matrix exchange face count mismatch.");
  }
  if (numInterfaces_ != 0) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache2D requires DGSEM_ENABLE_MPI=ON when "
        "the local mesh contains MPI interface faces.");
  }
  return {};
}

std::vector<Eigen::MatrixXd> MPIInterfaceExchangeCache2D::exchangeFaceStates(
    const Field2D& localField) const {
  return exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceField2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator) {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return exchangeCache.exchangeFaceField(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceMatrices2D(
    const std::vector<Eigen::MatrixXd>& localFaceMatrices,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceMatrices(localFaceMatrices);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const MPIInterfaceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceStates(localField);
}

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator) {
  return exchangeMPIInterfaceFaceField2D(localField, localMesh, reference,
                                         communicator);
}

#endif

}  // namespace dgsem
