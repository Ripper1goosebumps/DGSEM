#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {

#if DGSEM_USE_MPI
namespace {

struct ExchangeEntry2D {
  int rank = -1;
  int keyElement = -1;
  int keyLocalFace = -1;
  int interfaceIndex = -1;
};

void checkMpiError(int errorCode, const char* context) {
  if (errorCode == MPI_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(context) + " failed.");
}

bool exchangeEntryLess(const ExchangeEntry2D& lhs,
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

void packInterfaceKeys(const std::vector<ExchangeEntry2D>& entries,
                       const std::vector<int>& counts,
                       std::vector<int>& keys) {
  keys.assign(2 * entries.size(), 0);
  int offset = 0;
  for (const ExchangeEntry2D& entry : entries) {
    keys[offset++] = entry.keyElement;
    keys[offset++] = entry.keyLocalFace;
  }
  if (offset != totalCount(counts) * 2) {
    throw std::logic_error("MPI interface key packing count mismatch.");
  }
}

void validateReceivedKeys(const std::vector<ExchangeEntry2D>& expectedEntries,
                          const std::vector<int>& receivedKeys) {
  if (static_cast<int>(receivedKeys.size()) !=
      2 * static_cast<int>(expectedEntries.size())) {
    throw std::invalid_argument(
        "MPI interface key exchange returned an unexpected size.");
  }

  int offset = 0;
  for (const ExchangeEntry2D& entry : expectedEntries) {
    const int receivedElement = receivedKeys[offset++];
    const int receivedLocalFace = receivedKeys[offset++];
    if (receivedElement != entry.keyElement ||
        receivedLocalFace != entry.keyLocalFace) {
      throw std::invalid_argument(
          "MPI interface ghost exchange key mismatch.");
    }
  }
}

void packInterfaceStates(const Field2D& localField,
                         const StaticLocalMesh2D& localMesh,
                         const OrthonormalLegendre2D& reference,
                         const std::vector<ExchangeEntry2D>& entries,
                         std::vector<double>& data) {
  const int numVars = localField.numVars();
  const int numFaceNodes = reference.numFaceNodes();
  const int stride = numVars * numFaceNodes;
  data.assign(stride * entries.size(), 0.0);

  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  int offset = 0;
  for (const ExchangeEntry2D& entry : entries) {
    const StaticMeshMPIInterfaceFace2D& face =
        localMesh.mpiInterfaceFaces()[entry.interfaceIndex];
    for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
      const int volumeNode =
          faceNodeIndices(face.localFaceInElement, localNode);
      for (int variable = 0; variable < numVars; ++variable) {
        data[offset++] =
            localField.var(variable)(volumeNode, face.localElement);
      }
    }
  }
}

std::vector<Eigen::MatrixXd> unpackInterfaceStates(
    const Field2D& localField, const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    const std::vector<ExchangeEntry2D>& entries,
    const std::vector<double>& data) {
  const int numVars = localField.numVars();
  const int numFaceNodes = reference.numFaceNodes();
  const int stride = numVars * numFaceNodes;
  if (static_cast<int>(data.size()) != stride * static_cast<int>(entries.size())) {
    throw std::invalid_argument(
        "MPI interface state exchange returned an unexpected size.");
  }

  std::vector<Eigen::MatrixXd> states(localMesh.mpiInterfaceFaces().size());
  for (Eigen::MatrixXd& state : states) {
    state = Eigen::MatrixXd::Zero(numFaceNodes, numVars);
  }

  int offset = 0;
  for (const ExchangeEntry2D& entry : entries) {
    const StaticMeshMPIInterfaceFace2D& face =
        localMesh.mpiInterfaceFaces()[entry.interfaceIndex];
    Eigen::MatrixXd& state = states[entry.interfaceIndex];
    for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
      const int neighborNode = face.matchedNeighborNode(localNode);
      for (int variable = 0; variable < numVars; ++variable) {
        state(localNode, variable) =
            data[offset + neighborNode * numVars + variable];
      }
    }
    offset += stride;
  }

  return states;
}

}  // namespace

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  checkMpiError(MPI_Comm_rank(communicator, &rank), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator, &size), "MPI_Comm_size");

  if (localMesh.numLocalElements() == 0) {
    if (!localField.empty()) {
      throw std::invalid_argument(
          "MPI interface exchange expected an empty local field.");
    }
  } else if (localField.numElements() != localMesh.numLocalElements() ||
             localField.numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "MPI interface exchange local field shape mismatch.");
  }

  std::vector<ExchangeEntry2D> sendEntries;
  std::vector<ExchangeEntry2D> receiveEntries;
  sendEntries.reserve(localMesh.mpiInterfaceFaces().size());
  receiveEntries.reserve(localMesh.mpiInterfaceFaces().size());

  std::vector<int> sendFaceCounts(size, 0);
  std::vector<int> expectedReceiveFaceCounts(size, 0);
  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& face =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    validateInterfaceFace(face, localMesh, interfaceIndex, rank, size,
                          reference.numFaceNodes());

    const int ownedGlobalElement = localMesh.globalElement(face.localElement);
    sendEntries.push_back({face.neighborRank, ownedGlobalElement,
                           face.localFaceInElement, interfaceIndex});
    receiveEntries.push_back({face.neighborRank, face.neighborGlobalElement,
                              face.neighborLocalFaceInElement,
                              interfaceIndex});
    ++sendFaceCounts[face.neighborRank];
    ++expectedReceiveFaceCounts[face.neighborRank];
  }

  std::sort(sendEntries.begin(), sendEntries.end(), exchangeEntryLess);
  std::sort(receiveEntries.begin(), receiveEntries.end(), exchangeEntryLess);

  std::vector<int> receiveFaceCounts(size, 0);
  checkMpiError(MPI_Alltoall(sendFaceCounts.data(), 1, MPI_INT,
                             receiveFaceCounts.data(), 1, MPI_INT,
                             communicator),
                "MPI_Alltoall interface face counts");
  for (int sourceRank = 0; sourceRank < size; ++sourceRank) {
    if (receiveFaceCounts[sourceRank] !=
        expectedReceiveFaceCounts[sourceRank]) {
      throw std::invalid_argument(
          "MPI interface exchange face count mismatch.");
    }
  }

  std::vector<int> sendKeys;
  packInterfaceKeys(sendEntries, sendFaceCounts, sendKeys);
  const std::vector<int> sendKeyCounts = scaledCounts(sendFaceCounts, 2);
  const std::vector<int> receiveKeyCounts =
      scaledCounts(receiveFaceCounts, 2);
  const std::vector<int> sendKeyDisplacements =
      displacementsFromCounts(sendKeyCounts);
  const std::vector<int> receiveKeyDisplacements =
      displacementsFromCounts(receiveKeyCounts);
  std::vector<int> receiveKeys(totalCount(receiveKeyCounts), 0);

  checkMpiError(MPI_Alltoallv(
                    sendKeys.empty() ? nullptr : sendKeys.data(),
                    sendKeyCounts.data(), sendKeyDisplacements.data(), MPI_INT,
                    receiveKeys.empty() ? nullptr : receiveKeys.data(),
                    receiveKeyCounts.data(), receiveKeyDisplacements.data(),
                    MPI_INT, communicator),
                "MPI_Alltoallv interface keys");
  validateReceivedKeys(receiveEntries, receiveKeys);

  std::vector<double> sendData;
  packInterfaceStates(localField, localMesh, reference, sendEntries, sendData);
  const int faceStateStride = localField.numVars() * reference.numFaceNodes();
  const std::vector<int> sendDoubleCounts =
      scaledCounts(sendFaceCounts, faceStateStride);
  const std::vector<int> receiveDoubleCounts =
      scaledCounts(receiveFaceCounts, faceStateStride);
  const std::vector<int> sendDoubleDisplacements =
      displacementsFromCounts(sendDoubleCounts);
  const std::vector<int> receiveDoubleDisplacements =
      displacementsFromCounts(receiveDoubleCounts);
  std::vector<double> receiveData(totalCount(receiveDoubleCounts), 0.0);

  checkMpiError(MPI_Alltoallv(
                    sendData.empty() ? nullptr : sendData.data(),
                    sendDoubleCounts.data(), sendDoubleDisplacements.data(),
                    MPI_DOUBLE,
                    receiveData.empty() ? nullptr : receiveData.data(),
                    receiveDoubleCounts.data(),
                    receiveDoubleDisplacements.data(), MPI_DOUBLE,
                    communicator),
                "MPI_Alltoallv interface states");

  return unpackInterfaceStates(localField, localMesh, reference,
                               receiveEntries, receiveData);
}

#else

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D&,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D&,
    MPI_Comm) {
  if (!localMesh.mpiInterfaceFaces().empty()) {
    throw std::logic_error(
        "exchangeMPIInterfaceFaceStates2D requires DGSEM_ENABLE_MPI=ON when "
        "the local mesh contains MPI interface faces.");
  }
  return {};
}

#endif

}  // namespace dgsem
