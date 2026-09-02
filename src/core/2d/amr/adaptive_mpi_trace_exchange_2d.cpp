#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

std::vector<int> displacementsFromCounts(const std::vector<int>& counts) {
  std::vector<int> displacements(counts.size(), 0);
  for (int rank = 1; rank < static_cast<int>(counts.size()); ++rank) {
    displacements[static_cast<std::size_t>(rank)] =
        displacements[static_cast<std::size_t>(rank - 1)] +
        counts[static_cast<std::size_t>(rank - 1)];
  }
  return displacements;
}

int totalCount(const std::vector<int>& counts) {
  int total = 0;
  for (const int count : counts) {
    total += count;
  }
  return total;
}

Eigen::MatrixXd reverseRows(const Eigen::MatrixXd& values) {
  Eigen::MatrixXd reversed(values.rows(), values.cols());
  for (int row = 0; row < values.rows(); ++row) {
    reversed.row(row) = values.row(values.rows() - 1 - row);
  }
  return reversed;
}

int firstExactlyZeroRow(const Eigen::MatrixXd& values) {
  for (int row = 0; row < values.rows(); ++row) {
    if ((values.row(row).array() == 0.0).all()) {
      return row;
    }
  }
  return -1;
}

std::string formatRow(const Eigen::MatrixXd& values, int row) {
  std::ostringstream stream;
  stream.precision(17);
  stream << values.row(row);
  return stream.str();
}

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode == MPI_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(context) + " failed.");
}

std::vector<int> scaled(const std::vector<int>& values, int factor) {
  std::vector<int> result(values.size(), 0);
  for (int rank = 0; rank < static_cast<int>(values.size()); ++rank) {
    result[static_cast<std::size_t>(rank)] =
        factor * values[static_cast<std::size_t>(rank)];
  }
  return result;
}

void exchangeNeighborData(const std::vector<double>& sendData,
                          std::vector<double>& receiveData,
                          const std::vector<int>& sendCounts,
                          const std::vector<int>& receiveCounts,
                          const std::vector<int>& sendDisplacements,
                          const std::vector<int>& receiveDisplacements,
                          const std::vector<int>& neighborRanks,
                          int stride, int tag, MPI_Comm communicator) {
  std::vector<MPI_Request> requests;
  requests.reserve(2 * neighborRanks.size());
  for (const int neighborRank : neighborRanks) {
    const int count = receiveCounts[static_cast<std::size_t>(neighborRank)] *
                      stride;
    if (count == 0) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Irecv(receiveData.data() +
                      receiveDisplacements[static_cast<std::size_t>(
                          neighborRank)] *
                          stride,
                  count, MPI_DOUBLE, neighborRank, tag, communicator,
                  &request),
        "MPI_Irecv adaptive trace state");
    requests.push_back(request);
  }
  for (const int neighborRank : neighborRanks) {
    const int count = sendCounts[static_cast<std::size_t>(neighborRank)] *
                      stride;
    if (count == 0) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Isend(sendData.data() +
                      sendDisplacements[static_cast<std::size_t>(
                          neighborRank)] *
                          stride,
                  count, MPI_DOUBLE, neighborRank, tag, communicator,
                  &request),
        "MPI_Isend adaptive trace state");
    requests.push_back(request);
  }
  if (!requests.empty()) {
    checkMpiError(
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE),
        "MPI_Waitall adaptive trace state");
  }
}

#endif

}  // namespace

std::array<std::uint64_t,
           AdaptiveMPITraceExchangeCache2D::kKeyWords>
AdaptiveMPITraceExchangeCache2D::canonicalRelationKey(
    const DistributedLeafNeighbor2D& neighbor) {
  AdaptiveFace2D first;
  AdaptiveFace2D second;
  std::uint64_t relationKind = 0;
  std::uint64_t mortarHalf = 0;

  if (neighbor.relation ==
      DistributedLeafFaceRelation2D::kConforming) {
    first = std::min(neighbor.localFace, neighbor.remoteFace);
    second = std::max(neighbor.localFace, neighbor.remoteFace);
  } else {
    relationKind = 1;
    mortarHalf = static_cast<std::uint64_t>(neighbor.mortarHalf + 1);
    if (neighbor.relation ==
        DistributedLeafFaceRelation2D::kLocalCoarse) {
      first = neighbor.localFace;
      second = neighbor.remoteFace;
    } else {
      first = neighbor.remoteFace;
      second = neighbor.localFace;
    }
  }

  return {relationKind,
          first.cell.rootId(),
          first.cell.mortonPath(),
          static_cast<std::uint64_t>(first.cell.level()),
          static_cast<std::uint64_t>(first.localFace),
          second.cell.rootId(),
          second.cell.mortonPath(),
          static_cast<std::uint64_t>(second.cell.level()),
          static_cast<std::uint64_t>(second.localFace),
          mortarHalf,
          static_cast<std::uint64_t>(neighbor.remoteNodesReversed),
          static_cast<std::uint64_t>(neighbor.periodic)};
}

bool AdaptiveMPITraceExchangeCache2D::entryLess(
    const ExchangeEntry2D& lhs, const ExchangeEntry2D& rhs) {
  if (lhs.neighborRank != rhs.neighborRank) {
    return lhs.neighborRank < rhs.neighborRank;
  }
  if (lhs.key != rhs.key) {
    return lhs.key < rhs.key;
  }
  return lhs.relationIndex < rhs.relationIndex;
}

AdaptiveMPITraceExchangeCache2D::AdaptiveMPITraceExchangeCache2D(
    const DistributedLeafDirectory2D& directory,
    const OrthonormalLegendre2D& reference, MPI_Comm communicator)
    : communicator_(communicator),
      numLocalLeaves_(directory.numLocalLeaves()),
      numRemoteRelations_(
          static_cast<int>(directory.remoteNeighbors().size())),
      numVolumeNodes_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      directory_(&directory),
      faceNodeIndices_(reference.faceNodeIndices()),
      mortarTransfer_(reference) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
  if (rank_ != directory.rank() || size_ != directory.size()) {
    throw std::invalid_argument(
        "Adaptive trace exchange communicator does not match its directory.");
  }

  entries_.reserve(static_cast<std::size_t>(numRemoteRelations_));
  for (int relationIndex = 0; relationIndex < numRemoteRelations_;
       ++relationIndex) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[static_cast<std::size_t>(relationIndex)];
    entries_.push_back({neighbor.neighborRank,
                        relationIndex,
                        directory.localIndex(neighbor.localFace.cell),
                        neighbor.localFace.localFace,
                        canonicalRelationKey(neighbor)});
  }
  std::sort(entries_.begin(), entries_.end(), entryLess);

  sendCounts_.assign(static_cast<std::size_t>(size_), 0);
  receiveCounts_.assign(static_cast<std::size_t>(size_), 0);
  for (const ExchangeEntry2D& entry : entries_) {
    ++sendCounts_[static_cast<std::size_t>(entry.neighborRank)];
  }
  checkMpiError(MPI_Alltoall(sendCounts_.data(), 1, MPI_INT,
                             receiveCounts_.data(), 1, MPI_INT,
                             communicator_),
                "MPI_Alltoall adaptive trace relation counts");
  for (int sourceRank = 0; sourceRank < size_; ++sourceRank) {
    if (receiveCounts_[static_cast<std::size_t>(sourceRank)] !=
        sendCounts_[static_cast<std::size_t>(sourceRank)]) {
      throw std::invalid_argument(
          "Adaptive trace exchange relation count mismatch.");
    }
    if (sourceRank != rank_ &&
        sendCounts_[static_cast<std::size_t>(sourceRank)] > 0) {
      neighborRanks_.push_back(sourceRank);
    }
  }
  sendDisplacements_ = displacementsFromCounts(sendCounts_);
  receiveDisplacements_ = displacementsFromCounts(receiveCounts_);

  std::vector<std::uint64_t> sendKeys(
      kKeyWords * entries_.size(), std::uint64_t{0});
  std::size_t keyOffset = 0;
  for (const ExchangeEntry2D& entry : entries_) {
    for (const std::uint64_t word : entry.key) {
      sendKeys[keyOffset++] = word;
    }
  }
  const std::vector<int> sendKeyCounts =
      scaled(sendCounts_, static_cast<int>(kKeyWords));
  const std::vector<int> receiveKeyCounts =
      scaled(receiveCounts_, static_cast<int>(kKeyWords));
  const std::vector<int> sendKeyDisplacements =
      scaled(sendDisplacements_, static_cast<int>(kKeyWords));
  const std::vector<int> receiveKeyDisplacements =
      scaled(receiveDisplacements_, static_cast<int>(kKeyWords));
  std::vector<std::uint64_t> receiveKeys(
      static_cast<std::size_t>(totalCount(receiveKeyCounts)),
      std::uint64_t{0});
  checkMpiError(
      MPI_Alltoallv(sendKeys.empty() ? nullptr : sendKeys.data(),
                    sendKeyCounts.data(), sendKeyDisplacements.data(),
                    MPI_UINT64_T,
                    receiveKeys.empty() ? nullptr : receiveKeys.data(),
                    receiveKeyCounts.data(), receiveKeyDisplacements.data(),
                    MPI_UINT64_T, communicator_),
      "MPI_Alltoallv adaptive trace relation keys");
  if (receiveKeys != sendKeys) {
    throw std::invalid_argument(
        "Adaptive trace exchange canonical relation key mismatch.");
  }
#else
  rank_ = directory.rank();
  size_ = directory.size();
  if (size_ != 1 || numRemoteRelations_ != 0) {
    throw std::logic_error(
        "Adaptive MPI trace exchange requires DGSEM_ENABLE_MPI=ON for "
        "cross-rank relations.");
  }
#endif
}

std::vector<Eigen::MatrixXd>
AdaptiveMPITraceExchangeCache2D::exchangeFaceStates(
    const Field2D& localField,
    const AdaptiveMPITraceStateTransform2D& outgoingTransform) const {
  if (numLocalLeaves_ == 0) {
    if (!localField.empty()) {
      throw std::invalid_argument(
          "Adaptive trace exchange expected an empty local field.");
    }
  } else if (localField.numElements() != numLocalLeaves_ ||
             localField.numNodesPerElement() != numVolumeNodes_) {
    throw std::invalid_argument(
        "Adaptive trace exchange local field shape mismatch.");
  }
  if (numRemoteRelations_ == 0) {
    return {};
  }

#if DGSEM_USE_MPI
  const int numVariables = localField.numVars();
  const int traceStride = numFaceNodes_ * numVariables;
  std::vector<double> sendData(
      static_cast<std::size_t>(traceStride * numRemoteRelations_), 0.0);
  int offset = 0;
  for (const ExchangeEntry2D& entry : entries_) {
    Eigen::MatrixXd rawLocal(numFaceNodes_, numVariables);
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      const int volumeNode = faceNodeIndices_(entry.localFace, localNode);
      for (int variable = 0; variable < numVariables; ++variable) {
        rawLocal(localNode, variable) =
            localField.var(variable)(volumeNode, entry.localElement);
      }
    }
    const DistributedLeafNeighbor2D& neighbor =
        directory_->remoteNeighbors()[
            static_cast<std::size_t>(entry.relationIndex)];
    const Eigen::MatrixXd outgoing =
        outgoingTransform
            ? outgoingTransform(neighbor, entry.localElement, rawLocal)
            : std::move(rawLocal);
    if (outgoing.rows() != numFaceNodes_ ||
        outgoing.cols() != numVariables) {
      throw std::invalid_argument(
          "Adaptive trace outgoing transform shape mismatch.");
    }
    if (!outgoing.allFinite()) {
      throw std::runtime_error(
          "Adaptive trace exchange rank " + std::to_string(rank_) +
          " attempted to send a non-finite state payload to rank " +
          std::to_string(entry.neighborRank) + " for relation " +
          std::to_string(entry.relationIndex) + ", CellId(root=" +
          std::to_string(neighbor.localFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.localFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.localFace.cell.level()) +
          "), local_element=" + std::to_string(entry.localElement) +
          ", local_face=" + std::to_string(entry.localFace) + ".");
    }
    const int zeroOutgoingRow =
        outgoingTransform ? firstExactlyZeroRow(outgoing) : -1;
    if (zeroOutgoingRow >= 0) {
      throw std::runtime_error(
          "Adaptive trace exchange rank " + std::to_string(rank_) +
          " attempted to send an exactly zero state payload to rank " +
          std::to_string(entry.neighborRank) + " for relation " +
          std::to_string(entry.relationIndex) + ", CellId(root=" +
          std::to_string(neighbor.localFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.localFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.localFace.cell.level()) +
          "), local_element=" + std::to_string(entry.localElement) +
          ", local_face=" + std::to_string(entry.localFace) +
          ", face_node=" + std::to_string(zeroOutgoingRow) + ", U=[" +
          formatRow(outgoing, zeroOutgoingRow) + "].");
    }
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      for (int variable = 0; variable < numVariables; ++variable) {
        sendData[static_cast<std::size_t>(offset++)] =
            outgoing(localNode, variable);
      }
    }
  }
  if (offset != traceStride * numRemoteRelations_) {
    throw std::logic_error(
        "Adaptive trace exchange state packing count mismatch.");
  }

  std::vector<double> receiveData(
      sendData.size(), std::numeric_limits<double>::quiet_NaN());
  exchangeNeighborData(sendData, receiveData, sendCounts_, receiveCounts_,
                       sendDisplacements_, receiveDisplacements_,
                       neighborRanks_, traceStride, 27101, communicator_);

  std::vector<Eigen::MatrixXd> remoteStates(
      static_cast<std::size_t>(numRemoteRelations_));
  offset = 0;
  for (const ExchangeEntry2D& entry : entries_) {
    Eigen::MatrixXd rawRemote(numFaceNodes_, numVariables);
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      for (int variable = 0; variable < numVariables; ++variable) {
        rawRemote(localNode, variable) =
            receiveData[static_cast<std::size_t>(offset++)];
      }
    }

    const DistributedLeafNeighbor2D& neighbor =
        directory_->remoteNeighbors()[
            static_cast<std::size_t>(entry.relationIndex)];
    Eigen::MatrixXd relationState;
    if (neighbor.relation == DistributedLeafFaceRelation2D::kLocalFine) {
      if (outgoingTransform) {
        // The remote rank owns the coarse cell and has already evaluated its
        // (possibly positivity-scaled) face polynomial on this half mortar.
        relationState = std::move(rawRemote);
      } else {
        const Eigen::MatrixXd& forward =
            neighbor.mortarHalf == 0 ? mortarTransfer_.forwardLower()
                                     : mortarTransfer_.forwardUpper();
        relationState = forward * rawRemote;
      }
      if (neighbor.remoteNodesReversed) {
        relationState = reverseRows(relationState);
      }
    } else {
      relationState = neighbor.remoteNodesReversed
                          ? reverseRows(rawRemote)
                          : std::move(rawRemote);
    }
    if (!relationState.allFinite()) {
      throw std::runtime_error(
          "Adaptive trace exchange rank " + std::to_string(rank_) +
          " received an incomplete or non-finite state payload from rank " +
          std::to_string(entry.neighborRank) + " for relation " +
          std::to_string(entry.relationIndex) + ", local CellId(root=" +
          std::to_string(neighbor.localFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.localFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.localFace.cell.level()) +
          "), remote CellId(root=" +
          std::to_string(neighbor.remoteFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.remoteFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.remoteFace.cell.level()) + ").");
    }
    const int zeroIncomingRow =
        outgoingTransform ? firstExactlyZeroRow(relationState) : -1;
    if (zeroIncomingRow >= 0) {
      throw std::runtime_error(
          "Adaptive trace exchange rank " + std::to_string(rank_) +
          " received an exactly zero state payload from rank " +
          std::to_string(entry.neighborRank) + " for relation " +
          std::to_string(entry.relationIndex) + ", local CellId(root=" +
          std::to_string(neighbor.localFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.localFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.localFace.cell.level()) +
          "), remote CellId(root=" +
          std::to_string(neighbor.remoteFace.cell.rootId()) + ",path=" +
          std::to_string(neighbor.remoteFace.cell.mortonPath()) + ",level=" +
          std::to_string(neighbor.remoteFace.cell.level()) +
          "), face_node=" + std::to_string(zeroIncomingRow) + ", U=[" +
          formatRow(relationState, zeroIncomingRow) + "].");
    }
    remoteStates[static_cast<std::size_t>(entry.relationIndex)] =
        std::move(relationState);
  }
  return remoteStates;
#else
  return {};
#endif
}

bool AdaptiveMPITraceExchangeCache2D::ownsAuthoritativeFlux(
    int relationIndex) const {
  if (relationIndex < 0 || relationIndex >= numRemoteRelations_) {
    throw std::out_of_range(
        "Adaptive trace flux relation index is out of range.");
  }
  const DistributedLeafNeighbor2D& neighbor =
      directory_->remoteNeighbors()[static_cast<std::size_t>(relationIndex)];
  if (neighbor.relation == DistributedLeafFaceRelation2D::kLocalFine) {
    return true;
  }
  if (neighbor.relation == DistributedLeafFaceRelation2D::kLocalCoarse) {
    return false;
  }
  return neighbor.localFace < neighbor.remoteFace;
}

std::vector<Eigen::MatrixXd>
AdaptiveMPITraceExchangeCache2D::exchangeAuthoritativeFluxes(
    const std::vector<Eigen::MatrixXd>& locallyComputedFluxes,
    int numVariables) const {
  if (numVariables < 1) {
    throw std::invalid_argument(
        "Adaptive authoritative flux exchange requires numVariables >= 1.");
  }
  if (static_cast<int>(locallyComputedFluxes.size()) !=
      numRemoteRelations_) {
    throw std::invalid_argument(
        "Adaptive authoritative flux relation count mismatch.");
  }
  for (int relationIndex = 0; relationIndex < numRemoteRelations_;
       ++relationIndex) {
    const Eigen::MatrixXd& flux = locallyComputedFluxes[
        static_cast<std::size_t>(relationIndex)];
    if (ownsAuthoritativeFlux(relationIndex)) {
      if (flux.rows() != numFaceNodes_ || flux.cols() != numVariables) {
        throw std::invalid_argument(
            "Adaptive authoritative owner flux matrix shape mismatch.");
      }
    } else if (flux.size() != 0) {
      throw std::invalid_argument(
          "Adaptive nonowner must not compute a cross-rank numerical flux.");
    }
  }
  if (numRemoteRelations_ == 0) {
    return {};
  }

#if DGSEM_USE_MPI
  const int fluxStride = numFaceNodes_ * numVariables;
  std::vector<double> sendData(
      static_cast<std::size_t>(fluxStride * numRemoteRelations_), 0.0);
  int offset = 0;
  for (const ExchangeEntry2D& entry : entries_) {
    if (ownsAuthoritativeFlux(entry.relationIndex)) {
      const Eigen::MatrixXd& flux = locallyComputedFluxes[
          static_cast<std::size_t>(entry.relationIndex)];
      for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
        for (int variable = 0; variable < numVariables; ++variable) {
          sendData[static_cast<std::size_t>(offset++)] =
              flux(localNode, variable);
        }
      }
    } else {
      offset += fluxStride;
    }
  }
  if (offset != fluxStride * numRemoteRelations_) {
    throw std::logic_error(
        "Adaptive authoritative flux packing count mismatch.");
  }

  std::vector<double> receiveData(sendData.size(), 0.0);
  exchangeNeighborData(sendData, receiveData, sendCounts_, receiveCounts_,
                       sendDisplacements_, receiveDisplacements_,
                       neighborRanks_, fluxStride, 27102, communicator_);

  std::vector<Eigen::MatrixXd> localOutwardFluxes(
      static_cast<std::size_t>(numRemoteRelations_));
  offset = 0;
  for (const ExchangeEntry2D& entry : entries_) {
    Eigen::MatrixXd remoteFlux(numFaceNodes_, numVariables);
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      for (int variable = 0; variable < numVariables; ++variable) {
        remoteFlux(localNode, variable) =
            receiveData[static_cast<std::size_t>(offset++)];
      }
    }

    if (ownsAuthoritativeFlux(entry.relationIndex)) {
      localOutwardFluxes[static_cast<std::size_t>(entry.relationIndex)] =
          locallyComputedFluxes[
              static_cast<std::size_t>(entry.relationIndex)];
      continue;
    }
    const DistributedLeafNeighbor2D& neighbor =
        directory_->remoteNeighbors()[
            static_cast<std::size_t>(entry.relationIndex)];
    if (neighbor.remoteNodesReversed) {
      remoteFlux = reverseRows(remoteFlux);
    }
    localOutwardFluxes[static_cast<std::size_t>(entry.relationIndex)] =
        -remoteFlux;
  }
  return localOutwardFluxes;
#else
  return {};
#endif
}

std::vector<Eigen::MatrixXd> exchangeAdaptiveMPITraceStates2D(
    const Field2D& localField,
    const AdaptiveMPITraceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeFaceStates(localField);
}

std::vector<Eigen::MatrixXd> exchangeAdaptiveMPIAuthoritativeFluxes2D(
    const std::vector<Eigen::MatrixXd>& locallyComputedFluxes,
    int numVariables,
    const AdaptiveMPITraceExchangeCache2D& exchangeCache) {
  return exchangeCache.exchangeAuthoritativeFluxes(
      locallyComputedFluxes, numVariables);
}

}  // namespace dgsem
