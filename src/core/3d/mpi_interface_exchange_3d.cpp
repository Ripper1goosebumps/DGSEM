#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {

#if DGSEM_USE_MPI
namespace {

void checkMpi(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

std::vector<int> scaled(const std::vector<int>& values, int factor) {
  std::vector<int> result(values.size());
  for (int i = 0; i < static_cast<int>(values.size()); ++i) {
    result[i] = factor * values[i];
  }
  return result;
}

std::vector<int> displacements(const std::vector<int>& counts) {
  std::vector<int> result(counts.size(), 0);
  for (int i = 1; i < static_cast<int>(counts.size()); ++i) {
    result[i] = result[i - 1] + counts[i - 1];
  }
  return result;
}

int total(const std::vector<int>& counts) {
  int result = 0;
  for (int count : counts) {
    result += count;
  }
  return result;
}

}  // namespace

MPIInterfaceExchangeCache3D::MPIInterfaceExchangeCache3D(
    const StaticLocalMesh3D& localMesh,
    const OrthonormalLegendre3D& reference, MPI_Comm communicator)
    : communicator_(communicator), meshIdentity_(localMesh.meshPtr().get()),
      numInterfaces_(
          static_cast<int>(localMesh.mpiInterfaceFaces().size())),
      numLocalElements_(localMesh.numLocalElements()),
      numVolumeNodes_(reference.numNodes()),
      numNodes1D_(reference.numNodes1D()),
      numFaceNodes_(reference.numFaceNodes()),
      faceNodeIndices_(reference.faceNodeIndices()) {
  checkMpi(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpi(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");

  sendFaceCounts_.assign(size_, 0);
  receiveFaceCounts_.assign(size_, 0);
  std::vector<int> expectedReceiveCounts(size_, 0);
  sendEntries_.reserve(numInterfaces_);
  receiveEntries_.reserve(numInterfaces_);

  for (int index = 0; index < numInterfaces_; ++index) {
    const StaticMeshMPIInterfaceFace3D& face =
        localMesh.mpiInterfaceFaces()[index];
    if (face.localElement < 0 ||
        face.localElement >= localMesh.numLocalElements() ||
        face.localFaceInElement < 0 ||
        face.localFaceInElement >= OrthonormalLegendre3D::kNumFaces ||
        face.neighborLocalFaceInElement < 0 ||
        face.neighborLocalFaceInElement >= OrthonormalLegendre3D::kNumFaces) {
      throw std::out_of_range(
          "MPIInterfaceExchangeCache3D face index out of range.");
    }
    if (face.neighborRank < 0 || face.neighborRank >= size_ ||
        face.neighborRank == rank_) {
      throw std::invalid_argument(
          "MPIInterfaceExchangeCache3D invalid neighbor rank.");
    }
    for (int v = 0; v < numNodes1D_; ++v) {
      for (int u = 0; u < numNodes1D_; ++u) {
        const int node = face.matchedNeighborNode(u, v, numNodes1D_);
        if (node < 0 || node >= numFaceNodes_) {
          throw std::out_of_range(
              "MPIInterfaceExchangeCache3D permutation out of range.");
        }
      }
    }

    const int ownedGlobalElement =
        localMesh.globalElement(face.localElement);
    sendEntries_.push_back({face.neighborRank,
                            ownedGlobalElement,
                            face.localFaceInElement,
                            index,
                            face.localElement,
                            face.localFaceInElement,
                            {}});
    receiveEntries_.push_back({face.neighborRank,
                               face.neighborGlobalElement,
                               face.neighborLocalFaceInElement,
                               index,
                               face.localElement,
                               face.localFaceInElement,
                               face.neighborPermutation});
    ++sendFaceCounts_[face.neighborRank];
    ++expectedReceiveCounts[face.neighborRank];
  }

  const auto less = [](const ExchangeEntry3D& lhs,
                       const ExchangeEntry3D& rhs) {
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
  std::sort(sendEntries_.begin(), sendEntries_.end(), less);
  std::sort(receiveEntries_.begin(), receiveEntries_.end(), less);

  checkMpi(MPI_Alltoall(sendFaceCounts_.data(), 1, MPI_INT,
                        receiveFaceCounts_.data(), 1, MPI_INT,
                        communicator_),
           "MPI_Alltoall 3D interface counts");
  for (int source = 0; source < size_; ++source) {
    if (receiveFaceCounts_[source] != expectedReceiveCounts[source]) {
      throw std::invalid_argument(
          "MPIInterfaceExchangeCache3D face count mismatch.");
    }
    if (source != rank_ &&
        (sendFaceCounts_[source] > 0 || receiveFaceCounts_[source] > 0)) {
      neighborRanks_.push_back(source);
    }
  }
  sendFaceDisplacements_ = displacements(sendFaceCounts_);
  receiveFaceDisplacements_ = displacements(receiveFaceCounts_);

  std::vector<int> sendKeys(2 * sendEntries_.size());
  int offset = 0;
  for (const ExchangeEntry3D& entry : sendEntries_) {
    sendKeys[offset++] = entry.keyElement;
    sendKeys[offset++] = entry.keyLocalFace;
  }
  const std::vector<int> sendCounts = scaled(sendFaceCounts_, 2);
  const std::vector<int> receiveCounts = scaled(receiveFaceCounts_, 2);
  const std::vector<int> sendDisplacements =
      scaled(sendFaceDisplacements_, 2);
  const std::vector<int> receiveDisplacements =
      scaled(receiveFaceDisplacements_, 2);
  std::vector<int> receiveKeys(total(receiveCounts));
  checkMpi(MPI_Alltoallv(
               sendKeys.empty() ? nullptr : sendKeys.data(),
               sendCounts.data(), sendDisplacements.data(), MPI_INT,
               receiveKeys.empty() ? nullptr : receiveKeys.data(),
               receiveCounts.data(), receiveDisplacements.data(), MPI_INT,
               communicator_),
           "MPI_Alltoallv 3D interface keys");
  offset = 0;
  for (const ExchangeEntry3D& entry : receiveEntries_) {
    if (receiveKeys[offset++] != entry.keyElement ||
        receiveKeys[offset++] != entry.keyLocalFace) {
      throw std::invalid_argument(
          "MPIInterfaceExchangeCache3D ghost exchange key mismatch.");
    }
  }

  // Geometry is exchanged once when the reusable communication schedule is
  // built. The canonical owner supplies the common scaled normal; the remote
  // side stores its exact negative in its own outward orientation.
  constexpr int geometryComponents = 3;
  const int geometryStride = geometryComponents * numFaceNodes_;
  std::vector<double> sendGeometry(geometryStride * sendEntries_.size());
  offset = 0;
  const Mesh3D* mesh = localMesh.hasMesh() ? &localMesh.mesh() : nullptr;
  if (!sendEntries_.empty() && mesh == nullptr) {
    throw std::logic_error(
        "MPI interface geometry exchange requires a local mesh.");
  }
  for (const ExchangeEntry3D& entry : sendEntries_) {
    const int faceOffset = entry.localFaceInElement * numFaceNodes_;
    for (int node = 0; node < numFaceNodes_; ++node) {
      const int row = faceOffset + node;
      sendGeometry[offset++] = mesh->faceScaledNormalsX()(row,
                                                           entry.localElement);
      sendGeometry[offset++] = mesh->faceScaledNormalsY()(row,
                                                           entry.localElement);
      sendGeometry[offset++] = mesh->faceScaledNormalsZ()(row,
                                                           entry.localElement);
    }
  }
  std::vector<double> receiveGeometry(
      geometryStride * receiveEntries_.size());
  const std::vector<int> sendGeometryCounts =
      scaled(sendFaceCounts_, geometryStride);
  const std::vector<int> receiveGeometryCounts =
      scaled(receiveFaceCounts_, geometryStride);
  const std::vector<int> sendGeometryDisplacements =
      scaled(sendFaceDisplacements_, geometryStride);
  const std::vector<int> receiveGeometryDisplacements =
      scaled(receiveFaceDisplacements_, geometryStride);
  checkMpi(MPI_Alltoallv(
               sendGeometry.empty() ? nullptr : sendGeometry.data(),
               sendGeometryCounts.data(), sendGeometryDisplacements.data(),
               MPI_DOUBLE,
               receiveGeometry.empty() ? nullptr : receiveGeometry.data(),
               receiveGeometryCounts.data(),
               receiveGeometryDisplacements.data(), MPI_DOUBLE,
               communicator_),
           "MPI_Alltoallv 3D interface geometry");

  canonicalScaledNormals_.resize(numInterfaces_);
  for (Eigen::MatrixXd& normals : canonicalScaledNormals_) {
    normals.setZero(numFaceNodes_, geometryComponents);
  }
  offset = 0;
  constexpr double geometryTolerance = 2.0e-9;
  for (const ExchangeEntry3D& entry : receiveEntries_) {
    const StaticMeshMPIInterfaceFace3D& interfaceFace =
        localMesh.mpiInterfaceFaces()[entry.interfaceIndex];
    Eigen::MatrixXd& canonical =
        canonicalScaledNormals_[entry.interfaceIndex];
    const int faceOffset = interfaceFace.localFaceInElement * numFaceNodes_;
    for (int v = 0; v < numNodes1D_; ++v) {
      for (int u = 0; u < numNodes1D_; ++u) {
        const int localNode = u + numNodes1D_ * v;
        const int neighborNode =
            entry.neighborPermutation.matchedSecondaryNode(
                u, v, numNodes1D_);
        const Eigen::Vector3d local(
            mesh->faceScaledNormalsX()(faceOffset + localNode,
                                        interfaceFace.localElement),
            mesh->faceScaledNormalsY()(faceOffset + localNode,
                                        interfaceFace.localElement),
            mesh->faceScaledNormalsZ()(faceOffset + localNode,
                                        interfaceFace.localElement));
        const Eigen::Vector3d remote(
            receiveGeometry[offset +
                            geometryComponents * neighborNode],
            receiveGeometry[offset +
                            geometryComponents * neighborNode + 1],
            receiveGeometry[offset +
                            geometryComponents * neighborNode + 2]);
        const double scale =
            std::max({1.0e-14, local.norm(), remote.norm()});
        const double mismatch = (local + remote).norm();
        if (!local.allFinite() || !remote.allFinite() ||
            mismatch > geometryTolerance * scale) {
          std::ostringstream message;
          message << "MPIInterfaceExchangeCache3D incompatible scaled "
                     "face metrics (interface="
                  << entry.interfaceIndex << ", node=" << localNode
                  << ", mismatch=" << mismatch << ", tolerance="
                  << geometryTolerance * scale << ").";
          throw std::invalid_argument(message.str());
        }
        canonical.row(localNode) =
            (interfaceFace.ownsCanonicalMetric ? local : -remote).transpose();
      }
    }
    offset += geometryStride;
  }
}

void MPIInterfaceExchangeCache3D::beginExchangeFaceStates(
    const Field3D& localField) const {
  if (exchangeInProgress_) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache3D already has an active exchange.");
  }
  if (localField.numElements() != numLocalElements_ ||
      localField.numNodesPerElement() != numVolumeNodes_) {
    throw std::invalid_argument(
        "MPIInterfaceExchangeCache3D local field shape mismatch.");
  }
  const int numVars = localField.numVars();
  const int stride = numVars * numFaceNodes_;
  activeNumVars_ = numVars;
  sendData_.resize(stride * sendEntries_.size());
  int offset = 0;
  for (const ExchangeEntry3D& entry : sendEntries_) {
    for (int node = 0; node < numFaceNodes_; ++node) {
      const int volumeNode =
          faceNodeIndices_(entry.localFaceInElement, node);
      for (int variable = 0; variable < numVars; ++variable) {
        sendData_[offset++] =
            localField.var(variable)(volumeNode, entry.localElement);
      }
    }
  }

  startPackedExchange(numVars);
}

void MPIInterfaceExchangeCache3D::startPackedExchange(int numVariables) const {
  const int stride = numVariables * numFaceNodes_;
  activeNumVars_ = numVariables;
  receiveData_.resize(stride * receiveEntries_.size());
  requests_.clear();
  requests_.reserve(2 * neighborRanks_.size());
  constexpr int tag = 37001;
  for (int neighbor : neighborRanks_) {
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpi(MPI_Irecv(
                 receiveData_.data() +
                     receiveFaceDisplacements_[neighbor] * stride,
                 receiveFaceCounts_[neighbor] * stride, MPI_DOUBLE,
                 neighbor, tag, communicator_, &request),
             "MPI_Irecv 3D interface states");
    requests_.push_back(request);
  }
  for (int neighbor : neighborRanks_) {
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpi(MPI_Isend(
                 sendData_.data() + sendFaceDisplacements_[neighbor] * stride,
                 sendFaceCounts_[neighbor] * stride, MPI_DOUBLE, neighbor,
                 tag, communicator_, &request),
             "MPI_Isend 3D interface states");
    requests_.push_back(request);
  }
  exchangeInProgress_ = true;
}

const std::vector<Eigen::MatrixXd>&
MPIInterfaceExchangeCache3D::finishExchangeFaceStates() const {
  if (!exchangeInProgress_) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache3D has no active exchange.");
  }
  if (!requests_.empty()) {
    checkMpi(MPI_Waitall(static_cast<int>(requests_.size()), requests_.data(),
                         MPI_STATUSES_IGNORE),
             "MPI_Waitall 3D interface states");
  }

  ghostFaceStates_.resize(numInterfaces_);
  for (Eigen::MatrixXd& state : ghostFaceStates_) {
    if (state.rows() != numFaceNodes_ || state.cols() != activeNumVars_) {
      state.resize(numFaceNodes_, activeNumVars_);
    }
    state.setZero();
  }
  const int stride = activeNumVars_ * numFaceNodes_;
  int offset = 0;
  for (const ExchangeEntry3D& entry : receiveEntries_) {
    Eigen::MatrixXd& state = ghostFaceStates_[entry.interfaceIndex];
    for (int v = 0; v < numNodes1D_; ++v) {
      for (int u = 0; u < numNodes1D_; ++u) {
        const int localNode = u + numNodes1D_ * v;
        const int neighborNode = entry.neighborPermutation.matchedSecondaryNode(
            u, v, numNodes1D_);
        for (int variable = 0; variable < activeNumVars_; ++variable) {
          state(localNode, variable) =
              receiveData_[offset + neighborNode * activeNumVars_ + variable];
        }
      }
    }
    offset += stride;
  }
  exchangeInProgress_ = false;
  activeNumVars_ = 0;
  requests_.clear();
  return ghostFaceStates_;
}

const std::vector<Eigen::MatrixXd>&
MPIInterfaceExchangeCache3D::exchangeFaceStates(
    const Field3D& localField) const {
  beginExchangeFaceStates(localField);
  return finishExchangeFaceStates();
}

#else

MPIInterfaceExchangeCache3D::MPIInterfaceExchangeCache3D(
    const StaticLocalMesh3D& localMesh,
    const OrthonormalLegendre3D& reference, MPI_Comm communicator)
    : communicator_(communicator), meshIdentity_(localMesh.meshPtr().get()),
      numInterfaces_(
          static_cast<int>(localMesh.mpiInterfaceFaces().size())),
      numLocalElements_(localMesh.numLocalElements()),
      numVolumeNodes_(reference.numNodes()),
      numNodes1D_(reference.numNodes1D()),
      numFaceNodes_(reference.numFaceNodes()),
      faceNodeIndices_(reference.faceNodeIndices()) {
  if (numInterfaces_ != 0) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache3D requires DGSEM_ENABLE_MPI=ON.");
  }
}

void MPIInterfaceExchangeCache3D::beginExchangeFaceStates(
    const Field3D& localField) const {
  if (exchangeInProgress_) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache3D already has an active exchange.");
  }
  if (localField.numElements() != numLocalElements_ ||
      localField.numNodesPerElement() != numVolumeNodes_) {
    throw std::invalid_argument(
        "MPIInterfaceExchangeCache3D local field shape mismatch.");
  }
  activeNumVars_ = localField.numVars();
  exchangeInProgress_ = true;
}

void MPIInterfaceExchangeCache3D::startPackedExchange(int numVariables) const {
  activeNumVars_=numVariables;
  exchangeInProgress_=true;
}

const std::vector<Eigen::MatrixXd>&
MPIInterfaceExchangeCache3D::finishExchangeFaceStates() const {
  if (!exchangeInProgress_) {
    throw std::logic_error(
        "MPIInterfaceExchangeCache3D has no active exchange.");
  }
  ghostFaceStates_.clear();
  activeNumVars_ = 0;
  exchangeInProgress_ = false;
  return ghostFaceStates_;
}

const std::vector<Eigen::MatrixXd>&
MPIInterfaceExchangeCache3D::exchangeFaceStates(
    const Field3D& localField) const {
  beginExchangeFaceStates(localField);
  return finishExchangeFaceStates();
}

#endif

void MPIInterfaceExchangeCache3D::validateFor(
    const StaticLocalMesh3D& localMesh, const OrthonormalLegendre3D& reference) const {
  if (localMesh.meshPtr().get()!=meshIdentity_ ||
      localMesh.numLocalElements()!=numLocalElements_ ||
      static_cast<int>(localMesh.mpiInterfaceFaces().size())!=numInterfaces_ ||
      reference.numNodes()!=numVolumeNodes_ || reference.numFaceNodes()!=numFaceNodes_ ||
      localMesh.partition().rank()!=rank_ || localMesh.partition().size()!=size_ || exchangeInProgress_) {
    throw std::invalid_argument("MPIInterfaceExchangeCache3D: mismatched mesh/reference/communicator or active exchange.");
  }
}

const std::vector<Eigen::MatrixXd>& MPIInterfaceExchangeCache3D::exchangeFaceData(
    int numVariables, const std::vector<Eigen::MatrixXd>& localFaces) const {
  if (exchangeInProgress_ || numVariables<1 ||
      static_cast<int>(localFaces.size())!=numInterfaces_) {
    throw std::invalid_argument("MPIInterfaceExchangeCache3D: invalid face-only exchange.");
  }
  for (const auto& face : localFaces) {
    if (face.rows()!=numFaceNodes_ || face.cols()!=numVariables || !face.allFinite()) {
      throw std::invalid_argument("MPIInterfaceExchangeCache3D: invalid face-only shape/values.");
    }
  }
  sendData_.resize(numVariables*numFaceNodes_*sendEntries_.size());
  int offset=0;
  for (const auto& entry : sendEntries_) {
    const auto& face=localFaces[entry.interfaceIndex];
    for (int q=0; q<numFaceNodes_; ++q) for (int v=0; v<numVariables; ++v)
      sendData_[offset++]=face(q,v);
  }
  startPackedExchange(numVariables);
  return finishExchangeFaceStates();
}

const std::vector<Eigen::MatrixXd>& exchangeMPIInterfaceFaceStates3D(
    const Field3D& localField,
    const MPIInterfaceExchangeCache3D& exchangeCache) {
  return exchangeCache.exchangeFaceStates(localField);
}

}  // namespace dgsem
