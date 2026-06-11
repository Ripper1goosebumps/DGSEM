#include "dgsem/core/2d/static_local_mesh_2d.hpp"

#include "dgsem/core/2d/quad/quad_topology_builder_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>

namespace dgsem {
namespace {

struct EdgeKey {
  int first = -1;
  int second = -1;

  bool operator==(const EdgeKey& other) const noexcept {
    return first == other.first && second == other.second;
  }
};

struct EdgeKeyHash {
  std::size_t operator()(const EdgeKey& key) const noexcept {
    const std::size_t h1 = std::hash<int>{}(key.first);
    const std::size_t h2 = std::hash<int>{}(key.second);
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
  }
};

struct PeriodicFaceSide2D {
  int partnerFace = -1;
  int partnerElement = -1;
  int partnerLocalFace = -1;
  Eigen::Vector2d ownedToPartnerTranslation = Eigen::Vector2d::Zero();
};

EdgeKey makeEdgeKey(int a, int b) {
  return {std::min(a, b), std::max(a, b)};
}

std::string mpiBoundaryName(int rank, bool periodic) {
  return std::string(periodic ? "mpi_periodic_rank_" : "mpi_rank_") +
         std::to_string(rank);
}

int findElementLocalFace(const MeshTopology2D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement; ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument(
      "Static local mesh could not infer element local face.");
}

std::pair<int, int> localFaceEndpoints(const MeshTopology2D& topology,
                                       int element, int localFace) {
  if (element < 0 || element >= topology.numElements) {
    throw std::out_of_range(
        "Static local mesh face endpoint element is out of range.");
  }

  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      return {topology.elementToNode(0, element),
              topology.elementToNode(3, element)};
    case OrthonormalLegendre2D::kRightFace:
      return {topology.elementToNode(1, element),
              topology.elementToNode(2, element)};
    case OrthonormalLegendre2D::kBottomFace:
      return {topology.elementToNode(0, element),
              topology.elementToNode(1, element)};
    case OrthonormalLegendre2D::kTopFace:
      return {topology.elementToNode(3, element),
              topology.elementToNode(2, element)};
    default:
      throw std::out_of_range("Static local mesh found an unknown quad face.");
  }
}

std::pair<int, int> neighborNodeTraversal(
    const MeshTopology2D& topology, int ownedElement, int ownedLocalFace,
    int neighborElement, int neighborLocalFace) {
  const auto owned =
      localFaceEndpoints(topology, ownedElement, ownedLocalFace);
  const auto neighbor =
      localFaceEndpoints(topology, neighborElement, neighborLocalFace);

  if (owned.first == neighbor.first && owned.second == neighbor.second) {
    return {0, 1};
  }
  if (owned.first == neighbor.second && owned.second == neighbor.first) {
    return {topology.numFaceNodes - 1, -1};
  }

  throw std::invalid_argument(
      "Static local mesh MPI interface face endpoints are inconsistent.");
}

std::pair<int, int> inversePeriodicTraversal(
    const PeriodicFacePair2D& pair) {
  if (pair.secondaryNodeIncrement != 1 &&
      pair.secondaryNodeIncrement != -1) {
    throw std::invalid_argument(
        "Static local mesh periodic MPI interface requires +/-1 traversal.");
  }
  return {-pair.secondaryStartNode / pair.secondaryNodeIncrement,
          pair.secondaryNodeIncrement};
}

int localNodeForGlobal(
    int globalNode, const MeshTopology2D& globalTopology,
    std::unordered_map<int, int>& globalToLocalNode,
    std::vector<MeshPoint2D>& localPoints,
    std::vector<int>& localToGlobalNode) {
  const auto existing = globalToLocalNode.find(globalNode);
  if (existing != globalToLocalNode.end()) {
    return existing->second;
  }
  if (globalNode < 0 || globalNode >= globalTopology.numGlobalNodes) {
    throw std::out_of_range("Static local mesh found a node out of range.");
  }

  const int localNode = static_cast<int>(localPoints.size());
  localPoints.push_back({globalTopology.nodeX(globalNode),
                         globalTopology.nodeY(globalNode)});
  localToGlobalNode.push_back(globalNode);
  globalToLocalNode.emplace(globalNode, localNode);
  return localNode;
}

std::unordered_map<int, PeriodicFaceSide2D> buildPeriodicSideMap(
    const MeshTopology2D& topology) {
  std::unordered_map<int, PeriodicFaceSide2D> sides;
  sides.reserve(2 * topology.periodicFacePairs.size());
  for (const PeriodicFacePair2D& pair : topology.periodicFacePairs) {
    PeriodicFaceSide2D primarySide;
    primarySide.partnerFace = pair.secondaryFace;
    primarySide.partnerElement = pair.secondaryElement;
    primarySide.partnerLocalFace = pair.secondaryLocalFace;
    primarySide.ownedToPartnerTranslation = pair.translation;
    sides.emplace(pair.primaryFace, primarySide);

    PeriodicFaceSide2D secondarySide;
    secondarySide.partnerFace = pair.primaryFace;
    secondarySide.partnerElement = pair.primaryElement;
    secondarySide.partnerLocalFace = pair.primaryLocalFace;
    secondarySide.ownedToPartnerTranslation = -pair.translation;
    sides.emplace(pair.secondaryFace, secondarySide);
  }
  return sides;
}

std::unordered_map<int, int> buildGlobalFaceToLocalFace(
    const MeshTopology2D& localTopology,
    const std::unordered_map<EdgeKey, int, EdgeKeyHash>& localEdgeToGlobalFace) {
  std::unordered_map<int, int> globalFaceToLocalFace;
  globalFaceToLocalFace.reserve(localTopology.numFaces);
  for (int localFace = 0; localFace < localTopology.numFaces; ++localFace) {
    const EdgeKey key = makeEdgeKey(localTopology.faceToNode(0, localFace),
                                    localTopology.faceToNode(1, localFace));
    const auto mappedFace = localEdgeToGlobalFace.find(key);
    if (mappedFace == localEdgeToGlobalFace.end()) {
      throw std::invalid_argument(
          "Static local mesh face could not be mapped back to a global face.");
    }
    globalFaceToLocalFace.emplace(mappedFace->second, localFace);
  }
  return globalFaceToLocalFace;
}

std::vector<int> invertLocalFaceMap(
    const MeshTopology2D& localTopology,
    const std::unordered_map<int, int>& globalFaceToLocalFace) {
  std::vector<int> localToGlobalFace(localTopology.numFaces, -1);
  for (const auto& entry : globalFaceToLocalFace) {
    const int globalFace = entry.first;
    const int localFace = entry.second;
    if (localFace < 0 || localFace >= localTopology.numFaces) {
      throw std::out_of_range("Static local mesh local face out of range.");
    }
    localToGlobalFace[localFace] = globalFace;
  }
  return localToGlobalFace;
}

void addLocalPeriodicPairs(
    MeshTopology2D& localTopology, const MeshTopology2D& globalTopology,
    const StaticElementPartition2D& partition,
    const std::unordered_map<int, int>& globalFaceToLocalFace) {
  for (const PeriodicFacePair2D& globalPair : globalTopology.periodicFacePairs) {
    if (!partition.ownsGlobalElement(globalPair.primaryElement) ||
        !partition.ownsGlobalElement(globalPair.secondaryElement)) {
      continue;
    }

    PeriodicFacePair2D localPair;
    localPair.primaryFace = globalFaceToLocalFace.at(globalPair.primaryFace);
    localPair.secondaryFace = globalFaceToLocalFace.at(globalPair.secondaryFace);
    localPair.primaryElement = partition.localIndex(globalPair.primaryElement);
    localPair.secondaryElement = partition.localIndex(globalPair.secondaryElement);
    localPair.primaryLocalFace = globalPair.primaryLocalFace;
    localPair.secondaryLocalFace = globalPair.secondaryLocalFace;
    localPair.secondaryStartNode = globalPair.secondaryStartNode;
    localPair.secondaryNodeIncrement = globalPair.secondaryNodeIncrement;
    localPair.translation = globalPair.translation;
    localTopology.periodicFacePairs.push_back(localPair);
  }
}

void addInteriorMPIInterfaceIfNeeded(
    std::vector<StaticMeshMPIInterfaceFace2D>& mpiFaces,
    const MeshTopology2D& globalTopology,
    const MeshTopology2D& localTopology,
    const StaticElementPartition2D& partition,
    const std::unordered_map<int, int>& globalFaceToLocalFace,
    int globalFace) {
  const int firstElement = globalTopology.faceToElement(0, globalFace);
  const int secondElement = globalTopology.faceToElement(1, globalFace);
  if (firstElement < 0 || secondElement < 0) {
    return;
  }

  const bool firstOwned = partition.ownsGlobalElement(firstElement);
  const bool secondOwned = partition.ownsGlobalElement(secondElement);
  if (firstOwned == secondOwned) {
    return;
  }

  const int ownedElement = firstOwned ? firstElement : secondElement;
  const int neighborElement = firstOwned ? secondElement : firstElement;
  const int localElement = partition.localIndex(ownedElement);
  const int localFaceInElement =
      findElementLocalFace(globalTopology, ownedElement, globalFace);

  StaticMeshMPIInterfaceFace2D interfaceFace;
  interfaceFace.globalFace = globalFace;
  interfaceFace.localFace = localTopology.elementToFace(localFaceInElement, localElement);
  interfaceFace.localElement = localElement;
  interfaceFace.localFaceInElement = localFaceInElement;
  interfaceFace.neighborGlobalElement = neighborElement;
  interfaceFace.neighborLocalFaceInElement =
      findElementLocalFace(globalTopology, neighborElement, globalFace);
  const auto traversal = neighborNodeTraversal(
      globalTopology, ownedElement, localFaceInElement, neighborElement,
      interfaceFace.neighborLocalFaceInElement);
  interfaceFace.neighborStartNode = traversal.first;
  interfaceFace.neighborNodeIncrement = traversal.second;
  interfaceFace.neighborRank = partition.ownerOf(neighborElement);
  interfaceFace.boundaryName = mpiBoundaryName(interfaceFace.neighborRank, false);

  if (globalFaceToLocalFace.at(globalFace) != interfaceFace.localFace) {
    throw std::invalid_argument(
        "Static local mesh MPI interface local face mapping mismatch.");
  }
  mpiFaces.push_back(interfaceFace);
}

void addPeriodicMPIInterfaceIfNeeded(
    std::vector<StaticMeshMPIInterfaceFace2D>& mpiFaces,
    const MeshTopology2D& localTopology,
    const StaticElementPartition2D& partition,
    const std::unordered_map<int, int>& globalFaceToLocalFace,
    const PeriodicFacePair2D& pair, bool primarySide) {
  const int ownedFace = primarySide ? pair.primaryFace : pair.secondaryFace;
  const int ownedElement =
      primarySide ? pair.primaryElement : pair.secondaryElement;
  const int ownedLocalFace =
      primarySide ? pair.primaryLocalFace : pair.secondaryLocalFace;
  const int neighborElement =
      primarySide ? pair.secondaryElement : pair.primaryElement;
  const int neighborLocalFace =
      primarySide ? pair.secondaryLocalFace : pair.primaryLocalFace;
  const Eigen::Vector2d translation =
      primarySide ? pair.translation : -pair.translation;

  if (!partition.ownsGlobalElement(ownedElement) ||
      partition.ownsGlobalElement(neighborElement)) {
    return;
  }

  const int localElement = partition.localIndex(ownedElement);
  StaticMeshMPIInterfaceFace2D interfaceFace;
  interfaceFace.globalFace = ownedFace;
  interfaceFace.localFace = localTopology.elementToFace(ownedLocalFace, localElement);
  interfaceFace.localElement = localElement;
  interfaceFace.localFaceInElement = ownedLocalFace;
  interfaceFace.neighborGlobalElement = neighborElement;
  interfaceFace.neighborLocalFaceInElement = neighborLocalFace;
  const auto traversal =
      primarySide ? std::make_pair(pair.secondaryStartNode,
                                   pair.secondaryNodeIncrement)
                  : inversePeriodicTraversal(pair);
  interfaceFace.neighborStartNode = traversal.first;
  interfaceFace.neighborNodeIncrement = traversal.second;
  interfaceFace.neighborRank = partition.ownerOf(neighborElement);
  interfaceFace.periodic = true;
  interfaceFace.ownedToNeighborTranslation = translation;
  interfaceFace.boundaryName = mpiBoundaryName(interfaceFace.neighborRank, true);

  if (globalFaceToLocalFace.at(ownedFace) != interfaceFace.localFace) {
    throw std::invalid_argument(
        "Static local mesh periodic MPI interface local face mapping mismatch.");
  }
  mpiFaces.push_back(interfaceFace);
}

}  // namespace

StaticLocalMesh2D::StaticLocalMesh2D(
    StaticElementPartition2D partition,
    std::unique_ptr<UnstructuredQuadMesh2D> mesh,
    std::vector<int> localToGlobalElement,
    std::vector<int> localToGlobalNode,
    std::vector<int> localToGlobalFace,
    std::vector<StaticMeshMPIInterfaceFace2D> mpiInterfaceFaces)
    : partition_(partition),
      mesh_(std::move(mesh)),
      localToGlobalElement_(std::move(localToGlobalElement)),
      localToGlobalNode_(std::move(localToGlobalNode)),
      localToGlobalFace_(std::move(localToGlobalFace)),
      mpiInterfaceFaces_(std::move(mpiInterfaceFaces)) {}

const UnstructuredQuadMesh2D& StaticLocalMesh2D::mesh() const {
  if (!mesh_) {
    throw std::logic_error("StaticLocalMesh2D has no local mesh.");
  }
  return *mesh_;
}

int StaticLocalMesh2D::globalElement(int localElement) const {
  if (localElement < 0 || localElement >= numLocalElements()) {
    throw std::out_of_range("StaticLocalMesh2D local element out of range.");
  }
  return localToGlobalElement_[localElement];
}

int StaticLocalMesh2D::localElement(int globalElement) const {
  return partition_.localIndex(globalElement);
}

int StaticLocalMesh2D::globalNode(int localNode) const {
  if (localNode < 0 || localNode >= static_cast<int>(localToGlobalNode_.size())) {
    throw std::out_of_range("StaticLocalMesh2D local node out of range.");
  }
  return localToGlobalNode_[localNode];
}

int StaticLocalMesh2D::globalFace(int localFace) const {
  if (localFace < 0 || localFace >= static_cast<int>(localToGlobalFace_.size())) {
    throw std::out_of_range("StaticLocalMesh2D local face out of range.");
  }
  return localToGlobalFace_[localFace];
}

StaticLocalMesh2D buildStaticLocalCartesianMesh2D(
    const CartesianQuadMesh2D& globalMesh,
    const StaticElementPartition2D& partition,
    const OrthonormalLegendre2D& reference) {
  if (globalMesh.numElements() != partition.numGlobalElements()) {
    throw std::invalid_argument(
        "Static local mesh partition/global mesh element count mismatch.");
  }

  std::vector<int> localToGlobalElement;
  localToGlobalElement.reserve(partition.localNumElements());
  for (int globalElement = partition.localBegin();
       globalElement < partition.localEnd(); ++globalElement) {
    localToGlobalElement.push_back(globalElement);
  }

  if (localToGlobalElement.empty()) {
    return StaticLocalMesh2D(
        partition, nullptr, std::move(localToGlobalElement), {}, {}, {});
  }

  const MeshTopology2D& globalTopology = globalMesh.topology();
  const auto periodicSideByFace = buildPeriodicSideMap(globalTopology);

  std::unordered_map<int, int> globalToLocalNode;
  std::vector<MeshPoint2D> localPoints;
  std::vector<int> localToGlobalNode;
  std::vector<QuadElementNodes2D> localElements;
  std::vector<QuadBoundaryEdge2D> localBoundaryEdges;
  std::unordered_map<EdgeKey, int, EdgeKeyHash> localEdgeToGlobalFace;

  localElements.reserve(localToGlobalElement.size());
  localPoints.reserve(4 * localToGlobalElement.size());

  for (int globalElement : localToGlobalElement) {
    QuadElementNodes2D localNodes{};
    for (int localNode = 0; localNode < 4; ++localNode) {
      localNodes[localNode] = localNodeForGlobal(
          globalTopology.elementToNode(localNode, globalElement),
          globalTopology, globalToLocalNode, localPoints, localToGlobalNode);
    }
    localElements.push_back(localNodes);
  }

  for (int globalFace = 0; globalFace < globalTopology.numFaces; ++globalFace) {
    const int firstElement = globalTopology.faceToElement(0, globalFace);
    const int secondElement = globalTopology.faceToElement(1, globalFace);
    const bool firstOwned =
        firstElement >= 0 && partition.ownsGlobalElement(firstElement);
    const bool secondOwned =
        secondElement >= 0 && partition.ownsGlobalElement(secondElement);
    if (!firstOwned && !secondOwned) {
      continue;
    }

    const int localStartNode = localNodeForGlobal(
        globalTopology.faceToNode(0, globalFace), globalTopology,
        globalToLocalNode, localPoints, localToGlobalNode);
    const int localEndNode = localNodeForGlobal(
        globalTopology.faceToNode(1, globalFace), globalTopology,
        globalToLocalNode, localPoints, localToGlobalNode);
    localEdgeToGlobalFace.emplace(makeEdgeKey(localStartNode, localEndNode),
                                  globalFace);

    if (firstOwned && secondOwned) {
      continue;
    }

    std::string boundaryName;
    if (firstElement >= 0 && secondElement >= 0) {
      const int neighborElement = firstOwned ? secondElement : firstElement;
      boundaryName = mpiBoundaryName(partition.ownerOf(neighborElement), false);
    } else {
      const auto periodicSide = periodicSideByFace.find(globalFace);
      if (periodicSide != periodicSideByFace.end() &&
          !partition.ownsGlobalElement(periodicSide->second.partnerElement)) {
        boundaryName = mpiBoundaryName(
            partition.ownerOf(periodicSide->second.partnerElement), true);
      } else {
        boundaryName = globalTopology.faceBoundaryNames[globalFace];
      }
    }

    localBoundaryEdges.push_back(
        {localStartNode, localEndNode, std::move(boundaryName)});
  }

  MeshTopology2D localTopology = UnstructuredQuadTopologyBuilder2D::build(
      localPoints, localElements, localBoundaryEdges, reference.numFaceNodes());
  const std::unordered_map<int, int> globalFaceToLocalFace =
      buildGlobalFaceToLocalFace(localTopology, localEdgeToGlobalFace);
  addLocalPeriodicPairs(localTopology, globalTopology, partition,
                        globalFaceToLocalFace);

  std::vector<StaticMeshMPIInterfaceFace2D> mpiInterfaceFaces;
  for (int globalFace = 0; globalFace < globalTopology.numFaces; ++globalFace) {
    addInteriorMPIInterfaceIfNeeded(
        mpiInterfaceFaces, globalTopology, localTopology, partition,
        globalFaceToLocalFace, globalFace);
  }
  for (const PeriodicFacePair2D& pair : globalTopology.periodicFacePairs) {
    addPeriodicMPIInterfaceIfNeeded(mpiInterfaceFaces, localTopology, partition,
                                    globalFaceToLocalFace, pair, true);
    addPeriodicMPIInterfaceIfNeeded(mpiInterfaceFaces, localTopology, partition,
                                    globalFaceToLocalFace, pair, false);
  }

  std::vector<int> localToGlobalFace =
      invertLocalFaceMap(localTopology, globalFaceToLocalFace);
  auto localMesh =
      std::make_unique<UnstructuredQuadMesh2D>(std::move(localTopology),
                                              reference);

  return StaticLocalMesh2D(partition, std::move(localMesh),
                           std::move(localToGlobalElement),
                           std::move(localToGlobalNode),
                           std::move(localToGlobalFace),
                           std::move(mpiInterfaceFaces));
}

Field2D extractLocalField2D(const Field2D& globalField,
                            const StaticLocalMesh2D& localMesh) {
  if (globalField.numElements() !=
      localMesh.partition().numGlobalElements()) {
    throw std::invalid_argument(
        "extractLocalField2D global field element count mismatch.");
  }
  if (localMesh.numLocalElements() == 0) {
    return Field2D();
  }

  Field2D localField(globalField.numVars(), globalField.numNodesPerElement(),
                     localMesh.numLocalElements());
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int variable = 0; variable < globalField.numVars(); ++variable) {
      localField.var(variable).col(localElement) =
          globalField.var(variable).col(globalElement);
    }
  }
  return localField;
}

void scatterLocalField2D(const Field2D& localField,
                         const StaticLocalMesh2D& localMesh,
                         Field2D& globalField) {
  if (globalField.numElements() !=
      localMesh.partition().numGlobalElements()) {
    throw std::invalid_argument(
        "scatterLocalField2D global field element count mismatch.");
  }
  if (localMesh.numLocalElements() == 0) {
    return;
  }
  if (localField.numVars() != globalField.numVars() ||
      localField.numNodesPerElement() != globalField.numNodesPerElement() ||
      localField.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "scatterLocalField2D local field shape mismatch.");
  }

  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int variable = 0; variable < globalField.numVars(); ++variable) {
      globalField.var(variable).col(globalElement) =
          localField.var(variable).col(localElement);
    }
  }
}

}  // namespace dgsem
