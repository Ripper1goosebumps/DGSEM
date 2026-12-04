#include "dgsem/core/3d/hexa/external_hex_mesh_reader_3d.hpp"

#include "dgsem/core/3d/hexa/hex_topology_builder_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

using PersistentId = std::int64_t;

std::string readToken(std::istream& input, const char* context) {
  std::string token;
  if (!(input >> token)) {
    throw std::runtime_error(
        std::string("Unexpected end of external hex mesh while reading ") +
        context + ".");
  }
  return token;
}

void requireKeyword(std::istream& input, const char* expected) {
  const std::string actual = readToken(input, expected);
  if (actual != expected) {
    throw std::invalid_argument(
        "Expected external hex mesh section '" + std::string(expected) +
        "', found '" + actual + "'.");
  }
}

int readInt(std::istream& input, const char* context) {
  int value = 0;
  if (!(input >> value)) {
    throw std::runtime_error(std::string("Invalid integer while reading ") +
                             context + ".");
  }
  return value;
}

PersistentId readId(std::istream& input, const char* context) {
  PersistentId value = 0;
  if (!(input >> value)) {
    throw std::runtime_error(std::string("Invalid persistent id while reading ") +
                             context + ".");
  }
  return value;
}

double readDouble(std::istream& input, const char* context) {
  double value = 0.0;
  if (!(input >> value) || !std::isfinite(value)) {
    throw std::runtime_error(
        std::string("Invalid finite coordinate while reading ") + context +
        ".");
  }
  return value;
}

template <class Map>
int compactId(const Map& ids, PersistentId id, const char* context) {
  const auto found = ids.find(id);
  if (found == ids.end()) {
    throw std::out_of_range(std::string(context) +
                            " references an unknown persistent id.");
  }
  return found->second;
}

int checkedGeometryNodes(int degree) {
  if (degree < 1 || degree > 32) {
    throw std::invalid_argument(
        "External hexahedron geometry degree must be in [1, 32].");
  }
  const long long n = static_cast<long long>(degree) + 1;
  const long long count = n * n * n;
  if (count > std::numeric_limits<int>::max()) {
    throw std::overflow_error("External geometry node count overflows int.");
  }
  return static_cast<int>(count);
}

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) return localFace;
  }
  throw std::invalid_argument(
      "External face table is inconsistent with element connectivity.");
}

int boundaryOwner(const MeshTopology3D& topology, int face) {
  const int first = topology.faceToElement(0, face);
  const int second = topology.faceToElement(1, face);
  if (first >= 0 && second < 0) return first;
  if (first < 0 && second >= 0) return second;
  throw std::invalid_argument(
      "External periodic pair references a non-boundary face.");
}

Eigen::Vector3d topologyPoint(const MeshTopology3D& topology, int node) {
  return {topology.nodeX(node), topology.nodeY(node), topology.nodeZ(node)};
}

int faceCornerIndex(int u, int v) {
  if (u == 0 && v == 0) return 0;
  if (u == 1 && v == 0) return 1;
  if (u == 1 && v == 1) return 2;
  if (u == 0 && v == 1) return 3;
  throw std::logic_error("Invalid face corner coordinates.");
}

FacePermutation3D inferTranslatedPermutation(
    const MeshTopology3D& topology, int primaryFace, int secondaryFace,
    const Eigen::Vector3d& translation, double tolerance = 1.0e-10) {
  const std::array<int, 4> uvU{{0, 1, 1, 0}};
  const std::array<int, 4> uvV{{0, 0, 1, 1}};
  bool found = false;
  FacePermutation3D result;
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const FacePermutation3D candidate{swap != 0, flipU != 0,
                                           flipV != 0};
        bool matches = true;
        for (int corner = 0; corner < 4; ++corner) {
          const auto [u, v] = candidate.matchedSecondaryCoordinates(
              uvU[static_cast<std::size_t>(corner)],
              uvV[static_cast<std::size_t>(corner)], 2);
          const Eigen::Vector3d first = topologyPoint(
              topology, topology.faceToNode(corner, primaryFace));
          const Eigen::Vector3d second = topologyPoint(
              topology,
              topology.faceToNode(faceCornerIndex(u, v), secondaryFace));
          const double scale = std::max(
              {1.0, first.cwiseAbs().maxCoeff(),
               second.cwiseAbs().maxCoeff(),
               translation.cwiseAbs().maxCoeff()});
          matches = matches &&
              (first + translation - second).cwiseAbs().maxCoeff() <=
                  tolerance * scale;
        }
        if (matches) {
          if (found) {
            throw std::invalid_argument(
                "External periodic face permutation is ambiguous.");
          }
          found = true;
          result = candidate;
        }
      }
    }
  }
  if (!found) {
    throw std::invalid_argument(
        "External periodic faces do not match the declared translation.");
  }
  return result;
}

std::string readWholeFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open external hex mesh: " +
                             path.string());
  }
  std::ostringstream text;
  text << input.rdbuf();
  if (!input.good() && !input.eof()) {
    throw std::runtime_error("Failed while reading external hex mesh: " +
                             path.string());
  }
  return text.str();
}

ExternalHexMeshData3D parseExternalHexMesh3D(std::istream& input) {
  if (readToken(input, "file header") != "DGSEM_HEX_MESH_V1") {
    throw std::invalid_argument(
        "Unsupported external hexahedron mesh header.");
  }
  requireKeyword(input, "geometry_degree");
  ExternalHexMeshData3D data;
  data.geometryDegree = readInt(input, "geometry degree");
  const int numGeometryNodes = checkedGeometryNodes(data.geometryDegree);

  requireKeyword(input, "nodes");
  const int numNodes = readInt(input, "node count");
  if (numNodes < 8) {
    throw std::invalid_argument(
        "External hexahedron mesh requires at least eight nodes.");
  }
  data.topology.numGlobalNodes = numNodes;
  data.topology.nodeX.resize(numNodes);
  data.topology.nodeY.resize(numNodes);
  data.topology.nodeZ.resize(numNodes);
  data.topology.globalNodeIds.resize(numNodes);
  std::unordered_map<PersistentId, int> nodeById;
  nodeById.reserve(static_cast<std::size_t>(numNodes));
  for (int node = 0; node < numNodes; ++node) {
    const PersistentId id = readId(input, "node id");
    if (id < 0) {
      throw std::invalid_argument("External node ids must be nonnegative.");
    }
    if (!nodeById.emplace(id, node).second) {
      throw std::invalid_argument("Duplicate external node id.");
    }
    data.topology.globalNodeIds[static_cast<std::size_t>(node)] = id;
    data.topology.nodeX(node) = readDouble(input, "node x");
    data.topology.nodeY(node) = readDouble(input, "node y");
    data.topology.nodeZ(node) = readDouble(input, "node z");
  }

  requireKeyword(input, "elements");
  const int numElements = readInt(input, "element count");
  if (numElements < 1) {
    throw std::invalid_argument(
        "External hexahedron mesh requires at least one element.");
  }
  data.topology.numElements = numElements;
  data.topology.numFacesPerElement = OrthonormalLegendre3D::kNumFaces;
  data.topology.elementToNode.resize(8, numElements);
  data.topology.globalElementIds.resize(numElements);
  std::unordered_map<PersistentId, int> elementById;
  elementById.reserve(static_cast<std::size_t>(numElements));
  std::vector<HexElementNodes3D> elementNodes(
      static_cast<std::size_t>(numElements));
  for (int element = 0; element < numElements; ++element) {
    const PersistentId id = readId(input, "element id");
    if (id < 0) {
      throw std::invalid_argument("External element ids must be nonnegative.");
    }
    if (!elementById.emplace(id, element).second) {
      throw std::invalid_argument("Duplicate external element id.");
    }
    data.topology.globalElementIds[static_cast<std::size_t>(element)] = id;
    std::unordered_set<int> uniqueNodes;
    for (int corner = 0; corner < 8; ++corner) {
      const int node = compactId(nodeById, readId(input, "element node id"),
                                 "External element");
      elementNodes[static_cast<std::size_t>(element)]
                  [static_cast<std::size_t>(corner)] = node;
      data.topology.elementToNode(corner, element) = node;
      uniqueNodes.insert(node);
    }
    if (uniqueNodes.size() != 8) {
      throw std::invalid_argument(
          "External hexahedron has duplicate corner nodes.");
    }
  }

  requireKeyword(input, "faces");
  const int numFaces = readInt(input, "face count");
  if (numFaces < 6) {
    throw std::invalid_argument(
        "External hexahedron mesh requires at least six faces.");
  }
  data.topology.numFaces = numFaces;
  data.topology.faceToNode.resize(4, numFaces);
  data.topology.faceToElement = Eigen::MatrixXi::Constant(2, numFaces, -1);
  data.topology.elementToFace = Eigen::MatrixXi::Constant(
      OrthonormalLegendre3D::kNumFaces, numElements, -1);
  data.topology.faceBoundaryNames.assign(numFaces, "");
  data.topology.faceSecondaryPermutations.assign(numFaces, {});
  data.topology.globalFaceIds.resize(numFaces);
  std::unordered_map<PersistentId, int> faceById;
  faceById.reserve(static_cast<std::size_t>(numFaces));
  std::set<std::array<int, 4>> usedFaceCornerSets;
  for (int face = 0; face < numFaces; ++face) {
    const PersistentId faceId = readId(input, "face id");
    if (faceId < 0) {
      throw std::invalid_argument("External face ids must be nonnegative.");
    }
    if (!faceById.emplace(faceId, face).second) {
      throw std::invalid_argument("Duplicate external face id.");
    }
    data.topology.globalFaceIds[static_cast<std::size_t>(face)] = faceId;
    const int primary = compactId(
        elementById, readId(input, "face primary element"),
        "External face primary element");
    const int primaryLocalFace = readInt(input, "face primary local face");
    const PersistentId secondaryId =
        readId(input, "face secondary element");
    const int secondaryLocalFace =
        readInt(input, "face secondary local face");
    const std::string boundaryName = readToken(input, "face boundary name");
    if (primaryLocalFace < 0 ||
        primaryLocalFace >= OrthonormalLegendre3D::kNumFaces) {
      throw std::out_of_range("External primary local face is outside [0,5].");
    }
    if (data.topology.elementToFace(primaryLocalFace, primary) >= 0) {
      throw std::invalid_argument(
          "External face table assigns a primary element side twice.");
    }
    const auto primaryNodes = hexLocalFaceCornerNodes3D(
        elementNodes[static_cast<std::size_t>(primary)], primaryLocalFace);
    std::array<int, 4> faceCornerSet = primaryNodes;
    std::sort(faceCornerSet.begin(), faceCornerSet.end());
    if (!usedFaceCornerSets.insert(faceCornerSet).second) {
      throw std::invalid_argument(
          "External face table contains a duplicate/non-manifold face.");
    }
    for (int corner = 0; corner < 4; ++corner) {
      data.topology.faceToNode(corner, face) =
          primaryNodes[static_cast<std::size_t>(corner)];
    }
    data.topology.faceToElement(0, face) = primary;
    data.topology.elementToFace(primaryLocalFace, primary) = face;

    if (secondaryId == -1) {
      if (secondaryLocalFace != -1 || boundaryName == "---" ||
          boundaryName.empty()) {
        throw std::invalid_argument(
            "External boundary face requires secondary -1/-1 and a label.");
      }
      data.topology.faceBoundaryNames[static_cast<std::size_t>(face)] =
          boundaryName;
      continue;
    }
    if (secondaryId < -1) {
      throw std::invalid_argument(
          "External secondary element must be an id or -1.");
    }
    const int secondary = compactId(
        elementById, secondaryId, "External face secondary element");
    if (secondary == primary || secondaryLocalFace < 0 ||
        secondaryLocalFace >= OrthonormalLegendre3D::kNumFaces ||
        boundaryName != "---") {
      throw std::invalid_argument(
          "External interior face has invalid owner/local-face/label data.");
    }
    if (data.topology.elementToFace(secondaryLocalFace, secondary) >= 0) {
      throw std::invalid_argument(
          "External face table assigns a secondary element side twice.");
    }
    const auto secondaryNodes = hexLocalFaceCornerNodes3D(
        elementNodes[static_cast<std::size_t>(secondary)],
        secondaryLocalFace);
    data.topology.faceToElement(1, face) = secondary;
    data.topology.elementToFace(secondaryLocalFace, secondary) = face;
    data.topology.faceSecondaryPermutations[static_cast<std::size_t>(face)] =
        inferFacePermutation3D(primaryNodes, secondaryNodes);
  }
  for (int element = 0; element < numElements; ++element) {
    for (int localFace = 0; localFace < OrthonormalLegendre3D::kNumFaces;
         ++localFace) {
      if (data.topology.elementToFace(localFace, element) < 0) {
        throw std::invalid_argument(
            "External face table does not cover every hexahedron side.");
      }
    }
  }

  requireKeyword(input, "geometry_nodes");
  const int geometryElementRecords =
      readInt(input, "geometry element record count");
  if (geometryElementRecords != numElements) {
    throw std::invalid_argument(
        "External geometry_nodes count must equal the element count.");
  }
  data.geometryX.resize(numGeometryNodes, numElements);
  data.geometryY.resize(numGeometryNodes, numElements);
  data.geometryZ.resize(numGeometryNodes, numElements);
  std::vector<bool> geometrySeen(static_cast<std::size_t>(numElements), false);
  for (int record = 0; record < geometryElementRecords; ++record) {
    const int element = compactId(
        elementById, readId(input, "geometry element id"),
        "External geometry record");
    if (geometrySeen[static_cast<std::size_t>(element)]) {
      throw std::invalid_argument(
          "External geometry contains a duplicate element record.");
    }
    geometrySeen[static_cast<std::size_t>(element)] = true;
    for (int node = 0; node < numGeometryNodes; ++node) {
      data.geometryX(node, element) = readDouble(input, "geometry x");
      data.geometryY(node, element) = readDouble(input, "geometry y");
      data.geometryZ(node, element) = readDouble(input, "geometry z");
    }
  }

  requireKeyword(input, "periodic_pairs");
  const int numPeriodicPairs = readInt(input, "periodic pair count");
  if (numPeriodicPairs < 0) {
    throw std::invalid_argument("Periodic pair count cannot be negative.");
  }
  std::unordered_set<int> usedPeriodicFaces;
  std::unordered_set<PersistentId> periodicPairIds;
  for (int pairIndex = 0; pairIndex < numPeriodicPairs; ++pairIndex) {
    const PersistentId pairId = readId(input, "periodic pair id");
    if (pairId < 0) {
      throw std::invalid_argument(
          "External periodic pair ids must be nonnegative.");
    }
    if (!periodicPairIds.insert(pairId).second) {
      throw std::invalid_argument("Duplicate external periodic pair id.");
    }
    const int primaryFace = compactId(
        faceById, readId(input, "periodic primary face"),
        "External periodic primary face");
    const int secondaryFace = compactId(
        faceById, readId(input, "periodic secondary face"),
        "External periodic secondary face");
    Eigen::Vector3d translation;
    translation.x() = readDouble(input, "periodic translation x");
    translation.y() = readDouble(input, "periodic translation y");
    translation.z() = readDouble(input, "periodic translation z");
    if (primaryFace == secondaryFace ||
        !usedPeriodicFaces.insert(primaryFace).second ||
        !usedPeriodicFaces.insert(secondaryFace).second) {
      throw std::invalid_argument(
          "External periodic face is self-paired or used more than once.");
    }
    PeriodicFacePair3D pair;
    pair.primaryFace = primaryFace;
    pair.secondaryFace = secondaryFace;
    pair.primaryElement = boundaryOwner(data.topology, primaryFace);
    pair.secondaryElement = boundaryOwner(data.topology, secondaryFace);
    pair.primaryLocalFace =
        findLocalFace(data.topology, pair.primaryElement, primaryFace);
    pair.secondaryLocalFace =
        findLocalFace(data.topology, pair.secondaryElement, secondaryFace);
    pair.secondaryPermutation = inferTranslatedPermutation(
        data.topology, primaryFace, secondaryFace, translation);
    pair.translation = translation;
    data.topology.periodicFacePairs.push_back(pair);
  }
  requireKeyword(input, "end");
  std::string trailing;
  if (input >> trailing) {
    throw std::invalid_argument(
        "Unexpected trailing token after external hex mesh end marker.");
  }
  return data;
}

#if DGSEM_USE_MPI
void checkMpi(int code, const char* context) {
  if (code != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}
#endif

}  // namespace

std::shared_ptr<UnstructuredHexMesh3D> ExternalHexMeshData3D::buildMesh(
    const OrthonormalLegendre3D& solutionReference,
    double faceCoordinateTolerance) const {
  const OrthonormalLegendre3D geometryReference(geometryDegree);
  return std::make_shared<UnstructuredHexMesh3D>(
      topology, geometryX, geometryY, geometryZ, geometryReference,
      solutionReference, faceCoordinateTolerance);
}

ExternalHexMeshData3D readExternalHexMesh3D(
    const std::filesystem::path& path) {
  std::istringstream input(readWholeFile(path));
  return parseExternalHexMesh3D(input);
}

ExternalHexMeshData3D readExternalHexMeshDistributed3D(
    const std::filesystem::path& path, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int rank = 0;
  checkMpi(MPI_Comm_rank(communicator, &rank), "MPI_Comm_rank");
  std::string text;
  std::string rootError;
  int rootReadSucceeded = 1;
  if (rank == 0) {
    try {
      text = readWholeFile(path);
    } catch (const std::exception& error) {
      rootReadSucceeded = 0;
      rootError = error.what();
    }
  }
  checkMpi(MPI_Bcast(&rootReadSucceeded, 1, MPI_INT, 0, communicator),
           "MPI_Bcast external mesh read status");
  if (rootReadSucceeded == 0) {
    unsigned long long errorSize =
        static_cast<unsigned long long>(rootError.size());
    checkMpi(MPI_Bcast(&errorSize, 1, MPI_UNSIGNED_LONG_LONG, 0,
                       communicator),
             "MPI_Bcast external mesh error size");
    if (errorSize > static_cast<unsigned long long>(
                        std::numeric_limits<int>::max())) {
      throw std::runtime_error("External mesh read error message is too long.");
    }
    rootError.resize(static_cast<std::size_t>(errorSize));
    checkMpi(MPI_Bcast(rootError.empty() ? nullptr : rootError.data(),
                       static_cast<int>(errorSize), MPI_CHAR, 0,
                       communicator),
             "MPI_Bcast external mesh error");
    throw std::runtime_error(rootError);
  }
  unsigned long long size =
      static_cast<unsigned long long>(text.size());
  checkMpi(MPI_Bcast(&size, 1, MPI_UNSIGNED_LONG_LONG, 0, communicator),
           "MPI_Bcast external mesh size");
  if (size > static_cast<unsigned long long>(
                 std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "External mesh text exceeds the MPI broadcast count limit.");
  }
  text.resize(static_cast<std::size_t>(size));
  checkMpi(MPI_Bcast(text.empty() ? nullptr : text.data(),
                     static_cast<int>(size), MPI_CHAR, 0, communicator),
           "MPI_Bcast external mesh text");
  std::istringstream input(text);
  return parseExternalHexMesh3D(input);
#else
  (void)communicator;
  return readExternalHexMesh3D(path);
#endif
}

}  // namespace dgsem
