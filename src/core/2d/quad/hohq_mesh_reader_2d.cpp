#include "dgsem/core/2d/quad/hohq_mesh_reader_2d.hpp"

#include "dgsem/core/2d/reference_element_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dgsem {
namespace {

struct HohqSurfaceRecord2D {
  int startNode = -1;
  int endNode = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalSide = -1;
  int secondaryLocalSide = -1;
};

struct PendingCurvedFace2D {
  int localFace = -1;
  std::vector<MeshPoint2D> interpolationPoints;
};

struct FaceEndpointKey {
  int first = -1;
  int second = -1;

  bool operator==(const FaceEndpointKey& other) const noexcept {
    return first == other.first && second == other.second;
  }
};

struct FaceEndpointKeyHash {
  std::size_t operator()(const FaceEndpointKey& key) const noexcept {
    const std::size_t h1 = std::hash<int>{}(key.first);
    const std::size_t h2 = std::hash<int>{}(key.second);
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
  }
};

std::string readToken(std::istream& input, const char* context) {
  std::string token;
  if (!(input >> token)) {
    throw std::runtime_error(std::string("Unexpected end of HOHQMesh file while reading ") +
                             context + ".");
  }
  return token;
}

int readInt(std::istream& input, const char* context) {
  int value = 0;
  if (!(input >> value)) {
    throw std::runtime_error(std::string("Invalid integer in HOHQMesh file while reading ") +
                             context + ".");
  }
  return value;
}

double readDouble(std::istream& input, const char* context) {
  double value = 0.0;
  if (!(input >> value)) {
    throw std::runtime_error(std::string("Invalid floating-point value in HOHQMesh file while reading ") +
                             context + ".");
  }
  return value;
}

MeshPoint2D readPlanarPoint(std::istream& input, const char* context) {
  MeshPoint2D point;
  point.x = readDouble(input, context);
  point.y = readDouble(input, context);
  const double z = readDouble(input, context);
  if (std::abs(z) > 1.0e-12) {
    throw std::invalid_argument(
        std::string("HOHQMesh ") + context +
        " has nonzero z-coordinate in a 2D reader.");
  }
  return point;
}

int localFaceFromHohqSide(int side) {
  switch (side) {
    case 1:
      return OrthonormalLegendre2D::kBottomFace;
    case 2:
      return OrthonormalLegendre2D::kRightFace;
    case 3:
      return OrthonormalLegendre2D::kTopFace;
    case 4:
      return OrthonormalLegendre2D::kLeftFace;
    default:
      throw std::out_of_range("HOHQMesh local side index must be in [1, 4].");
  }
}

int localFaceFromSignedHohqSide(int side) {
  if (side == 0) {
    throw std::out_of_range("HOHQMesh signed local side cannot be zero here.");
  }
  return localFaceFromHohqSide(side < 0 ? -side : side);
}

std::pair<int, int> localFaceEndpoints(const QuadElementNodes2D& element,
                                       int localFace) {
  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      return {element[0], element[3]};
    case OrthonormalLegendre2D::kRightFace:
      return {element[1], element[2]};
    case OrthonormalLegendre2D::kBottomFace:
      return {element[0], element[1]};
    case OrthonormalLegendre2D::kTopFace:
      return {element[3], element[2]};
    default:
      throw std::out_of_range("Unknown quadrilateral local face.");
  }
}

bool isBoundaryLabel(const std::string& label) { return label != "---"; }

FaceEndpointKey makeEndpointKey(int a, int b) {
  if (a < 0 || b < 0 || a == b) {
    throw std::invalid_argument("HOHQMesh surface has invalid endpoint nodes.");
  }
  return {std::min(a, b), std::max(a, b)};
}

bool sameUnorderedEndpoints(std::pair<int, int> endpoints, int startNode,
                            int endNode) {
  return makeEndpointKey(endpoints.first, endpoints.second) ==
         makeEndpointKey(startNode, endNode);
}

bool sameOrderedEndpoints(std::pair<int, int> first,
                          std::pair<int, int> second) {
  return first.first == second.first && first.second == second.second;
}

bool reversedOrderedEndpoints(std::pair<int, int> first,
                              std::pair<int, int> second) {
  return first.first == second.second && first.second == second.first;
}

void validateCount(int count, const char* name) {
  if (count < 0) {
    throw std::invalid_argument(std::string("HOHQMesh ") + name + " count cannot be negative.");
  }
}

void validateSurfaceRecord(const HohqSurfaceRecord2D& record, int numCorners,
                           int numElements) {
  if (record.startNode < 0 || record.startNode >= numCorners ||
      record.endNode < 0 || record.endNode >= numCorners) {
    throw std::out_of_range("HOHQMesh surface references an invalid corner node.");
  }
  if (record.startNode == record.endNode) {
    throw std::invalid_argument(
        "HOHQMesh surface endpoints must reference two distinct node ids.");
  }
  if (record.primaryElement < 0 || record.primaryElement >= numElements) {
    throw std::out_of_range("HOHQMesh surface references an invalid primary element.");
  }
  localFaceFromHohqSide(record.primaryLocalSide);
  if (record.secondaryElement < 0) {
    if (record.secondaryLocalSide != 0) {
      throw std::invalid_argument(
          "HOHQMesh boundary surface must use secondary local side 0.");
    }
    return;
  }
  if (record.secondaryElement >= numElements) {
    throw std::out_of_range("HOHQMesh surface references an invalid secondary element.");
  }
  localFaceFromSignedHohqSide(record.secondaryLocalSide);
}

bool curvedFaceBelongsToSurface(const CurvedQuadFace2D& curvedFace,
                                const std::vector<HohqSurfaceRecord2D>& surfaces) {
  for (const HohqSurfaceRecord2D& surface : surfaces) {
    if (surface.primaryElement == curvedFace.element &&
        localFaceFromHohqSide(surface.primaryLocalSide) == curvedFace.localFace) {
      return true;
    }
    if (surface.secondaryElement == curvedFace.element &&
        localFaceFromSignedHohqSide(surface.secondaryLocalSide) == curvedFace.localFace) {
      return true;
    }
  }
  return false;
}

std::unordered_map<FaceEndpointKey, std::string, FaceEndpointKeyHash>
buildBoundaryLabelMap(const std::vector<QuadBoundaryEdge2D>& boundaryEdges) {
  std::unordered_map<FaceEndpointKey, std::string, FaceEndpointKeyHash> labels;
  labels.reserve(boundaryEdges.size());
  for (const QuadBoundaryEdge2D& edge : boundaryEdges) {
    if (edge.boundaryName.empty()) {
      throw std::invalid_argument("HOHQMesh boundary edge has an empty label.");
    }
    const FaceEndpointKey key = makeEndpointKey(edge.startNode, edge.endNode);
    if (!labels.emplace(key, edge.boundaryName).second) {
      throw std::invalid_argument("HOHQMesh boundary labels contain a duplicate edge.");
    }
  }
  return labels;
}

void setElementFace(MeshTopology2D& topology, int element, int localFace, int face) {
  if (topology.elementToFace(localFace, element) >= 0) {
    throw std::invalid_argument("HOHQMesh surface table assigns an element side twice.");
  }
  topology.elementToFace(localFace, element) = face;
}

void validateSurfaceLocalEndpoints(const CurvilinearQuadMeshData2D& data,
                                   const HohqSurfaceRecord2D& record,
                                   int localFace, int element,
                                   const char* ownerName) {
  const auto endpoints = localFaceEndpoints(data.elements[element], localFace);
  if (!sameUnorderedEndpoints(endpoints, record.startNode, record.endNode)) {
    throw std::invalid_argument(
        std::string("HOHQMesh surface ") + ownerName +
        " local side has inconsistent endpoints.");
  }
}

void validateSurfaceOrientation(const CurvilinearQuadMeshData2D& data,
                                const HohqSurfaceRecord2D& record,
                                int primaryLocalFace, int secondaryLocalFace) {
  const auto primaryEndpoints =
      localFaceEndpoints(data.elements[record.primaryElement], primaryLocalFace);
  const auto secondaryEndpoints =
      localFaceEndpoints(data.elements[record.secondaryElement], secondaryLocalFace);
  const bool matchingOrientation =
      sameOrderedEndpoints(primaryEndpoints, secondaryEndpoints);
  const bool flippedOrientation =
      reversedOrderedEndpoints(primaryEndpoints, secondaryEndpoints);
  if (!matchingOrientation && !flippedOrientation) {
    throw std::invalid_argument(
        "HOHQMesh surface local side endpoints are not pairwise compatible.");
  }
  const bool recordSaysFlipped = record.secondaryLocalSide < 0;
  if (recordSaysFlipped != flippedOrientation) {
    throw std::invalid_argument(
        "HOHQMesh surface secondary orientation sign is inconsistent with local side endpoints.");
  }
}

void validateCurvedFacesAgainstSurfaces(
    const CurvilinearQuadMeshData2D& data,
    const std::vector<HohqSurfaceRecord2D>& surfaces) {
  for (const CurvedQuadFace2D& curvedFace : data.curvedFaces) {
    if (!curvedFaceBelongsToSurface(curvedFace, surfaces)) {
      throw std::invalid_argument(
          "HOHQMesh curved face entry does not correspond to any surface record.");
    }
  }
}

MeshTopology2D buildTopologyFromHohqSurfaces(
    const CurvilinearQuadMeshData2D& data,
    const std::vector<HohqSurfaceRecord2D>& surfaces) {
  MeshTopology2D topology;
  topology.numElements = static_cast<int>(data.elements.size());
  topology.numGlobalNodes = static_cast<int>(data.cornerPoints.size());
  topology.numFaces = static_cast<int>(surfaces.size());
  topology.numFacesPerElement = OrthonormalLegendre2D::kNumFaces;
  topology.numFaceNodes = std::max(1, data.geometryDegree + 1);

  topology.nodeX.setZero(topology.numGlobalNodes);
  topology.nodeY.setZero(topology.numGlobalNodes);
  topology.elementToNode.setZero(4, topology.numElements);
  topology.faceToNode.setZero(2, topology.numFaces);
  topology.faceToElement = Eigen::MatrixXi::Constant(2, topology.numFaces, -1);
  topology.elementToFace =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceBoundaryNames.assign(topology.numFaces, "");

  for (int node = 0; node < topology.numGlobalNodes; ++node) {
    topology.nodeX(node) = data.cornerPoints[node].x;
    topology.nodeY(node) = data.cornerPoints[node].y;
  }
  for (int element = 0; element < topology.numElements; ++element) {
    for (int localNode = 0; localNode < 4; ++localNode) {
      topology.elementToNode(localNode, element) = data.elements[element][localNode];
    }
  }

  const auto boundaryLabels = buildBoundaryLabelMap(data.boundaryEdges);
  std::unordered_set<FaceEndpointKey, FaceEndpointKeyHash> seenFaces;
  std::unordered_set<FaceEndpointKey, FaceEndpointKeyHash> usedBoundaryLabels;
  seenFaces.reserve(surfaces.size());
  usedBoundaryLabels.reserve(boundaryLabels.size());

  for (int face = 0; face < topology.numFaces; ++face) {
    const HohqSurfaceRecord2D& record = surfaces[face];
    const FaceEndpointKey key = makeEndpointKey(record.startNode, record.endNode);
    if (!seenFaces.insert(key).second) {
      throw std::invalid_argument("HOHQMesh surface table contains a duplicate face.");
    }

    topology.faceToNode.col(face) << record.startNode, record.endNode;
    topology.faceToElement(0, face) = record.primaryElement;
    topology.faceToElement(1, face) = record.secondaryElement;

    const int primaryLocalFace = localFaceFromHohqSide(record.primaryLocalSide);
    validateSurfaceLocalEndpoints(data, record, primaryLocalFace,
                                  record.primaryElement, "primary");
    setElementFace(topology, record.primaryElement, primaryLocalFace, face);

    if (record.secondaryElement >= 0) {
      if (boundaryLabels.find(key) != boundaryLabels.end()) {
        throw std::invalid_argument(
            "HOHQMesh interior surface has a physical boundary label.");
      }
      const int secondaryLocalFace =
          localFaceFromSignedHohqSide(record.secondaryLocalSide);
      validateSurfaceLocalEndpoints(data, record, secondaryLocalFace,
                                    record.secondaryElement, "secondary");
      validateSurfaceOrientation(data, record, primaryLocalFace, secondaryLocalFace);
      setElementFace(topology, record.secondaryElement, secondaryLocalFace, face);
      continue;
    }

    const auto label = boundaryLabels.find(key);
    if (label == boundaryLabels.end()) {
      throw std::invalid_argument(
          "HOHQMesh boundary surface is missing a physical boundary label.");
    }
    topology.faceBoundaryNames[face] = label->second;
    usedBoundaryLabels.insert(key);
  }

  if (usedBoundaryLabels.size() != boundaryLabels.size()) {
    throw std::invalid_argument(
        "HOHQMesh boundary labels contain an edge missing from the surface table.");
  }
  for (int element = 0; element < topology.numElements; ++element) {
    for (int localFace = 0; localFace < topology.numFacesPerElement; ++localFace) {
      if (topology.elementToFace(localFace, element) < 0) {
        throw std::invalid_argument("HOHQMesh surface table does not cover every element side.");
      }
    }
  }

  return topology;
}

CurvilinearQuadMeshData2D parseHohqMesh2D(std::istream& input) {
  const std::string header = readToken(input, "mesh header");
  if (header != "ISM-V2") {
    throw std::invalid_argument("Unsupported HOHQMesh file header: " + header);
  }

  const int numCorners = readInt(input, "number of corners");
  const int numSurfaces = readInt(input, "number of surfaces");
  const int numElements = readInt(input, "number of elements");
  const int geometryDegree = readInt(input, "geometry degree");
  validateCount(numCorners, "corner");
  validateCount(numSurfaces, "surface");
  validateCount(numElements, "element");
  if (geometryDegree < 1) {
    throw std::invalid_argument("HOHQMesh geometry degree must be >= 1.");
  }

  CurvilinearQuadMeshData2D data;
  data.geometryDegree = geometryDegree;
  data.cornerPoints.reserve(numCorners);
  data.elements.reserve(numElements);

  for (int corner = 0; corner < numCorners; ++corner) {
    data.cornerPoints.push_back(readPlanarPoint(input, "corner coordinate"));
  }

  std::vector<HohqSurfaceRecord2D> surfaces;
  surfaces.reserve(numSurfaces);
  for (int surface = 0; surface < numSurfaces; ++surface) {
    HohqSurfaceRecord2D record;
    record.startNode = readInt(input, "surface start node") - 1;
    record.endNode = readInt(input, "surface end node") - 1;
    record.primaryElement = readInt(input, "surface primary element") - 1;
    const int secondaryElement = readInt(input, "surface secondary element");
    record.secondaryElement = secondaryElement == 0 ? -1 : secondaryElement - 1;
    record.primaryLocalSide = readInt(input, "surface primary local side");
    record.secondaryLocalSide = readInt(input, "surface secondary local side");
    validateSurfaceRecord(record, numCorners, numElements);
    surfaces.push_back(record);
  }

  for (int elementIndex = 0; elementIndex < numElements; ++elementIndex) {
    QuadElementNodes2D element{};
    for (int node = 0; node < 4; ++node) {
      const int hohqNode = readInt(input, "element corner node") - 1;
      if (hohqNode < 0 || hohqNode >= numCorners) {
        throw std::out_of_range("HOHQMesh element references an invalid corner node.");
      }
      element[node] = hohqNode;
    }
    data.elements.push_back(element);

    std::array<int, 4> curvedSideFlags{};
    for (int side = 0; side < 4; ++side) {
      curvedSideFlags[side] = readInt(input, "curved side flag");
      if (curvedSideFlags[side] != 0 && curvedSideFlags[side] != 1) {
        throw std::invalid_argument("HOHQMesh curved side flag must be 0 or 1.");
      }
    }

    std::vector<PendingCurvedFace2D> pendingCurvedFaces;
    for (int side = 1; side <= 4; ++side) {
      if (curvedSideFlags[side - 1] == 0) {
        continue;
      }

      PendingCurvedFace2D pending;
      pending.localFace = localFaceFromHohqSide(side);
      pending.interpolationPoints.reserve(geometryDegree + 1);
      for (int pointIndex = 0; pointIndex <= geometryDegree; ++pointIndex) {
        pending.interpolationPoints.push_back(
            readPlanarPoint(input, "curved side coordinate"));
      }
      pendingCurvedFaces.push_back(std::move(pending));
    }

    std::array<std::string, 4> labels{};
    for (int side = 1; side <= 4; ++side) {
      labels[side - 1] = readToken(input, "element side label");
    }

    for (int side = 1; side <= 4; ++side) {
      const std::string& label = labels[side - 1];
      if (!isBoundaryLabel(label)) {
        continue;
      }
      const int localFace = localFaceFromHohqSide(side);
      const auto endpoints = localFaceEndpoints(element, localFace);
      data.boundaryEdges.push_back({endpoints.first, endpoints.second, label});
    }

    for (const PendingCurvedFace2D& pending : pendingCurvedFaces) {
      std::string boundaryName;
      for (int side = 1; side <= 4; ++side) {
        const int localFace = localFaceFromHohqSide(side);
        if (localFace == pending.localFace && isBoundaryLabel(labels[side - 1])) {
          boundaryName = labels[side - 1];
          break;
        }
      }
      data.curvedFaces.push_back(
          {elementIndex, pending.localFace, boundaryName,
           pending.interpolationPoints});
    }
  }

  data.topology = buildTopologyFromHohqSurfaces(data, surfaces);
  validateCurvedFacesAgainstSurfaces(data, surfaces);

  return data;
}

std::uint64_t pathFingerprint(const std::filesystem::path& path) noexcept {
  constexpr std::uint64_t offset = 14695981039346656037ULL;
  constexpr std::uint64_t prime = 1099511628211ULL;
  std::uint64_t hash = offset;
  for (const unsigned char byte : path.string()) {
    hash ^= static_cast<std::uint64_t>(byte);
    hash *= prime;
  }
  return hash;
}

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

std::pair<std::uint64_t, std::uint64_t> uniformByteRange(
    std::uint64_t count, int rank, int size) {
  const std::uint64_t ranks = static_cast<std::uint64_t>(size);
  const std::uint64_t base = count / ranks;
  const std::uint64_t remainder = count % ranks;
  const std::uint64_t rankValue = static_cast<std::uint64_t>(rank);
  return {
      rankValue * base + std::min(rankValue, remainder),
      base + (rankValue < remainder ? 1 : 0)};
}

#endif

}  // namespace

CurvilinearQuadMeshData2D readHohqMesh2D(
    const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Cannot open HOHQMesh file: " + path.string());
  }
  return parseHohqMesh2D(input);
}

CurvilinearQuadMeshData2D readHohqMeshDistributed2D(
    const std::filesystem::path& path, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int rank = 0;
  int size = 1;
  checkMpiError(MPI_Comm_rank(communicator, &rank),
                "MPI_Comm_rank distributed HOHQMesh read");
  checkMpiError(MPI_Comm_size(communicator, &size),
                "MPI_Comm_size distributed HOHQMesh read");
  if (path.empty()) {
    throw std::invalid_argument(
        "Distributed HOHQMesh input path must not be empty.");
  }
  const std::uint64_t localPathFingerprint = pathFingerprint(path);
  std::uint64_t minimumPathFingerprint = 0;
  std::uint64_t maximumPathFingerprint = 0;
  checkMpiError(
      MPI_Allreduce(&localPathFingerprint, &minimumPathFingerprint, 1,
                    MPI_UINT64_T, MPI_MIN, communicator),
      "MPI_Allreduce distributed HOHQMesh path minimum");
  checkMpiError(
      MPI_Allreduce(&localPathFingerprint, &maximumPathFingerprint, 1,
                    MPI_UINT64_T, MPI_MAX, communicator),
      "MPI_Allreduce distributed HOHQMesh path maximum");
  if (minimumPathFingerprint != maximumPathFingerprint) {
    throw std::invalid_argument(
        "Distributed HOHQMesh input path differs across ranks.");
  }

  MPI_File file = MPI_FILE_NULL;
  checkMpiError(
      MPI_File_open(communicator,
                    const_cast<char*>(path.string().c_str()),
                    MPI_MODE_RDONLY, MPI_INFO_NULL, &file),
      "MPI_File_open distributed HOHQMesh");
  MPI_Offset fileSize = 0;
  const int sizeError = MPI_File_get_size(file, &fileSize);
  if (sizeError != MPI_SUCCESS || fileSize <= 0 ||
      static_cast<std::uint64_t>(fileSize) >
          static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    MPI_File_close(&file);
    throw std::runtime_error(
        "Distributed HOHQMesh file is empty, unreadable, or exceeds "
        "the current replicated-parser MPI range.");
  }
  const std::uint64_t numBytes = static_cast<std::uint64_t>(fileSize);
  const auto localRange = uniformByteRange(numBytes, rank, size);
  std::vector<char> localBytes(static_cast<std::size_t>(localRange.second));
  const int readError = MPI_File_read_at_all(
      file, static_cast<MPI_Offset>(localRange.first),
      localBytes.empty() ? nullptr : localBytes.data(),
      static_cast<int>(localBytes.size()), MPI_CHAR, MPI_STATUS_IGNORE);
  const int closeError = MPI_File_close(&file);
  checkMpiError(readError, "MPI_File_read_at_all distributed HOHQMesh");
  checkMpiError(closeError, "MPI_File_close distributed HOHQMesh");

  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  std::vector<int> offsets(static_cast<std::size_t>(size), 0);
  int total = 0;
  for (int source = 0; source < size; ++source) {
    const auto range = uniformByteRange(numBytes, source, size);
    counts[static_cast<std::size_t>(source)] =
        static_cast<int>(range.second);
    offsets[static_cast<std::size_t>(source)] = total;
    total += counts[static_cast<std::size_t>(source)];
  }
  std::vector<char> globalBytes(static_cast<std::size_t>(total));
  checkMpiError(
      MPI_Allgatherv(localBytes.empty() ? nullptr : localBytes.data(),
                     static_cast<int>(localBytes.size()), MPI_CHAR,
                     globalBytes.data(), counts.data(), offsets.data(),
                     MPI_CHAR, communicator),
      "MPI_Allgatherv distributed HOHQMesh text");
  std::istringstream input(
      std::string(globalBytes.data(), globalBytes.size()));
  return parseHohqMesh2D(input);
#else
  (void)communicator;
  return readHohqMesh2D(path);
#endif
}

}  // namespace dgsem
