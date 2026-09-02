#include "dgsem/core/2d/amr/distributed_amr_restart_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

constexpr std::array<unsigned char, 8> kMagic = {
    {'D', 'G', 'A', 'M', 'R', 'I', 'O', '2'}};
constexpr std::uint32_t kFormatVersion = 2;
constexpr std::uint32_t kFormatFlags = 1;
constexpr std::uint64_t kHeaderBytes = 128;
constexpr std::uint64_t kLeafRecordBytes = 24;
constexpr std::uint64_t kHistoryRecordBytes = 24;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct RestartHeader2D {
  DistributedAMRRestartMetadata2D metadata;
  std::uint64_t meshRevision = 0;
  std::uint64_t numRoots = 0;
  std::uint32_t numVariables = 0;
  std::uint32_t numNodes = 0;
  std::uint32_t writerRanks = 0;
  std::uint64_t numLeaves = 0;
  std::uint64_t numHistory = 0;
  std::uint64_t geometryFingerprint = 0;
  std::uint64_t payloadFingerprint = 0;
  std::uint64_t topologyOffset = kHeaderBytes;
  std::uint64_t historyOffset = 0;
  std::uint64_t valuesOffset = 0;
  std::uint64_t fileBytes = 0;
};

struct PackedOwnedRestartData2D {
  std::vector<std::uint64_t> globalIndices;
  std::vector<unsigned char> topology;
  std::vector<unsigned char> values;
  std::uint64_t leafFingerprintXor = 0;
};

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

#endif

void communicatorRankAndSize(MPI_Comm communicator, int& rank, int& size) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator, &rank),
                "MPI_Comm_rank restart");
  checkMpiError(MPI_Comm_size(communicator, &size),
                "MPI_Comm_size restart");
#else
  (void)communicator;
  rank = 0;
  size = 1;
#endif
}

std::runtime_error restartError(const std::filesystem::path& path,
                                const std::string& message) {
  return std::runtime_error("Distributed AMR restart file '" +
                            path.string() + "': " + message);
}

std::uint64_t checkedAdd(std::uint64_t lhs, std::uint64_t rhs,
                         const std::filesystem::path& path) {
  if (lhs > std::numeric_limits<std::uint64_t>::max() - rhs) {
    throw restartError(path, "file layout size overflows uint64.");
  }
  return lhs + rhs;
}

std::uint64_t checkedMultiply(std::uint64_t lhs, std::uint64_t rhs,
                              const std::filesystem::path& path) {
  if (lhs != 0 &&
      rhs > std::numeric_limits<std::uint64_t>::max() / lhs) {
    throw restartError(path, "file layout size overflows uint64.");
  }
  return lhs * rhs;
}

std::size_t checkedSize(std::uint64_t value,
                        const std::filesystem::path& path,
                        const char* context) {
  if (value >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw restartError(path, std::string(context) + " exceeds size_t.");
  }
  return static_cast<std::size_t>(value);
}

int checkedMpiCount(std::size_t value, const char* context) {
  if (value >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(std::string(context) +
                              " exceeds the MPI int count range.");
  }
  return static_cast<int>(value);
}

void hashByte(std::uint64_t& hash, unsigned char value) noexcept {
  hash ^= static_cast<std::uint64_t>(value);
  hash *= kFnvPrime;
}

void hashBytes(std::uint64_t& hash, const unsigned char* data,
               std::size_t count) noexcept {
  for (std::size_t index = 0; index < count; ++index) {
    hashByte(hash, data[index]);
  }
}

template <typename UInt>
void hashUnsigned(std::uint64_t& hash, UInt value) noexcept {
  static_assert(std::is_unsigned<UInt>::value,
                "hashUnsigned requires an unsigned integer.");
  std::uint64_t remaining = static_cast<std::uint64_t>(value);
  for (std::size_t index = 0; index < sizeof(UInt); ++index) {
    hashByte(hash, static_cast<unsigned char>(remaining & 0xffULL));
    remaining >>= 8;
  }
}

void hashDouble(std::uint64_t& hash, double value) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  hashUnsigned(hash, bits);
}

void hashCell(std::uint64_t& hash, const CellId2D& cell) noexcept {
  hashUnsigned(hash, cell.rootId());
  hashUnsigned(hash, cell.mortonPath());
  hashByte(hash, static_cast<unsigned char>(cell.level()));
}

template <typename UInt>
void appendUnsigned(std::vector<unsigned char>& bytes, UInt value) {
  static_assert(std::is_unsigned<UInt>::value,
                "appendUnsigned requires an unsigned integer.");
  std::uint64_t remaining = static_cast<std::uint64_t>(value);
  for (std::size_t index = 0; index < sizeof(UInt); ++index) {
    bytes.push_back(static_cast<unsigned char>(remaining & 0xffULL));
    remaining >>= 8;
  }
}

template <typename UInt>
UInt readUnsigned(const std::vector<unsigned char>& bytes,
                  std::size_t& offset,
                  const std::filesystem::path& path) {
  static_assert(std::is_unsigned<UInt>::value,
                "readUnsigned requires an unsigned integer.");
  if (offset > bytes.size() || bytes.size() - offset < sizeof(UInt)) {
    throw restartError(path, "contains a truncated integer record.");
  }
  std::uint64_t value = 0;
  for (std::size_t index = sizeof(UInt); index-- > 0;) {
    value = (value << 8) | bytes[offset + index];
  }
  offset += sizeof(UInt);
  return static_cast<UInt>(value);
}

void appendDouble(std::vector<unsigned char>& bytes, double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  appendUnsigned(bytes, bits);
}

double readDouble(const std::vector<unsigned char>& bytes,
                  std::size_t& offset,
                  const std::filesystem::path& path) {
  const std::uint64_t bits =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint64_t valueBytesPerLeaf(const RestartHeader2D& header,
                                const std::filesystem::path& path) {
  return checkedMultiply(
      checkedMultiply(static_cast<std::uint64_t>(header.numVariables),
                      static_cast<std::uint64_t>(header.numNodes), path),
      sizeof(double), path);
}

void completeFileLayout(RestartHeader2D& header,
                        const std::filesystem::path& path) {
  header.topologyOffset = kHeaderBytes;
  header.historyOffset = checkedAdd(
      header.topologyOffset,
      checkedMultiply(header.numLeaves, kLeafRecordBytes, path), path);
  header.valuesOffset = checkedAdd(
      header.historyOffset,
      checkedMultiply(header.numHistory, kHistoryRecordBytes, path), path);
  header.fileBytes = checkedAdd(
      header.valuesOffset,
      checkedMultiply(header.numLeaves, valueBytesPerLeaf(header, path),
                      path),
      path);
}

std::vector<unsigned char> packHeader(const RestartHeader2D& header) {
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(kHeaderBytes));
  bytes.insert(bytes.end(), kMagic.begin(), kMagic.end());
  appendUnsigned(bytes, kFormatVersion);
  appendUnsigned(bytes, static_cast<std::uint32_t>(kHeaderBytes));
  appendDouble(bytes, header.metadata.time);
  appendDouble(bytes, header.metadata.stepSize);
  appendUnsigned(
      bytes, static_cast<std::uint64_t>(header.metadata.acceptedSteps));
  appendUnsigned(bytes, header.meshRevision);
  appendUnsigned(bytes, header.numRoots);
  appendUnsigned(bytes, header.numVariables);
  appendUnsigned(bytes, header.numNodes);
  appendUnsigned(bytes, header.writerRanks);
  appendUnsigned(bytes, kFormatFlags);
  appendUnsigned(bytes, header.numLeaves);
  appendUnsigned(bytes, header.numHistory);
  appendUnsigned(bytes, header.geometryFingerprint);
  appendUnsigned(bytes, header.payloadFingerprint);
  appendUnsigned(bytes, header.topologyOffset);
  appendUnsigned(bytes, header.historyOffset);
  appendUnsigned(bytes, header.valuesOffset);
  if (bytes.size() != kHeaderBytes) {
    throw std::logic_error(
        "Distributed AMR restart header packing invariant failed.");
  }
  return bytes;
}

RestartHeader2D parseHeader(const std::vector<unsigned char>& bytes,
                            const std::filesystem::path& path) {
  if (bytes.size() != kHeaderBytes ||
      !std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) {
    throw restartError(path, "has an invalid MPI-IO signature.");
  }
  std::size_t offset = kMagic.size();
  const std::uint32_t version =
      readUnsigned<std::uint32_t>(bytes, offset, path);
  const std::uint32_t headerBytes =
      readUnsigned<std::uint32_t>(bytes, offset, path);
  if (version != kFormatVersion || headerBytes != kHeaderBytes) {
    throw restartError(path, "uses an unsupported MPI-IO format version.");
  }
  RestartHeader2D header;
  header.metadata.time = readDouble(bytes, offset, path);
  header.metadata.stepSize = readDouble(bytes, offset, path);
  const std::uint64_t accepted =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.meshRevision =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.numRoots = readUnsigned<std::uint64_t>(bytes, offset, path);
  header.numVariables =
      readUnsigned<std::uint32_t>(bytes, offset, path);
  header.numNodes = readUnsigned<std::uint32_t>(bytes, offset, path);
  header.writerRanks = readUnsigned<std::uint32_t>(bytes, offset, path);
  const std::uint32_t flags =
      readUnsigned<std::uint32_t>(bytes, offset, path);
  header.numLeaves = readUnsigned<std::uint64_t>(bytes, offset, path);
  header.numHistory = readUnsigned<std::uint64_t>(bytes, offset, path);
  header.geometryFingerprint =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.payloadFingerprint =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.topologyOffset =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.historyOffset =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  header.valuesOffset =
      readUnsigned<std::uint64_t>(bytes, offset, path);
  if (accepted >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max()) ||
      flags != kFormatFlags || header.numRoots == 0 ||
      header.writerRanks == 0 || header.numLeaves == 0 ||
      header.numLeaves >
          static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      header.numHistory > header.numLeaves || header.numVariables == 0 ||
      header.numNodes == 0 || !std::isfinite(header.metadata.time) ||
      !std::isfinite(header.metadata.stepSize) ||
      header.metadata.stepSize < 0.0) {
    throw restartError(path, "contains an invalid MPI-IO header.");
  }
  header.metadata.acceptedSteps = static_cast<std::size_t>(accepted);
  const std::uint64_t storedTopologyOffset = header.topologyOffset;
  const std::uint64_t storedHistoryOffset = header.historyOffset;
  const std::uint64_t storedValuesOffset = header.valuesOffset;
  completeFileLayout(header, path);
  if (header.topologyOffset != storedTopologyOffset ||
      header.historyOffset != storedHistoryOffset ||
      header.valuesOffset != storedValuesOffset) {
    throw restartError(path, "contains inconsistent section offsets.");
  }
  return header;
}

std::vector<unsigned char> packLeafRecord(const CellId2D& cell,
                                          std::uint32_t owner) {
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(kLeafRecordBytes));
  appendUnsigned(bytes, cell.rootId());
  appendUnsigned(bytes, static_cast<std::uint8_t>(cell.level()));
  bytes.insert(bytes.end(), 3, 0);
  appendUnsigned(bytes, cell.mortonPath());
  appendUnsigned(bytes, owner);
  bytes.insert(bytes.end(), 4, 0);
  return bytes;
}

void parseLeafRecord(const std::vector<unsigned char>& bytes,
                     std::size_t recordOffset,
                     const RestartHeader2D& header,
                     const std::filesystem::path& path,
                     CellId2D& cell, int& owner) {
  std::size_t offset = recordOffset;
  const auto root =
      readUnsigned<CellId2D::RootId>(bytes, offset, path);
  const auto level = readUnsigned<std::uint8_t>(bytes, offset, path);
  const bool leadingPaddingIsZero =
      offset + 3 <= bytes.size() && bytes[offset] == 0 &&
      bytes[offset + 1] == 0 && bytes[offset + 2] == 0;
  offset += 3;
  const auto morton =
      readUnsigned<CellId2D::MortonPath>(bytes, offset, path);
  const std::uint32_t ownerWord =
      readUnsigned<std::uint32_t>(bytes, offset, path);
  const bool trailingPaddingIsZero =
      offset + 4 <= bytes.size() && bytes[offset] == 0 &&
      bytes[offset + 1] == 0 && bytes[offset + 2] == 0 &&
      bytes[offset + 3] == 0;
  offset += 4;
  if (offset != recordOffset + kLeafRecordBytes ||
      !leadingPaddingIsZero || !trailingPaddingIsZero ||
      static_cast<std::uint64_t>(root) >= header.numRoots ||
      level > static_cast<std::uint8_t>(CellId2D::kMaxLevel) ||
      ownerWord >= header.writerRanks) {
    throw restartError(path, "contains an invalid leaf record.");
  }
  cell = CellId2D(root, morton, static_cast<int>(level));
  owner = static_cast<int>(ownerWord);
}

std::vector<unsigned char> packHistory(
    const DistributedAMRRestartMetadata2D& metadata) {
  std::vector<unsigned char> bytes;
  bytes.reserve(metadata.coarseningDelayHistory.size() *
                static_cast<std::size_t>(kHistoryRecordBytes));
  for (const auto& entry : metadata.coarseningDelayHistory) {
    appendUnsigned(bytes, entry.first.rootId());
    appendUnsigned(bytes,
                   static_cast<std::uint8_t>(entry.first.level()));
    bytes.insert(bytes.end(), 3, 0);
    appendUnsigned(bytes, entry.first.mortonPath());
    appendUnsigned(bytes, static_cast<std::uint64_t>(entry.second));
  }
  return bytes;
}

std::vector<std::pair<CellId2D, std::size_t>> parseHistory(
    const std::vector<unsigned char>& bytes,
    const RestartHeader2D& header,
    const std::filesystem::path& path) {
  std::vector<std::pair<CellId2D, std::size_t>> history;
  history.reserve(checkedSize(header.numHistory, path, "history count"));
  for (std::uint64_t record = 0; record < header.numHistory; ++record) {
    std::size_t offset = checkedSize(
        checkedMultiply(record, kHistoryRecordBytes, path), path,
        "history offset");
    const auto root =
        readUnsigned<CellId2D::RootId>(bytes, offset, path);
    const auto level = readUnsigned<std::uint8_t>(bytes, offset, path);
    const bool paddingIsZero =
        offset + 3 <= bytes.size() && bytes[offset] == 0 &&
        bytes[offset + 1] == 0 && bytes[offset + 2] == 0;
    offset += 3;
    const auto morton =
        readUnsigned<CellId2D::MortonPath>(bytes, offset, path);
    const std::uint64_t streak =
        readUnsigned<std::uint64_t>(bytes, offset, path);
    if (!paddingIsZero ||
        static_cast<std::uint64_t>(root) >= header.numRoots ||
        level > static_cast<std::uint8_t>(CellId2D::kMaxLevel) ||
        streak == 0 ||
        streak > static_cast<std::uint64_t>(
                     std::numeric_limits<std::size_t>::max())) {
      throw restartError(path, "contains an invalid coarsening history.");
    }
    history.emplace_back(
        CellId2D(root, morton, static_cast<int>(level)),
        static_cast<std::size_t>(streak));
  }
  return history;
}

void appendLeafValues(std::vector<unsigned char>& bytes,
                      const Field2D& field, int element) {
  for (int variable = 0; variable < field.numVars(); ++variable) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      appendDouble(bytes, field.var(variable)(node, element));
    }
  }
}

std::uint64_t leafFingerprint(
    const CellId2D& cell, int storedOwner,
    const unsigned char* valueBytes, std::size_t numValueBytes) noexcept {
  std::uint64_t hash = kFnvOffset;
  hashCell(hash, cell);
  hashUnsigned(hash, static_cast<std::uint32_t>(storedOwner));
  hashBytes(hash, valueBytes, numValueBytes);
  return hash;
}

std::uint64_t payloadFingerprint(
    const RestartHeader2D& header,
    const DistributedAMRRestartMetadata2D& metadata,
    std::uint64_t globalLeafFingerprintXor) noexcept {
  std::uint64_t hash = kFnvOffset;
  hashDouble(hash, metadata.time);
  hashDouble(hash, metadata.stepSize);
  hashUnsigned(
      hash, static_cast<std::uint64_t>(metadata.acceptedSteps));
  hashUnsigned(hash, header.meshRevision);
  hashUnsigned(hash, header.numRoots);
  hashUnsigned(hash, header.numVariables);
  hashUnsigned(hash, header.numNodes);
  hashUnsigned(hash, header.writerRanks);
  hashUnsigned(hash, header.numLeaves);
  hashUnsigned(hash, header.numHistory);
  hashUnsigned(hash, header.geometryFingerprint);
  hashUnsigned(hash, globalLeafFingerprintXor);
  for (const auto& entry : metadata.coarseningDelayHistory) {
    hashCell(hash, entry.first);
    hashUnsigned(hash, static_cast<std::uint64_t>(entry.second));
  }
  return hash;
}

void validateMetadata(
    const DistributedAMRRestartMetadata2D& metadata,
    const std::vector<CellId2D>& activeLeaves) {
  if (!std::isfinite(metadata.time) ||
      !std::isfinite(metadata.stepSize) || metadata.stepSize < 0.0) {
    throw std::invalid_argument(
        "Distributed AMR restart metadata is non-finite or negative.");
  }
  CellId2D previous = CellId2D::root(0);
  bool hasPrevious = false;
  for (const auto& entry : metadata.coarseningDelayHistory) {
    if (entry.second == 0 ||
        !std::binary_search(activeLeaves.begin(), activeLeaves.end(),
                            entry.first)) {
      throw std::invalid_argument(
          "Distributed AMR restart contains an invalid coarsening streak.");
    }
    if (hasPrevious && !(previous < entry.first)) {
      throw std::invalid_argument(
          "Distributed AMR restart coarsening history must be unique and "
          "CellId2D ordered.");
    }
    previous = entry.first;
    hasPrevious = true;
  }
}

std::uint64_t geometryFingerprint(
    const DistributedAdaptiveAMRState2D& state) {
  const ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  std::uint64_t localLeafXor = 0;
  for (const DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    std::uint64_t leafHash = kFnvOffset;
    hashCell(leafHash, leaf.cell);
    for (int node = 0; node < geometry.x.rows(); ++node) {
      hashDouble(leafHash, geometry.x(node, leaf.ownerLocalIndex));
      hashDouble(leafHash, geometry.y(node, leaf.ownerLocalIndex));
    }
    localLeafXor ^= leafHash;
  }

  std::uint64_t globalLeafXor = localLeafXor;
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allreduce(&localLeafXor, &globalLeafXor, 1,
                              MPI_UINT64_T, MPI_BXOR,
                              state.traceExchange().communicator()),
                "MPI_Allreduce restart geometry fingerprint");
#endif
  std::uint64_t hash = kFnvOffset;
  hashUnsigned(hash, static_cast<std::uint64_t>(state.numRoots()));
  hashUnsigned(hash, static_cast<std::uint64_t>(geometry.x.rows()));
  hashUnsigned(hash, static_cast<std::uint64_t>(
                         state.directory().numGlobalLeaves()));
  hashUnsigned(hash, globalLeafXor);
  return hash;
}

std::uint64_t replicatedFingerprint(
    const DistributedAdaptiveAMRState2D& state,
    const DistributedLeafCatalog2D& catalog,
    const DistributedAMRRestartMetadata2D& metadata,
    std::uint64_t geometryHash) noexcept {
  std::uint64_t hash = geometryHash;
  hashDouble(hash, metadata.time);
  hashDouble(hash, metadata.stepSize);
  hashUnsigned(hash, static_cast<std::uint64_t>(metadata.acceptedSteps));
  hashUnsigned(hash, state.meshRevision());
  for (const DistributedLeafRecord2D& leaf :
       catalog.globalRecords()) {
    hashCell(hash, leaf.cell);
    hashUnsigned(hash, static_cast<std::uint32_t>(leaf.ownerRank));
  }
  for (const auto& entry : metadata.coarseningDelayHistory) {
    hashCell(hash, entry.first);
    hashUnsigned(hash, static_cast<std::uint64_t>(entry.second));
  }
  return hash;
}

bool allRanksTrue(bool localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const int local = localValue ? 1 : 0;
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce restart validation");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

std::uint64_t globalXor(std::uint64_t localValue,
                        MPI_Comm communicator) {
#if DGSEM_USE_MPI
  std::uint64_t global = 0;
  checkMpiError(MPI_Allreduce(&localValue, &global, 1, MPI_UINT64_T,
                              MPI_BXOR, communicator),
                "MPI_Allreduce restart payload fingerprint");
  return global;
#else
  (void)communicator;
  return localValue;
#endif
}

void requireReplicatedValue(std::uint64_t localValue,
                            MPI_Comm communicator,
                            const char* context) {
#if DGSEM_USE_MPI
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  checkMpiError(MPI_Allreduce(&localValue, &minimum, 1, MPI_UINT64_T,
                              MPI_MIN, communicator),
                "MPI_Allreduce restart replicated minimum");
  checkMpiError(MPI_Allreduce(&localValue, &maximum, 1, MPI_UINT64_T,
                              MPI_MAX, communicator),
                "MPI_Allreduce restart replicated maximum");
  if (minimum != maximum) {
    throw std::invalid_argument(context);
  }
#else
  (void)localValue;
  (void)communicator;
  (void)context;
#endif
}

std::uint64_t pathFingerprint(const std::filesystem::path& path) noexcept {
  std::uint64_t hash = kFnvOffset;
  const std::string text = path.string();
  hashBytes(hash,
            reinterpret_cast<const unsigned char*>(text.data()),
            text.size());
  return hash;
}

void broadcastRootStatus(bool rootSuccess, std::string rootMessage,
                         int rank, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int success = rootSuccess ? 1 : 0;
  checkMpiError(MPI_Bcast(&success, 1, MPI_INT, 0, communicator),
                "MPI_Bcast restart publication status");
  std::uint64_t length =
      rank == 0 ? static_cast<std::uint64_t>(rootMessage.size()) : 0;
  checkMpiError(MPI_Bcast(&length, 1, MPI_UINT64_T, 0, communicator),
                "MPI_Bcast restart publication message length");
  const int count =
      checkedMpiCount(checkedSize(length, {}, "message length"),
                      "Restart publication message");
  if (rank != 0) {
    rootMessage.resize(static_cast<std::size_t>(length));
  }
  checkMpiError(MPI_Bcast(rootMessage.empty() ? nullptr
                                             : rootMessage.data(),
                          count, MPI_CHAR, 0, communicator),
                "MPI_Bcast restart publication message");
  if (success == 0) {
    throw std::runtime_error(rootMessage);
  }
#else
  (void)rank;
  (void)communicator;
  if (!rootSuccess) {
    throw std::runtime_error(rootMessage);
  }
#endif
}

void replaceFile(const std::filesystem::path& temporaryPath,
                 const std::filesystem::path& finalPath) {
  std::error_code error;
  std::filesystem::rename(temporaryPath, finalPath, error);
  if (error) {
    std::error_code ignored;
    std::filesystem::remove(temporaryPath, ignored);
    throw restartError(finalPath,
                       "could not atomically publish the temporary file.");
  }
}

PackedOwnedRestartData2D packOwnedData(
    const DistributedAdaptiveAMRState2D& state, int numVariables,
    int numNodes) {
  PackedOwnedRestartData2D packed;
  const std::size_t numLocal =
      state.directory().localRecords().size();
  const std::size_t valueStride =
      static_cast<std::size_t>(numVariables) *
      static_cast<std::size_t>(numNodes) * sizeof(double);
  packed.globalIndices.reserve(numLocal);
  packed.topology.reserve(numLocal *
                          static_cast<std::size_t>(kLeafRecordBytes));
  packed.values.reserve(numLocal * valueStride);
  for (const DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    packed.globalIndices.push_back(
        static_cast<std::uint64_t>(leaf.globalLeafIndex));
    const std::vector<unsigned char> topology =
        packLeafRecord(leaf.cell,
                       static_cast<std::uint32_t>(leaf.ownerRank));
    packed.topology.insert(packed.topology.end(), topology.begin(),
                           topology.end());
    const std::size_t valueBegin = packed.values.size();
    appendLeafValues(packed.values, state.localSolution(),
                     leaf.ownerLocalIndex);
    packed.leafFingerprintXor ^=
        leafFingerprint(leaf.cell, leaf.ownerRank,
                        packed.values.data() + valueBegin, valueStride);
  }
  return packed;
}

std::pair<std::uint64_t, std::uint64_t> uniformRange(
    std::uint64_t count, int rank, int size) {
  const std::uint64_t ranks = static_cast<std::uint64_t>(size);
  const std::uint64_t base = count / ranks;
  const std::uint64_t remainder = count % ranks;
  const std::uint64_t rankWord = static_cast<std::uint64_t>(rank);
  const std::uint64_t localCount =
      base + (rankWord < remainder ? 1 : 0);
  const std::uint64_t begin =
      rankWord * base + std::min(rankWord, remainder);
  return {begin, localCount};
}

#if DGSEM_USE_MPI

MPI_Offset mpiOffset(std::uint64_t value,
                     const std::filesystem::path& path) {
  if (value >
      static_cast<std::uint64_t>(std::numeric_limits<MPI_Offset>::max())) {
    throw restartError(path, "file offset exceeds MPI_Offset.");
  }
  return static_cast<MPI_Offset>(value);
}

class MpiFile final {
 public:
  MpiFile(MPI_Comm communicator, const std::filesystem::path& path,
          int mode)
      : communicator_(communicator) {
    const int error = MPI_File_open(
        communicator_, const_cast<char*>(path.string().c_str()), mode,
        MPI_INFO_NULL, &file_);
    checkMpiError(error, "MPI_File_open distributed restart");
    open_ = true;
  }

  MpiFile(const MpiFile&) = delete;
  MpiFile& operator=(const MpiFile&) = delete;

  ~MpiFile() {
    if (open_) {
      MPI_File_close(&file_);
    }
  }

  MPI_File get() const noexcept { return file_; }

  void close() {
    if (open_) {
      checkMpiError(MPI_File_close(&file_),
                    "MPI_File_close distributed restart");
      open_ = false;
    }
  }

 private:
  MPI_Comm communicator_;
  MPI_File file_{};
  bool open_ = false;
};

void setDefaultView(MPI_File file) {
  checkMpiError(
      MPI_File_set_view(file, 0, MPI_BYTE, MPI_BYTE,
                        const_cast<char*>("native"), MPI_INFO_NULL),
      "MPI_File_set_view restart bytes");
}

void collectiveWriteAt(MPI_File file, std::uint64_t offset,
                       const std::vector<unsigned char>& bytes,
                       bool participates,
                       const std::filesystem::path& path) {
  const int count =
      participates ? checkedMpiCount(bytes.size(), "Restart write") : 0;
  checkMpiError(
      MPI_File_write_at_all(
          file, mpiOffset(offset, path),
          participates && !bytes.empty()
              ? const_cast<unsigned char*>(bytes.data())
              : nullptr,
          count, MPI_BYTE, MPI_STATUS_IGNORE),
      "MPI_File_write_at_all distributed restart");
}

std::vector<unsigned char> collectiveReadAt(
    MPI_File file, std::uint64_t offset, std::uint64_t count,
    const std::filesystem::path& path) {
  std::vector<unsigned char> bytes(
      checkedSize(count, path, "collective read byte count"));
  checkMpiError(
      MPI_File_read_at_all(
          file, mpiOffset(offset, path),
          bytes.empty() ? nullptr : bytes.data(),
          checkedMpiCount(bytes.size(), "Restart read"), MPI_BYTE,
          MPI_STATUS_IGNORE),
      "MPI_File_read_at_all distributed restart");
  return bytes;
}

void setIndexedBlockView(
    MPI_File file, std::uint64_t sectionOffset,
    const std::vector<std::uint64_t>& globalIndices,
    std::uint64_t blockBytes, const std::filesystem::path& path) {
  if (blockBytes == 0 ||
      blockBytes >
          static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw restartError(path, "indexed MPI-IO block size is invalid.");
  }
  if (globalIndices.empty()) {
    checkMpiError(
        MPI_File_set_view(file, mpiOffset(sectionOffset, path), MPI_BYTE,
                          MPI_BYTE, const_cast<char*>("native"),
                          MPI_INFO_NULL),
        "MPI_File_set_view empty restart shard");
    return;
  }
  const int count =
      checkedMpiCount(globalIndices.size(), "Restart indexed blocks");
  std::vector<MPI_Aint> displacements(globalIndices.size());
  for (std::size_t index = 0; index < globalIndices.size(); ++index) {
    const std::uint64_t displacement =
        checkedMultiply(globalIndices[index], blockBytes, path);
    if (displacement >
        static_cast<std::uint64_t>(
            std::numeric_limits<MPI_Aint>::max())) {
      throw restartError(path,
                         "indexed file displacement exceeds MPI_Aint.");
    }
    displacements[index] = static_cast<MPI_Aint>(displacement);
  }
  MPI_Datatype fileType = MPI_DATATYPE_NULL;
  checkMpiError(
      MPI_Type_create_hindexed_block(
          count, static_cast<int>(blockBytes), displacements.data(),
          MPI_BYTE, &fileType),
      "MPI_Type_create_hindexed_block restart");
  checkMpiError(MPI_Type_commit(&fileType),
                "MPI_Type_commit restart file view");
  const int setViewError = MPI_File_set_view(
      file, mpiOffset(sectionOffset, path), MPI_BYTE, fileType,
      const_cast<char*>("native"), MPI_INFO_NULL);
  const int freeError = MPI_Type_free(&fileType);
  checkMpiError(setViewError, "MPI_File_set_view indexed restart shard");
  checkMpiError(freeError, "MPI_Type_free restart file view");
}

void collectiveWriteIndexed(
    MPI_File file, std::uint64_t sectionOffset,
    const std::vector<std::uint64_t>& globalIndices,
    std::uint64_t blockBytes, const std::vector<unsigned char>& bytes,
    const std::filesystem::path& path) {
  const std::uint64_t expected =
      checkedMultiply(static_cast<std::uint64_t>(globalIndices.size()),
                      blockBytes, path);
  if (bytes.size() != checkedSize(expected, path, "indexed write size")) {
    throw restartError(path, "indexed write buffer size is inconsistent.");
  }
  setIndexedBlockView(file, sectionOffset, globalIndices, blockBytes, path);
  checkMpiError(
      MPI_File_write_all(
          file, bytes.empty() ? nullptr
                              : const_cast<unsigned char*>(bytes.data()),
          checkedMpiCount(bytes.size(), "Restart indexed write"), MPI_BYTE,
          MPI_STATUS_IGNORE),
      "MPI_File_write_all distributed restart shard");
}

std::vector<unsigned char> collectiveReadIndexed(
    MPI_File file, std::uint64_t sectionOffset,
    const std::vector<std::uint64_t>& globalIndices,
    std::uint64_t blockBytes, const std::filesystem::path& path) {
  const std::uint64_t count =
      checkedMultiply(static_cast<std::uint64_t>(globalIndices.size()),
                      blockBytes, path);
  std::vector<unsigned char> bytes(
      checkedSize(count, path, "indexed read size"));
  setIndexedBlockView(file, sectionOffset, globalIndices, blockBytes, path);
  checkMpiError(
      MPI_File_read_all(file, bytes.empty() ? nullptr : bytes.data(),
                        checkedMpiCount(bytes.size(),
                                        "Restart indexed read"),
                        MPI_BYTE, MPI_STATUS_IGNORE),
      "MPI_File_read_all distributed restart shard");
  return bytes;
}

std::vector<unsigned char> gatherDistributedSection(
    const std::vector<unsigned char>& localBytes,
    std::uint64_t numRecords, std::uint64_t recordBytes,
    int size, const std::filesystem::path& path,
    MPI_Comm communicator) {
  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  std::vector<int> offsets(static_cast<std::size_t>(size), 0);
  int total = 0;
  for (int source = 0; source < size; ++source) {
    const auto range = uniformRange(numRecords, source, size);
    const std::size_t bytes = checkedSize(
        checkedMultiply(range.second, recordBytes, path), path,
        "gathered section rank bytes");
    counts[static_cast<std::size_t>(source)] =
        checkedMpiCount(bytes, "Restart gathered section");
    offsets[static_cast<std::size_t>(source)] = total;
    if (total > std::numeric_limits<int>::max() -
                    counts[static_cast<std::size_t>(source)]) {
      throw restartError(path,
                         "replicated restart section exceeds MPI int.");
    }
    total += counts[static_cast<std::size_t>(source)];
  }
  std::vector<unsigned char> gathered(static_cast<std::size_t>(total));
  checkMpiError(
      MPI_Allgatherv(
          localBytes.empty()
              ? nullptr
              : const_cast<unsigned char*>(localBytes.data()),
          checkedMpiCount(localBytes.size(),
                          "Restart local gathered section"),
          MPI_BYTE, gathered.empty() ? nullptr : gathered.data(),
          counts.data(), offsets.data(), MPI_BYTE, communicator),
      "MPI_Allgatherv restart transaction section");
  return gathered;
}

#endif

std::vector<unsigned char> readSerialSection(
    std::ifstream& input, std::uint64_t offset, std::uint64_t count,
    const std::filesystem::path& path) {
  std::vector<unsigned char> bytes(
      checkedSize(count, path, "serial restart section"));
  input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  if (!input) {
    throw restartError(path, "could not seek to a restart section.");
  }
  input.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  if (!input) {
    throw restartError(path, "is truncated or unreadable.");
  }
  return bytes;
}

void writeSerialFile(const std::filesystem::path& path,
                     const std::vector<unsigned char>& header,
                     const std::vector<unsigned char>& topology,
                     const std::vector<unsigned char>& history,
                     const std::vector<unsigned char>& values) {
  const std::filesystem::path temporaryPath = path.string() + ".tmp";
  std::error_code ignored;
  std::filesystem::remove(temporaryPath, ignored);
  try {
    std::ofstream output(temporaryPath,
                         std::ios::binary | std::ios::trunc);
    if (!output) {
      throw restartError(path,
                         "could not open its temporary output file.");
    }
    const auto write = [&](const std::vector<unsigned char>& bytes) {
      output.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
      if (!output) {
        throw restartError(path, "failed while writing data.");
      }
    };
    write(header);
    write(topology);
    write(history);
    write(values);
    output.flush();
    if (!output) {
      throw restartError(path, "failed while flushing data.");
    }
    output.close();
    replaceFile(temporaryPath, path);
  } catch (...) {
    std::filesystem::remove(temporaryPath, ignored);
    throw;
  }
}

std::vector<std::uint64_t> ownedGlobalIndices(
    const std::vector<int>& owners, int rank) {
  std::vector<std::uint64_t> indices;
  for (std::size_t global = 0; global < owners.size(); ++global) {
    if (owners[global] == rank) {
      indices.push_back(static_cast<std::uint64_t>(global));
    }
  }
  return indices;
}

Field2D unpackLocalSolution(
    const std::vector<unsigned char>& valueBytes,
    const std::vector<std::uint64_t>& globalIndices,
    const std::vector<CellId2D>& leaves,
    const std::vector<int>& storedOwners, int rank,
    const RestartHeader2D& header,
    const std::filesystem::path& path,
    std::uint64_t& localLeafFingerprintXor) {
  if (globalIndices.empty()) {
    if (!valueBytes.empty()) {
      throw restartError(path, "empty rank read a nonempty solution shard.");
    }
    return {};
  }
  Field2D field(static_cast<int>(header.numVariables),
                static_cast<int>(header.numNodes),
                static_cast<int>(globalIndices.size()));
  std::size_t offset = 0;
  const std::size_t stride =
      checkedSize(valueBytesPerLeaf(header, path), path,
                  "solution leaf stride");
  for (std::size_t local = 0; local < globalIndices.size(); ++local) {
    const std::size_t global =
        checkedSize(globalIndices[local], path, "global leaf index");
    const std::size_t valueBegin = offset;
    for (int variable = 0; variable < field.numVars(); ++variable) {
      for (int node = 0; node < field.numNodesPerElement(); ++node) {
        const double value = readDouble(valueBytes, offset, path);
        if (!std::isfinite(value)) {
          throw restartError(path,
                             "contains a non-finite solution value.");
        }
        field.var(variable)(node, static_cast<int>(local)) = value;
      }
    }
    localLeafFingerprintXor ^=
        leafFingerprint(leaves[global], storedOwners[global],
                        valueBytes.data() + valueBegin, stride);
  }
  if (offset != valueBytes.size()) {
    throw restartError(path, "solution shard size is inconsistent.");
  }
  (void)rank;
  return field;
}

}  // namespace

void writeDistributedAMRRestart2D(
    const std::filesystem::path& path,
    const DistributedAdaptiveAMRState2D& state,
    const DistributedAMRRestartMetadata2D& metadata,
    MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);
  if (path.empty()) {
    throw std::invalid_argument(
        "Distributed AMR restart output path must not be empty.");
  }
  requireReplicatedValue(
      pathFingerprint(path), communicator,
      "Distributed AMR restart path differs across ranks.");

  const DistributedLeafCatalog2D catalog =
      gatherDistributedLeafCatalog2D(state.directory(), communicator);
  std::vector<CellId2D> activeLeaves = catalog.leafCells();
  bool locallyValid = true;
  std::string localValidationError;
  const auto invalidate = [&](const std::string& message) {
    locallyValid = false;
    if (localValidationError.empty()) {
      localValidationError = message;
    }
  };
  if (state.directory().rank() != rank ||
      state.directory().size() != size) {
    invalidate("state directory communicator metadata is inconsistent.");
  }
  if (state.directory().numGlobalLeaves() !=
      state.numGlobalLeaves()) {
    invalidate("state and directory global leaf counts differ.");
  }
  if (state.directory().numLocalLeaves() == 0) {
    if (!state.localSolution().empty()) {
      invalidate("an empty rank owns a nonempty solution field.");
    }
  } else if (state.localSolution().empty() ||
             state.localSolution().numElements() !=
                 state.directory().numLocalLeaves()) {
    invalidate("owned leaf and local solution counts differ.");
  } else {
    for (int variable = 0;
         variable < state.localSolution().numVars(); ++variable) {
      if (!state.localSolution().var(variable).allFinite()) {
        invalidate("the local solution contains non-finite values.");
        break;
      }
    }
  }
  try {
    validateMetadata(metadata, activeLeaves);
  } catch (const std::exception& error) {
    invalidate(error.what());
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument(
        localValidationError.empty()
            ? "Distributed AMR restart state/metadata validation failed "
              "on another rank."
            : "Distributed AMR restart validation failed: " +
                  localValidationError);
  }

  int numVariables =
      state.localSolution().empty() ? 0 : state.localSolution().numVars();
  int numNodes = state.localSolution().empty()
                     ? state.traceExchange().numVolumeNodes()
                     : state.localSolution().numNodesPerElement();
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allreduce(MPI_IN_PLACE, &numVariables, 1, MPI_INT,
                              MPI_MAX, communicator),
                "MPI_Allreduce restart variables");
  checkMpiError(MPI_Allreduce(MPI_IN_PLACE, &numNodes, 1, MPI_INT,
                              MPI_MAX, communicator),
                "MPI_Allreduce restart nodes");
#endif
  if (numVariables <= 0 || numNodes <= 0) {
    throw std::invalid_argument(
        "Distributed AMR restart equation shape is invalid.");
  }

  RestartHeader2D header;
  header.metadata = metadata;
  header.meshRevision = state.meshRevision();
  header.numRoots = state.numRoots();
  header.numVariables = static_cast<std::uint32_t>(numVariables);
  header.numNodes = static_cast<std::uint32_t>(numNodes);
  header.writerRanks = static_cast<std::uint32_t>(size);
  header.numLeaves =
      static_cast<std::uint64_t>(catalog.numGlobalLeaves());
  header.numHistory = static_cast<std::uint64_t>(
      metadata.coarseningDelayHistory.size());
  header.geometryFingerprint = geometryFingerprint(state);
  completeFileLayout(header, path);

  const std::uint64_t localReplicatedFingerprint =
      replicatedFingerprint(state, catalog, metadata,
                            header.geometryFingerprint);
  requireReplicatedValue(
      localReplicatedFingerprint, communicator,
      "Distributed AMR restart metadata/topology differs across ranks.");

  PackedOwnedRestartData2D packed =
      packOwnedData(state, numVariables, numNodes);
  const std::uint64_t leafFingerprintXor =
      globalXor(packed.leafFingerprintXor, communicator);
  header.payloadFingerprint =
      payloadFingerprint(header, metadata, leafFingerprintXor);
  const std::vector<unsigned char> headerBytes = packHeader(header);
  const std::vector<unsigned char> historyBytes = packHistory(metadata);

#if DGSEM_USE_MPI
  const std::filesystem::path temporaryPath = path.string() + ".tmp";
  bool rootSuccess = true;
  std::string rootMessage;
  if (rank == 0) {
    std::error_code ignored;
    std::filesystem::remove(temporaryPath, ignored);
  }
  broadcastRootStatus(rootSuccess, rootMessage, rank, communicator);
  checkMpiError(MPI_Barrier(communicator),
                "MPI_Barrier restart temporary file");
  try {
    MpiFile file(communicator, temporaryPath,
                 MPI_MODE_CREATE | MPI_MODE_WRONLY);
    checkMpiError(
        MPI_File_set_size(file.get(),
                          mpiOffset(header.fileBytes, path)),
        "MPI_File_set_size distributed restart");
    setDefaultView(file.get());
    collectiveWriteAt(file.get(), 0, headerBytes, rank == 0, path);
    collectiveWriteAt(file.get(), header.historyOffset, historyBytes,
                      rank == 0, path);
    collectiveWriteIndexed(
        file.get(), header.topologyOffset, packed.globalIndices,
        kLeafRecordBytes, packed.topology, path);
    collectiveWriteIndexed(
        file.get(), header.valuesOffset, packed.globalIndices,
        valueBytesPerLeaf(header, path), packed.values, path);
    checkMpiError(MPI_File_sync(file.get()),
                  "MPI_File_sync distributed restart");
    file.close();
  } catch (...) {
    if (rank == 0) {
      std::error_code ignored;
      std::filesystem::remove(temporaryPath, ignored);
    }
    throw;
  }
  checkMpiError(MPI_Barrier(communicator),
                "MPI_Barrier restart publication");
  if (rank == 0) {
    try {
      replaceFile(temporaryPath, path);
    } catch (const std::exception& error) {
      rootSuccess = false;
      rootMessage = error.what();
    }
  }
  broadcastRootStatus(rootSuccess, std::move(rootMessage), rank,
                      communicator);
#else
  writeSerialFile(path, headerBytes, packed.topology, historyBytes,
                  packed.values);
#endif
}

LoadedDistributedAMRRestart2D loadDistributedAMRRestart2D(
    const std::filesystem::path& path,
    const DistributedAdaptiveDGSolver2D& solver) {
  if (path.empty()) {
    throw std::invalid_argument(
        "Distributed AMR restart input path must not be empty.");
  }
  const int rank = solver.rank();
  const int size = solver.size();
  const MPI_Comm communicator = solver.communicator();
  requireReplicatedValue(
      pathFingerprint(path), communicator,
      "Distributed AMR restart path differs across ranks.");

  RestartHeader2D header;
  std::vector<unsigned char> topologyBytes;
  std::vector<unsigned char> historyBytes;
  std::vector<unsigned char> localValueBytes;
  std::vector<std::uint64_t> localGlobalIndices;

#if DGSEM_USE_MPI
  MpiFile file(communicator, path, MPI_MODE_RDONLY);
  setDefaultView(file.get());
  const std::vector<unsigned char> packedHeader =
      collectiveReadAt(file.get(), 0, kHeaderBytes, path);
  header = parseHeader(packedHeader, path);
  if (header.numVariables != static_cast<std::uint32_t>(
                                 solver.spatialOperator().numVariables()) ||
      header.numNodes != static_cast<std::uint32_t>(
                             solver.spatialOperator()
                                 .numNodesPerElement())) {
    throw restartError(
        path, "equation/reference shape is incompatible with this solver.");
  }
  MPI_Offset actualFileBytes = 0;
  checkMpiError(MPI_File_get_size(file.get(), &actualFileBytes),
                "MPI_File_get_size distributed restart");
  if (actualFileBytes != mpiOffset(header.fileBytes, path)) {
    throw restartError(path, "is truncated or contains trailing data.");
  }

  const auto topologyRange =
      uniformRange(header.numLeaves, rank, size);
  const std::uint64_t localTopologyOffset = checkedAdd(
      header.topologyOffset,
      checkedMultiply(topologyRange.first, kLeafRecordBytes, path), path);
  const std::vector<unsigned char> localTopology =
      collectiveReadAt(
          file.get(), localTopologyOffset,
          checkedMultiply(topologyRange.second, kLeafRecordBytes, path),
          path);
  topologyBytes = gatherDistributedSection(
      localTopology, header.numLeaves, kLeafRecordBytes, size, path,
      communicator);

  const auto historyRange =
      uniformRange(header.numHistory, rank, size);
  const std::uint64_t localHistoryOffset = checkedAdd(
      header.historyOffset,
      checkedMultiply(historyRange.first, kHistoryRecordBytes, path), path);
  const std::vector<unsigned char> localHistory =
      collectiveReadAt(
          file.get(), localHistoryOffset,
          checkedMultiply(historyRange.second, kHistoryRecordBytes, path),
          path);
  historyBytes = gatherDistributedSection(
      localHistory, header.numHistory, kHistoryRecordBytes, size, path,
      communicator);
#else
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw restartError(path, "could not be opened for reading.");
  }
  header =
      parseHeader(readSerialSection(input, 0, kHeaderBytes, path), path);
  if (header.numVariables != static_cast<std::uint32_t>(
                                 solver.spatialOperator().numVariables()) ||
      header.numNodes != static_cast<std::uint32_t>(
                             solver.spatialOperator()
                                 .numNodesPerElement())) {
    throw restartError(
        path, "equation/reference shape is incompatible with this solver.");
  }
  input.seekg(0, std::ios::end);
  if (!input ||
      static_cast<std::uint64_t>(input.tellg()) != header.fileBytes) {
    throw restartError(path, "is truncated or contains trailing data.");
  }
  topologyBytes = readSerialSection(
      input, header.topologyOffset,
      checkedMultiply(header.numLeaves, kLeafRecordBytes, path), path);
  historyBytes = readSerialSection(
      input, header.historyOffset,
      checkedMultiply(header.numHistory, kHistoryRecordBytes, path), path);
#endif

  std::vector<CellId2D> leaves;
  std::vector<int> storedOwners;
  leaves.reserve(checkedSize(header.numLeaves, path, "leaf count"));
  storedOwners.reserve(leaves.capacity());
  for (std::uint64_t record = 0; record < header.numLeaves; ++record) {
    CellId2D cell = CellId2D::root(0);
    int owner = -1;
    parseLeafRecord(
        topologyBytes,
        checkedSize(checkedMultiply(record, kLeafRecordBytes, path), path,
                    "topology record offset"),
        header, path, cell, owner);
    if (!leaves.empty() && !(leaves.back() < cell)) {
      throw restartError(
          path, "leaf CellId2D records are not unique/ordered.");
    }
    leaves.push_back(cell);
    storedOwners.push_back(owner);
  }

  header.metadata.coarseningDelayHistory =
      parseHistory(historyBytes, header, path);
  validateMetadata(header.metadata, leaves);

  std::vector<int> targetOwners;
  if (header.writerRanks == static_cast<std::uint32_t>(size)) {
    targetOwners = storedOwners;
  } else {
    targetOwners = makeUniformMortonLeafOwners2D(
        static_cast<int>(header.numLeaves), size);
  }
  localGlobalIndices = ownedGlobalIndices(targetOwners, rank);

#if DGSEM_USE_MPI
  localValueBytes = collectiveReadIndexed(
      file.get(), header.valuesOffset, localGlobalIndices,
      valueBytesPerLeaf(header, path), path);
  file.close();
#else
  localValueBytes = readSerialSection(
      input, header.valuesOffset,
      checkedMultiply(header.numLeaves, valueBytesPerLeaf(header, path),
                      path),
      path);
  localGlobalIndices.resize(checkedSize(header.numLeaves, path,
                                        "serial leaf count"));
  for (std::size_t index = 0; index < localGlobalIndices.size(); ++index) {
    localGlobalIndices[index] = static_cast<std::uint64_t>(index);
  }
#endif

  std::uint64_t localLeafFingerprintXor = 0;
  Field2D localSolution;
  bool locallyValid = true;
  std::string localError;
  try {
    localSolution = unpackLocalSolution(
        localValueBytes, localGlobalIndices, leaves, storedOwners, rank,
        header, path, localLeafFingerprintXor);
  } catch (const std::exception& error) {
    locallyValid = false;
    localError = error.what();
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw restartError(
        path, localError.empty()
                  ? "another rank found an invalid solution shard."
                  : localError);
  }
  const std::uint64_t leafFingerprintXor =
      globalXor(localLeafFingerprintXor, communicator);
  if (payloadFingerprint(header, header.metadata, leafFingerprintXor) !=
      header.payloadFingerprint) {
    throw restartError(path,
                       "payload fingerprint does not match its data.");
  }

  DistributedAdaptiveAMRState2D state = solver.createRestartState(
      static_cast<std::size_t>(header.numRoots), leaves,
      std::move(targetOwners), std::move(localSolution),
      header.meshRevision);
  if (geometryFingerprint(state) != header.geometryFingerprint) {
    throw restartError(
        path, "root mesh or reference-element geometry does not match.");
  }
  return LoadedDistributedAMRRestart2D(
      std::move(state), std::move(header.metadata));
}

}  // namespace dgsem
