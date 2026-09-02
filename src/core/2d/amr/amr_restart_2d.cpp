#include "dgsem/core/2d/amr/amr_restart_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace dgsem {
namespace {

constexpr std::array<unsigned char, 8> kMagic = {
    {'D', 'G', 'A', 'M', 'R', '2', 'D', 0}};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kHeaderSize = 84;
constexpr std::uint64_t kLeafRecordSize = 13;

static_assert(sizeof(double) == sizeof(std::uint64_t),
              "AMR restart requires 64-bit doubles.");
static_assert(std::numeric_limits<double>::is_iec559,
              "AMR restart requires IEEE-754 doubles.");

std::runtime_error restartError(const std::filesystem::path& path,
                                const std::string& message) {
  return std::runtime_error("AMR restart file '" + path.string() +
                            "': " + message);
}

void writeBytes(std::ostream& output, const unsigned char* data,
                std::size_t size, const std::filesystem::path& path) {
  output.write(reinterpret_cast<const char*>(data),
               static_cast<std::streamsize>(size));
  if (!output) {
    throw restartError(path, "failed while writing data.");
  }
}

void readBytes(std::istream& input, unsigned char* data, std::size_t size,
               const std::filesystem::path& path) {
  input.read(reinterpret_cast<char*>(data),
             static_cast<std::streamsize>(size));
  if (!input) {
    throw restartError(path, "is truncated or unreadable.");
  }
}

template <typename UInt>
void writeUnsigned(std::ostream& output, UInt value,
                   const std::filesystem::path& path) {
  static_assert(std::is_unsigned<UInt>::value,
                "writeUnsigned requires an unsigned integer.");
  static_assert(sizeof(UInt) <= sizeof(std::uint64_t),
                "AMR restart only supports integers up to 64 bits.");
  std::array<unsigned char, sizeof(UInt)> bytes{};
  std::uint64_t remaining = static_cast<std::uint64_t>(value);
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    bytes[index] = static_cast<unsigned char>(remaining & 0xffULL);
    remaining >>= 8;
  }
  writeBytes(output, bytes.data(), bytes.size(), path);
}

template <typename UInt>
UInt readUnsigned(std::istream& input,
                  const std::filesystem::path& path) {
  static_assert(std::is_unsigned<UInt>::value,
                "readUnsigned requires an unsigned integer.");
  static_assert(sizeof(UInt) <= sizeof(std::uint64_t),
                "AMR restart only supports integers up to 64 bits.");
  std::array<unsigned char, sizeof(UInt)> bytes{};
  readBytes(input, bytes.data(), bytes.size(), path);
  std::uint64_t value = 0;
  for (std::size_t index = bytes.size(); index-- > 0;) {
    value = (value << 8) | bytes[index];
  }
  return static_cast<UInt>(value);
}

void writeDouble(std::ostream& output, double value,
                 const std::filesystem::path& path) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  writeUnsigned(output, bits, path);
}

double readDouble(std::istream& input,
                  const std::filesystem::path& path) {
  const std::uint64_t bits = readUnsigned<std::uint64_t>(input, path);
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void hashByte(std::uint64_t& hash, unsigned char value) noexcept {
  hash ^= static_cast<std::uint64_t>(value);
  hash *= kFnvPrime;
}

template <typename UInt>
void hashUnsigned(std::uint64_t& hash, UInt value) noexcept {
  static_assert(std::is_unsigned<UInt>::value,
                "hashUnsigned requires an unsigned integer.");
  static_assert(sizeof(UInt) <= sizeof(std::uint64_t),
                "AMR restart only supports integers up to 64 bits.");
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

std::uint64_t geometryFingerprint(
    const AdaptiveAMRState2D& state) noexcept {
  std::uint64_t hash = kFnvOffset;
  const AdaptiveLeafLayout2D& layout = state.solution().layout();
  const ElementGeometryCache2D& geometry = state.geometry().elements();
  hashUnsigned(hash, static_cast<std::uint64_t>(layout.numRoots()));
  hashUnsigned(hash,
               static_cast<std::uint64_t>(state.solution().numNodesPerElement()));
  hashUnsigned(hash, static_cast<std::uint64_t>(layout.numElements()));
  for (int element = 0; element < layout.numElements(); ++element) {
    const CellId2D& cell = layout.cell(element);
    hashUnsigned(hash, cell.rootId());
    hashUnsigned(hash, cell.mortonPath());
    hashByte(hash, static_cast<unsigned char>(cell.level()));
    for (int node = 0; node < geometry.x.rows(); ++node) {
      hashDouble(hash, geometry.x(node, element));
      hashDouble(hash, geometry.y(node, element));
    }
  }
  return hash;
}

std::uint64_t dataFingerprint(
    const AdaptiveAMRState2D& state,
    const AMRRestartMetadata2D& metadata) noexcept {
  std::uint64_t hash = kFnvOffset;
  const AdaptiveField2D& solution = state.solution();
  hashDouble(hash, metadata.time);
  hashDouble(hash, metadata.stepSize);
  hashUnsigned(hash,
               static_cast<std::uint64_t>(metadata.acceptedSteps));
  hashUnsigned(hash, state.meshRevision());
  hashUnsigned(hash, static_cast<std::uint64_t>(state.forest().numRoots()));
  hashUnsigned(hash, static_cast<std::uint32_t>(solution.numVars()));
  hashUnsigned(hash,
               static_cast<std::uint32_t>(solution.numNodesPerElement()));
  hashUnsigned(hash, static_cast<std::uint64_t>(state.forest().numLeaves()));
  for (const CellId2D& leaf : solution.layout().leafCells()) {
    hashUnsigned(hash, leaf.rootId());
    hashUnsigned(hash, leaf.mortonPath());
    hashByte(hash, static_cast<unsigned char>(leaf.level()));
  }
  for (int variable = 0; variable < solution.numVars(); ++variable) {
    for (int element = 0; element < solution.numElements(); ++element) {
      for (int node = 0; node < solution.numNodesPerElement(); ++node) {
        hashDouble(hash, solution.var(variable)(node, element));
      }
    }
  }
  return hash;
}

std::uint64_t checkedMultiply(std::uint64_t lhs, std::uint64_t rhs,
                              const std::filesystem::path& path) {
  if (lhs != 0 && rhs > std::numeric_limits<std::uint64_t>::max() / lhs) {
    throw restartError(path, "declared data size overflows the file format.");
  }
  return lhs * rhs;
}

std::uint64_t checkedAdd(std::uint64_t lhs, std::uint64_t rhs,
                         const std::filesystem::path& path) {
  if (rhs > std::numeric_limits<std::uint64_t>::max() - lhs) {
    throw restartError(path, "declared data size overflows the file format.");
  }
  return lhs + rhs;
}

void validateFileSize(std::istream& input, std::uint64_t numVars,
                      std::uint64_t numNodes, std::uint64_t numLeaves,
                      const std::filesystem::path& path) {
  const std::uint64_t leafBytes =
      checkedMultiply(numLeaves, kLeafRecordSize, path);
  const std::uint64_t valuesPerVariable =
      checkedMultiply(numNodes, numLeaves, path);
  const std::uint64_t valueCount =
      checkedMultiply(numVars, valuesPerVariable, path);
  const std::uint64_t valueBytes = checkedMultiply(valueCount, 8, path);
  const std::uint64_t expectedSize = checkedAdd(
      checkedAdd(kHeaderSize, leafBytes, path), valueBytes, path);

  const std::streampos currentPosition = input.tellg();
  input.seekg(0, std::ios::end);
  const std::streampos endPosition = input.tellg();
  if (currentPosition == std::streampos(-1) ||
      endPosition == std::streampos(-1)) {
    throw restartError(path, "could not determine its data length.");
  }
  const std::streamoff actualSize =
      static_cast<std::streamoff>(endPosition);
  if (actualSize < 0 ||
      static_cast<std::uint64_t>(actualSize) != expectedSize) {
    throw restartError(path,
                       "data length is inconsistent with its header.");
  }
  input.seekg(currentPosition);
  if (!input) {
    throw restartError(path, "could not seek to its restart payload.");
  }
}

void validateMetadata(const AMRRestartMetadata2D& metadata) {
  if (!std::isfinite(metadata.time)) {
    throw std::invalid_argument(
        "AMR restart time must be finite.");
  }
  if (!std::isfinite(metadata.stepSize) || metadata.stepSize < 0.0) {
    throw std::invalid_argument(
        "AMR restart step size must be finite and nonnegative.");
  }
  if (metadata.acceptedSteps >
      static_cast<std::size_t>(
          std::numeric_limits<std::uint64_t>::max())) {
    throw std::overflow_error(
        "AMR restart accepted-step count exceeds the file format.");
  }
}

void validateStateForWriting(const AdaptiveAMRState2D& state) {
  state.forest().validate();
  state.solution().validateForest(state.forest());
  state.geometry().validateForest(state.forest());
  if (state.connectivity().numCoveredLeafFaces() !=
      4 * state.forest().numLeaves()) {
    throw std::invalid_argument(
        "AMR restart requires connectivity covering every leaf face.");
  }
  for (int variable = 0; variable < state.solution().numVars(); ++variable) {
    if (!state.solution().var(variable).allFinite()) {
      throw std::invalid_argument(
          "AMR restart cannot write non-finite solution values.");
    }
  }
}

QuadForest2D reconstructForest(
    std::size_t numRoots, const std::vector<CellId2D>& desiredLeaves,
    const std::filesystem::path& path) {
  QuadForest2D forest(numRoots);
  std::set<CellId2D> ancestors;
  int maximumLevel = 0;
  for (const CellId2D& leaf : desiredLeaves) {
    maximumLevel = std::max(maximumLevel, leaf.level());
    std::optional<CellId2D> ancestor = leaf.parent();
    while (ancestor.has_value()) {
      ancestors.insert(ancestor.value());
      ancestor = ancestor->parent();
    }
  }

  for (int level = 0; level < maximumLevel; ++level) {
    std::vector<CellId2D> toRefine;
    for (const CellId2D& leaf : forest.leafCells()) {
      if (leaf.level() == level && ancestors.count(leaf) != 0) {
        toRefine.push_back(leaf);
      }
    }
    if (!toRefine.empty()) {
      forest.refineUnbalanced(toRefine, CellId2D::kMaxLevel);
    }
  }

  if (forest.leafCells() != desiredLeaves) {
    throw restartError(
        path, "leaf CellId2D entries do not form a complete quadtree partition.");
  }
  return forest;
}

void replaceFile(const std::filesystem::path& temporaryPath,
                 const std::filesystem::path& finalPath) {
  std::error_code error;
  std::filesystem::rename(temporaryPath, finalPath, error);
  if (error) {
    std::error_code removeError;
    std::filesystem::remove(temporaryPath, removeError);
    throw restartError(finalPath,
                       "could not atomically publish the temporary file.");
  }
}

}  // namespace

void writeAMRRestart2D(const std::filesystem::path& path,
                       const AdaptiveAMRState2D& state,
                       const AMRRestartMetadata2D& metadata) {
  if (path.empty()) {
    throw std::invalid_argument("AMR restart output path must not be empty.");
  }
  validateMetadata(metadata);
  validateStateForWriting(state);

  const AdaptiveField2D& solution = state.solution();
  const AdaptiveLeafLayout2D& layout = solution.layout();
  const std::filesystem::path temporaryPath = path.string() + ".tmp";
  std::error_code cleanupError;
  std::filesystem::remove(temporaryPath, cleanupError);

  try {
    std::ofstream output(temporaryPath,
                         std::ios::binary | std::ios::trunc);
    if (!output) {
      throw restartError(path, "could not open the temporary output file.");
    }

    writeBytes(output, kMagic.data(), kMagic.size(), path);
    writeUnsigned(output, kFormatVersion, path);
    writeDouble(output, metadata.time, path);
    writeDouble(output, metadata.stepSize, path);
    writeUnsigned(output,
                  static_cast<std::uint64_t>(metadata.acceptedSteps), path);
    writeUnsigned(output, state.meshRevision(), path);
    writeUnsigned(output,
                  static_cast<std::uint64_t>(state.forest().numRoots()), path);
    writeUnsigned(output, static_cast<std::uint32_t>(solution.numVars()), path);
    writeUnsigned(output,
                  static_cast<std::uint32_t>(solution.numNodesPerElement()),
                  path);
    writeUnsigned(output,
                  static_cast<std::uint64_t>(state.forest().numLeaves()), path);
    writeUnsigned(output, geometryFingerprint(state), path);
    writeUnsigned(output, dataFingerprint(state, metadata), path);

    for (const CellId2D& leaf : layout.leafCells()) {
      writeUnsigned(output, leaf.rootId(), path);
      writeUnsigned(output, leaf.mortonPath(), path);
      writeUnsigned(output, static_cast<std::uint8_t>(leaf.level()), path);
    }
    for (int variable = 0; variable < solution.numVars(); ++variable) {
      for (int element = 0; element < solution.numElements(); ++element) {
        for (int node = 0; node < solution.numNodesPerElement(); ++node) {
          writeDouble(output, solution.var(variable)(node, element), path);
        }
      }
    }

    output.flush();
    if (!output) {
      throw restartError(path, "failed while flushing data.");
    }
    output.close();
    if (!output) {
      throw restartError(path, "failed while closing data.");
    }
    replaceFile(temporaryPath, path);
  } catch (...) {
    std::filesystem::remove(temporaryPath, cleanupError);
    throw;
  }
}

LoadedAMRRestart2D loadAMRRestart2D(
    const std::filesystem::path& path,
    const AMRTransaction2D& transaction, int expectedNumVars) {
  if (path.empty()) {
    throw std::invalid_argument("AMR restart input path must not be empty.");
  }
  if (expectedNumVars < 1) {
    throw std::invalid_argument(
        "AMR restart expected variable count must be positive.");
  }

  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw restartError(path, "could not be opened for reading.");
  }

  std::array<unsigned char, kMagic.size()> magic{};
  readBytes(input, magic.data(), magic.size(), path);
  if (magic != kMagic) {
    throw restartError(path, "has an invalid magic signature.");
  }
  const std::uint32_t version =
      readUnsigned<std::uint32_t>(input, path);
  if (version != kFormatVersion) {
    throw restartError(path, "uses an unsupported format version.");
  }

  AMRRestartMetadata2D metadata;
  metadata.time = readDouble(input, path);
  metadata.stepSize = readDouble(input, path);
  const std::uint64_t acceptedSteps =
      readUnsigned<std::uint64_t>(input, path);
  if (acceptedSteps >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw restartError(path, "accepted-step count exceeds this platform.");
  }
  metadata.acceptedSteps = static_cast<std::size_t>(acceptedSteps);
  validateMetadata(metadata);

  const std::uint64_t meshRevision =
      readUnsigned<std::uint64_t>(input, path);
  const std::uint64_t numRoots =
      readUnsigned<std::uint64_t>(input, path);
  const std::uint32_t numVars =
      readUnsigned<std::uint32_t>(input, path);
  const std::uint32_t numNodes =
      readUnsigned<std::uint32_t>(input, path);
  const std::uint64_t numLeaves =
      readUnsigned<std::uint64_t>(input, path);
  const std::uint64_t storedGeometryFingerprint =
      readUnsigned<std::uint64_t>(input, path);
  const std::uint64_t storedDataFingerprint =
      readUnsigned<std::uint64_t>(input, path);

  if (numRoots == 0 ||
      numRoots > static_cast<std::uint64_t>(CellId2D::kInvalidRootId) ||
      numRoots >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
    throw restartError(path, "root-cell count is outside the valid range.");
  }
  if (numVars != static_cast<std::uint32_t>(expectedNumVars)) {
    throw restartError(path, "conservative variable count does not match.");
  }
  if (numNodes == 0 ||
      numNodes > static_cast<std::uint32_t>(
                     std::numeric_limits<int>::max())) {
    throw restartError(path, "nodal count is outside the valid range.");
  }
  if (numLeaves == 0 ||
      numLeaves > static_cast<std::uint64_t>(
                      std::numeric_limits<int>::max()) ||
      numLeaves > static_cast<std::uint64_t>(
                      std::numeric_limits<std::size_t>::max())) {
    throw restartError(path, "leaf-cell count is outside the valid range.");
  }
  validateFileSize(input, numVars, numNodes, numLeaves, path);

  std::vector<CellId2D> leaves;
  leaves.reserve(static_cast<std::size_t>(numLeaves));
  for (std::uint64_t index = 0; index < numLeaves; ++index) {
    const CellId2D::RootId rootId =
        readUnsigned<CellId2D::RootId>(input, path);
    const CellId2D::MortonPath mortonPath =
        readUnsigned<CellId2D::MortonPath>(input, path);
    const int level = static_cast<int>(
        readUnsigned<std::uint8_t>(input, path));
    if (static_cast<std::uint64_t>(rootId) >= numRoots) {
      throw restartError(path, "leaf cell references an invalid root ID.");
    }
    try {
      leaves.emplace_back(rootId, mortonPath, level);
    } catch (const std::exception& error) {
      throw restartError(path, std::string("contains an invalid CellId2D: ") +
                                   error.what());
    }
    if (leaves.size() > 1 &&
        !(leaves[leaves.size() - 2] < leaves.back())) {
      throw restartError(
          path, "leaf CellId2D entries are duplicated or out of order.");
    }
  }

  QuadForest2D forest = reconstructForest(
      static_cast<std::size_t>(numRoots), leaves, path);
  AdaptiveField2D solution(static_cast<int>(numVars),
                           static_cast<int>(numNodes), forest);
  for (int variable = 0; variable < solution.numVars(); ++variable) {
    for (int element = 0; element < solution.numElements(); ++element) {
      for (int node = 0; node < solution.numNodesPerElement(); ++node) {
        const double value = readDouble(input, path);
        if (!std::isfinite(value)) {
          throw restartError(path,
                             "contains a non-finite solution value.");
        }
        solution.var(variable)(node, element) = value;
      }
    }
  }

  char trailing = 0;
  if (input.read(&trailing, 1)) {
    throw restartError(path, "contains unexpected trailing data.");
  }
  if (!input.eof()) {
    throw restartError(path, "failed while checking the end of file.");
  }

  AdaptiveAMRState2D state = transaction.createInitialState(
      std::move(forest), std::move(solution), meshRevision);
  if (geometryFingerprint(state) != storedGeometryFingerprint) {
    throw restartError(
        path, "root mesh or reference-element geometry does not match.");
  }
  if (dataFingerprint(state, metadata) != storedDataFingerprint) {
    throw restartError(path,
                       "data fingerprint does not match its payload.");
  }
  return LoadedAMRRestart2D(std::move(state), metadata);
}

}  // namespace dgsem
