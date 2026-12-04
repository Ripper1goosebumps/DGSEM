#include "dgsem/io/3d/mpi_vtu_output_3d.hpp"
#include "dgsem/io/3d/distributed_adaptive_vtu_output_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef DGSEM_USE_ZLIB
#define DGSEM_USE_ZLIB 0
#endif

#if DGSEM_USE_ZLIB
#include <zlib.h>
#endif

namespace dgsem {
namespace {

#if DGSEM_USE_MPI
void checkMpi(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}
#endif

void communicatorRankAndSize(MPI_Comm communicator, int& rank, int& size) {
#if DGSEM_USE_MPI
  checkMpi(MPI_Comm_rank(communicator, &rank), "MPI_Comm_rank 3D VTU output");
  checkMpi(MPI_Comm_size(communicator, &size), "MPI_Comm_size 3D VTU output");
#else
  (void)communicator;
  rank = 0;
  size = 1;
#endif
}

bool allRanksTrue(bool localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const int local = localValue ? 1 : 0;
  int global = 0;
  checkMpi(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, communicator),
           "MPI_Allreduce 3D VTU output status");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

void broadcastRootStatus(bool rootSuccess, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int success = rootSuccess ? 1 : 0;
  checkMpi(MPI_Bcast(&success, 1, MPI_INT, 0, communicator),
           "MPI_Bcast 3D PVTU output status");
  if (success == 0) {
    throw std::runtime_error(
        "Root rank failed while publishing 3D PVTU output.");
  }
#else
  (void)communicator;
  if (!rootSuccess) {
    throw std::runtime_error("Failed while publishing 3D PVTU output.");
  }
#endif
}

void replaceOutputFile(const std::filesystem::path& temporaryPath,
                       const std::filesystem::path& finalPath) {
  std::error_code error;
  std::filesystem::rename(temporaryPath, finalPath, error);
  if (error) {
    std::error_code ignored;
    std::filesystem::remove(temporaryPath, ignored);
    throw std::runtime_error("Could not publish VTK output file: " +
                             finalPath.string());
  }
}

std::string xmlEscape(const std::string& value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (const char character : value) {
    switch (character) {
    case '&':
      escaped += "&amp;";
      break;
    case '<':
      escaped += "&lt;";
      break;
    case '>':
      escaped += "&gt;";
      break;
    case '\"':
      escaped += "&quot;";
      break;
    case '\'':
      escaped += "&apos;";
      break;
    default:
      escaped += character;
      break;
    }
  }
  return escaped;
}

std::uint64_t checkedProduct(std::uint64_t first, std::uint64_t second,
                             const char* description) {
  if (second != 0 &&
      first > std::numeric_limits<std::uint64_t>::max() / second) {
    throw std::overflow_error(description);
  }
  return first * second;
}

struct Selection {
  std::vector<int> indices;
  std::vector<std::string> names;
};

Selection selectVariables(const std::vector<std::string>& variableNames,
                          const VtuOutputOptions3D& options) {
  Selection selection;
  if (options.selectedVariables.empty()) {
    selection.names = variableNames;
    selection.indices.resize(variableNames.size());
    for (std::size_t index = 0; index < variableNames.size(); ++index) {
      selection.indices[index] = static_cast<int>(index);
    }
    return selection;
  }
  std::unordered_map<std::string, int> lookup;
  for (std::size_t index = 0; index < variableNames.size(); ++index) {
    lookup.emplace(variableNames[index], static_cast<int>(index));
  }
  std::unordered_set<std::string> used;
  for (const auto& name : options.selectedVariables) {
    const auto iterator = lookup.find(name);
    if (iterator == lookup.end() || !used.insert(name).second) {
      throw std::invalid_argument(
          "3D VTU selected variable is unknown or duplicated: " + name);
    }
    selection.names.push_back(name);
    selection.indices.push_back(iterator->second);
  }
  return selection;
}

void validateOutput(const std::filesystem::path& outputDirectory,
                    const std::string& baseName,
                    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
                    const StaticLocalMesh3D& localMesh, const Field3D& field,
                    const std::vector<std::string>& variableNames,
                    double timeValue, const VtuOutputOptions3D& options,
                    int rank, int size) {
  if (outputDirectory.empty() || baseName.empty() ||
      std::filesystem::path(baseName).filename().string() != baseName ||
      baseName == "." || baseName == "..") {
    throw std::invalid_argument(
        "3D VTU output requires a directory and a filename-only base name.");
  }
  if (!std::isfinite(timeValue) || localMesh.partition().rank() != rank ||
      localMesh.partition().size() != size || !localMesh.hasMesh() ||
      localMesh.meshPtr().get() != &mesh) {
    throw std::invalid_argument(
        "3D VTU output mesh, partition, or time metadata is inconsistent.");
  }
  if (reference.numNodes1D() < 2 ||
      mesh.numNodesPerElement() != reference.numNodes() ||
      mesh.numFaceNodes() != reference.numFaceNodes() ||
      mesh.numElements() != localMesh.numLocalElements() ||
      field.numElements() != mesh.numElements() ||
      field.numNodesPerElement() != mesh.numNodesPerElement() ||
      field.numVars() != static_cast<int>(variableNames.size()) ||
      options.subcellsPerDirection < 0 || options.subcellsPerDirection > 64) {
    throw std::invalid_argument("3D VTU output field/options shape mismatch.");
  }
  if (options.compression != VtuCompression3D::kNone &&
      options.format != VtuDataFormat3D::kAppendedRaw) {
    throw std::invalid_argument(
        "3D VTU compression requires appended-raw output.");
  }
  if (options.compression == VtuCompression3D::kZlib &&
      !vtuZlibCompressionAvailable3D()) {
    throw std::invalid_argument(
        "This DGSEM build does not provide zlib VTU compression.");
  }
  std::unordered_set<std::string> names;
  for (const std::string& name : variableNames) {
    if (name.empty() || !names.insert(name).second) {
      throw std::invalid_argument(
          "3D VTU output variable names must be non-empty and unique.");
    }
  }
  (void)selectVariables(variableNames, options);
  for (int variable = 0; variable < field.numVars(); ++variable) {
    if (!field.var(variable).allFinite()) {
      throw std::invalid_argument(
          "3D VTU output requires finite field values.");
    }
  }
  if (!mesh.x().allFinite() || !mesh.y().allFinite() || !mesh.z().allFinite()) {
    throw std::invalid_argument(
        "3D VTU output requires finite point coordinates.");
  }
}

struct Sampling {
  int points1D = 0;
  int subcells1D = 0;
  Eigen::MatrixXd interpolation;
};

Sampling buildSampling(const OrthonormalLegendre3D& reference,
                       int requestedSubcells) {
  Sampling sampling;
  const int sourceNodes = reference.numNodes1D();
  sampling.subcells1D =
      requestedSubcells == 0 ? reference.degree() : requestedSubcells;
  sampling.points1D = sampling.subcells1D + 1;
  sampling.interpolation = Eigen::MatrixXd::Zero(
      sampling.points1D * sampling.points1D * sampling.points1D,
      reference.numNodes());

  Eigen::MatrixXd line(sampling.points1D, sourceNodes);
  if (requestedSubcells == 0) {
    line.setIdentity();
  } else {
    Eigen::VectorXd barycentric(sourceNodes);
    for (int i = 0; i < sourceNodes; ++i) {
      double product = 1.0;
      for (int j = 0; j < sourceNodes; ++j) {
        if (i != j) {
          product *= reference.nodes1D()(i) - reference.nodes1D()(j);
        }
      }
      barycentric(i) = 1.0 / product;
    }
    for (int output = 0; output < sampling.points1D; ++output) {
      const double coordinate = -1.0 + 2.0 * output / sampling.subcells1D;
      int exact = -1;
      for (int source = 0; source < sourceNodes; ++source) {
        if (std::abs(coordinate - reference.nodes1D()(source)) <=
            16.0 * std::numeric_limits<double>::epsilon()) {
          exact = source;
          break;
        }
      }
      if (exact >= 0) {
        line.row(output).setZero();
        line(output, exact) = 1.0;
      } else {
        double denominator = 0.0;
        for (int source = 0; source < sourceNodes; ++source) {
          line(output, source) =
              barycentric(source) / (coordinate - reference.nodes1D()(source));
          denominator += line(output, source);
        }
        line.row(output) /= denominator;
      }
    }
  }

  for (int k = 0; k < sampling.points1D; ++k) {
    for (int j = 0; j < sampling.points1D; ++j) {
      for (int i = 0; i < sampling.points1D; ++i) {
        const int output = i + sampling.points1D * (j + sampling.points1D * k);
        for (int sk = 0; sk < sourceNodes; ++sk) {
          for (int sj = 0; sj < sourceNodes; ++sj) {
            for (int si = 0; si < sourceNodes; ++si) {
              const int source = reference.volumeNodeIndex(si, sj, sk);
              sampling.interpolation(output, source) =
                  line(i, si) * line(j, sj) * line(k, sk);
            }
          }
        }
      }
    }
  }
  return sampling;
}

template <typename T>
void appendNative(std::vector<unsigned char>& bytes, T value) {
  static_assert(std::is_trivially_copyable<T>::value,
                "VTK binary values must be trivially copyable.");
  const auto* begin = reinterpret_cast<const unsigned char*>(&value);
  bytes.insert(bytes.end(), begin, begin + sizeof(T));
}

std::vector<unsigned char>
floatingArray(const Eigen::MatrixXd& source, const Sampling& sampling,
              int numElements, int components = 1,
              const Eigen::MatrixXd* second = nullptr,
              const Eigen::MatrixXd* third = nullptr) {
  std::vector<unsigned char> bytes;
  const std::size_t pointsPerElement =
      static_cast<std::size_t>(sampling.interpolation.rows());
  bytes.reserve(pointsPerElement * numElements * components * sizeof(double));
  for (int element = 0; element < numElements; ++element) {
    const Eigen::VectorXd firstValues =
        sampling.interpolation * source.col(element);
    Eigen::VectorXd secondValues;
    Eigen::VectorXd thirdValues;
    if (components == 3) {
      secondValues = sampling.interpolation * second->col(element);
      thirdValues = sampling.interpolation * third->col(element);
    }
    for (int point = 0; point < firstValues.size(); ++point) {
      appendNative(bytes, firstValues(point));
      if (components == 3) {
        appendNative(bytes, secondValues(point));
        appendNative(bytes, thirdValues(point));
      }
    }
  }
  return bytes;
}

template <typename Value>
std::vector<unsigned char> repeatedInt64(int numElements,
                                         std::uint64_t cellsPerElement,
                                         const Value& value) {
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(numElements) * cellsPerElement *
                sizeof(std::int64_t));
  for (int element = 0; element < numElements; ++element) {
    for (std::uint64_t cell = 0; cell < cellsPerElement; ++cell) {
      appendNative(bytes, static_cast<std::int64_t>(value(element)));
    }
  }
  return bytes;
}

template <typename Value>
std::vector<unsigned char> repeatedInt32(int numElements,
                                         std::uint64_t cellsPerElement,
                                         const Value& value) {
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(numElements) * cellsPerElement *
                sizeof(std::int32_t));
  for (int element = 0; element < numElements; ++element) {
    for (std::uint64_t cell = 0; cell < cellsPerElement; ++cell) {
      appendNative(bytes, static_cast<std::int32_t>(value(element)));
    }
  }
  return bytes;
}

std::vector<unsigned char> connectivity(const Sampling& sampling,
                                        int numElements) {
  const std::int64_t pointsPerElement = sampling.interpolation.rows();
  std::vector<unsigned char> bytes;
  const std::size_t numCells = static_cast<std::size_t>(numElements) *
                               sampling.subcells1D * sampling.subcells1D *
                               sampling.subcells1D;
  bytes.reserve(numCells * 8 * sizeof(std::int64_t));
  const auto node = [&sampling](int i, int j, int k) {
    return i + sampling.points1D * (j + sampling.points1D * k);
  };
  for (int element = 0; element < numElements; ++element) {
    const std::int64_t base = pointsPerElement * element;
    for (int k = 0; k < sampling.subcells1D; ++k) {
      for (int j = 0; j < sampling.subcells1D; ++j) {
        for (int i = 0; i < sampling.subcells1D; ++i) {
          const std::array<std::int64_t, 8> nodes{
              {base + node(i, j, k), base + node(i + 1, j, k),
               base + node(i + 1, j + 1, k), base + node(i, j + 1, k),
               base + node(i, j, k + 1), base + node(i + 1, j, k + 1),
               base + node(i + 1, j + 1, k + 1), base + node(i, j + 1, k + 1)}};
          for (const auto value : nodes) {
            appendNative(bytes, value);
          }
        }
      }
    }
  }
  return bytes;
}

std::vector<unsigned char> offsets(std::uint64_t numCells) {
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(numCells) * sizeof(std::int64_t));
  for (std::uint64_t cell = 0; cell < numCells; ++cell) {
    appendNative(bytes, static_cast<std::int64_t>(8 * (cell + 1)));
  }
  return bytes;
}

std::vector<unsigned char> cellTypes(std::uint64_t numCells) {
  return std::vector<unsigned char>(static_cast<std::size_t>(numCells), 12);
}

struct AppendedBlock {
  std::string xmlType;
  std::string name;
  int components = 1;
  std::vector<unsigned char> encoded;
  std::uint64_t offset = 0;
};

std::vector<unsigned char> encodeBlock(const std::vector<unsigned char>& raw,
                                       VtuCompression3D compression) {
  std::vector<unsigned char> encoded;
  if (compression == VtuCompression3D::kNone) {
    appendNative(encoded, static_cast<std::uint64_t>(raw.size()));
    encoded.insert(encoded.end(), raw.begin(), raw.end());
    return encoded;
  }
#if DGSEM_USE_ZLIB
  constexpr std::uint64_t blockSize = 32768;
  const std::uint64_t numBlocks = (raw.size() + blockSize - 1) / blockSize;
  const std::uint64_t lastBlockSize =
      raw.empty() ? 0 : raw.size() - blockSize * (numBlocks - 1);
  std::vector<std::vector<unsigned char>> compressed(
      static_cast<std::size_t>(numBlocks));
  for (std::uint64_t block = 0; block < numBlocks; ++block) {
    const std::uint64_t inputSize =
        block + 1 == numBlocks ? lastBlockSize : blockSize;
    uLongf outputSize = compressBound(static_cast<uLong>(inputSize));
    compressed[static_cast<std::size_t>(block)].resize(outputSize);
    const int status =
        compress2(compressed[static_cast<std::size_t>(block)].data(),
                  &outputSize, raw.data() + block * blockSize,
                  static_cast<uLong>(inputSize), Z_DEFAULT_COMPRESSION);
    if (status != Z_OK) {
      throw std::runtime_error("zlib failed while compressing VTU data.");
    }
    compressed[static_cast<std::size_t>(block)].resize(outputSize);
  }
  appendNative(encoded, numBlocks);
  appendNative(encoded, blockSize);
  appendNative(encoded, lastBlockSize);
  for (const auto& block : compressed) {
    appendNative(encoded, static_cast<std::uint64_t>(block.size()));
  }
  for (const auto& block : compressed) {
    encoded.insert(encoded.end(), block.begin(), block.end());
  }
  return encoded;
#else
  (void)raw;
  throw std::runtime_error("zlib VTU compression is unavailable.");
#endif
}

void setOffsets(std::vector<AppendedBlock*>& blocks) {
  std::uint64_t offset = 0;
  for (auto* block : blocks) {
    block->offset = offset;
    offset += block->encoded.size();
  }
}

void writeDataArrayTag(std::ostream& output, const AppendedBlock& block,
                       const char* indentation) {
  output << indentation << "<DataArray type=\"" << block.xmlType << "\"";
  if (!block.name.empty()) {
    output << " Name=\"" << xmlEscape(block.name) << "\"";
  }
  if (block.components != 1) {
    output << " NumberOfComponents=\"" << block.components << "\"";
  }
  output << " format=\"appended\" offset=\"" << block.offset << "\"/>\n";
}

void writeAsciiArray(std::ostream& output, const char* type,
                     const std::string& name, int components,
                     const std::vector<unsigned char>& bytes,
                     const char* indentation) {
  output << indentation << "<DataArray type=\"" << type << "\"";
  if (!name.empty()) {
    output << " Name=\"" << xmlEscape(name) << "\"";
  }
  if (components != 1) {
    output << " NumberOfComponents=\"" << components << "\"";
  }
  output << " format=\"ascii\">\n" << indentation << "  ";
  const auto emit = [&](auto tag, std::size_t count) {
    using Value = decltype(tag);
    for (std::size_t index = 0; index < count; ++index) {
      Value value{};
      std::memcpy(&value, bytes.data() + index * sizeof(Value), sizeof(Value));
      output << +value << ' ';
    }
  };
  const std::string typeName(type);
  if (typeName == "Float64") {
    emit(double{}, bytes.size() / sizeof(double));
  } else if (typeName == "Int64") {
    emit(std::int64_t{}, bytes.size() / sizeof(std::int64_t));
  } else if (typeName == "Int32") {
    emit(std::int32_t{}, bytes.size() / sizeof(std::int32_t));
  } else {
    emit(std::uint8_t{}, bytes.size());
  }
  output << "\n" << indentation << "</DataArray>\n";
}

void writeRankPiece(const std::filesystem::path& finalPath,
                    const OrthonormalLegendre3D& reference, const Mesh3D* mesh,
                    const StaticLocalMesh3D* localMesh, const Field3D& field,
                    const Selection& selection, double timeValue, int rank,
                    const VtuOutputOptions3D& options,
                    const ElementGeometryCache3D* geometry = nullptr,
                    const AdaptiveLeafLayout3D* layout = nullptr,
                    std::uint64_t revision = 0) {
  const auto& x = geometry ? geometry->x : mesh->x();
  const auto& y = geometry ? geometry->y : mesh->y();
  const auto& z = geometry ? geometry->z : mesh->z();
  const auto sampling = buildSampling(reference, options.subcellsPerDirection);
  const std::uint64_t pointsPerElement = sampling.interpolation.rows();
  const std::uint64_t cellsPerElement =
      checkedProduct(checkedProduct(sampling.subcells1D, sampling.subcells1D,
                                    "3D VTU cells-per-element overflow."),
                     sampling.subcells1D, "3D VTU cells-per-element overflow.");
  const std::uint64_t numPoints =
      checkedProduct(field.numElements(), pointsPerElement,
                     "3D VTU local point count overflow.");
  const std::uint64_t numCells =
      checkedProduct(field.numElements(), cellsPerElement,
                     "3D VTU local cell count overflow.");

  std::vector<AppendedBlock> pointData;
  pointData.reserve(selection.indices.size());
  for (std::size_t selected = 0; selected < selection.indices.size();
       ++selected) {
    AppendedBlock block;
    block.xmlType = "Float64";
    block.name = selection.names[selected];
    block.encoded = floatingArray(field.var(selection.indices[selected]),
                                  sampling, field.numElements());
    pointData.push_back(std::move(block));
  }
  std::vector<AppendedBlock> cellData;
  if (options.writeCellMetadata) {
    if (layout) {
      cellData.push_back(
          {"Int64", "root_id", 1,
           repeatedInt64(field.numElements(), cellsPerElement,
                         [&](int e) { return layout->cell(e).rootId(); })});
      cellData.push_back(
          {"Int64", "morton_path", 1,
           repeatedInt64(field.numElements(), cellsPerElement,
                         [&](int e) { return layout->cell(e).mortonPath(); })});
      cellData.push_back(
          {"Int64", "level", 1,
           repeatedInt64(field.numElements(), cellsPerElement,
                         [&](int e) { return layout->cell(e).level(); })});
    } else {
      const auto& persistentElementIds = mesh->topology().globalElementIds;
      cellData.push_back(
          {"Int64", "global_element_id", 1,
           repeatedInt64(
               field.numElements(), cellsPerElement,
               [&localMesh, &persistentElementIds](int element) {
                 return persistentElementIds.empty()
                            ? static_cast<std::int64_t>(
                                  localMesh->globalElement(element))
                            : persistentElementIds[static_cast<std::size_t>(
                                  element)];
               })});
    }
    cellData.push_back({"Int32", "local_element_id", 1,
                        repeatedInt32(field.numElements(), cellsPerElement,
                                      [](int element) { return element; })});
    cellData.push_back({"Int32", "owner_rank", 1,
                        repeatedInt32(field.numElements(), cellsPerElement,
                                      [rank](int) { return rank; })});
  }
  AppendedBlock points{
      "Float64", "", 3,
      floatingArray(x, sampling, field.numElements(), 3, &y, &z)};
  std::vector<AppendedBlock> cells;
  cells.push_back({"Int64", "connectivity", 1,
                   connectivity(sampling, field.numElements())});
  cells.push_back({"Int64", "offsets", 1, offsets(numCells)});
  cells.push_back({"UInt8", "types", 1, cellTypes(numCells)});

  if (options.format == VtuDataFormat3D::kAppendedRaw) {
    for (auto& block : pointData) {
      block.encoded = encodeBlock(block.encoded, options.compression);
    }
    for (auto& block : cellData) {
      block.encoded = encodeBlock(block.encoded, options.compression);
    }
    points.encoded = encodeBlock(points.encoded, options.compression);
    for (auto& block : cells) {
      block.encoded = encodeBlock(block.encoded, options.compression);
    }
    std::vector<AppendedBlock*> order;
    for (auto& block : pointData)
      order.push_back(&block);
    for (auto& block : cellData)
      order.push_back(&block);
    order.push_back(&points);
    for (auto& block : cells)
      order.push_back(&block);
    setOffsets(order);
  }

  const std::filesystem::path temporaryPath = finalPath.string() + ".tmp";
  std::error_code ignored;
  std::filesystem::remove(temporaryPath, ignored);
  try {
    std::ofstream output(temporaryPath, std::ios::binary);
    if (!output) {
      throw std::runtime_error("Could not open VTU rank output file: " +
                               temporaryPath.string());
    }
    output << std::setprecision(17) << "<?xml version=\"1.0\"?>\n"
           << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
              "byte_order=\"LittleEndian\"";
    if (options.format == VtuDataFormat3D::kAppendedRaw) {
      output << " header_type=\"UInt64\"";
      if (options.compression == VtuCompression3D::kZlib) {
        output << " compressor=\"vtkZLibDataCompressor\"";
      }
    }
    output << ">\n"
           << "  <UnstructuredGrid>\n"
           << "    <FieldData>\n"
           << "      <DataArray type=\"Float64\" Name=\"TimeValue\" "
              "NumberOfTuples=\"1\" format=\"ascii\">\n"
           << "        " << timeValue << "\n"
           << "      </DataArray>\n"
           << "      <DataArray type=\"UInt64\" Name=\"mesh_revision\" "
              "NumberOfTuples=\"1\" format=\"ascii\">"
           << revision << "</DataArray>\n"
           << "    </FieldData>\n"
           << "    <Piece NumberOfPoints=\"" << numPoints
           << "\" NumberOfCells=\"" << numCells << "\">\n"
           << "      <PointData";
    if (!selection.names.empty()) {
      output << " Scalars=\"" << xmlEscape(selection.names.front()) << "\"";
    }
    output << ">\n";
    for (const auto& block : pointData) {
      if (options.format == VtuDataFormat3D::kAppendedRaw) {
        writeDataArrayTag(output, block, "        ");
      } else {
        writeAsciiArray(output, block.xmlType.c_str(), block.name,
                        block.components, block.encoded, "        ");
      }
    }
    output << "      </PointData>\n";
    if (options.writeCellMetadata) {
      output << "      <CellData Scalars=\""
             << (layout ? "level" : "global_element_id") << "\">\n";
      for (const auto& block : cellData) {
        if (options.format == VtuDataFormat3D::kAppendedRaw) {
          writeDataArrayTag(output, block, "        ");
        } else {
          writeAsciiArray(output, block.xmlType.c_str(), block.name,
                          block.components, block.encoded, "        ");
        }
      }
      output << "      </CellData>\n";
    } else {
      output << "      <CellData/>\n";
    }
    output << "      <Points>\n";
    if (options.format == VtuDataFormat3D::kAppendedRaw) {
      writeDataArrayTag(output, points, "        ");
    } else {
      writeAsciiArray(output, points.xmlType.c_str(), points.name,
                      points.components, points.encoded, "        ");
    }
    output << "      </Points>\n      <Cells>\n";
    for (const auto& block : cells) {
      if (options.format == VtuDataFormat3D::kAppendedRaw) {
        writeDataArrayTag(output, block, "        ");
      } else {
        writeAsciiArray(output, block.xmlType.c_str(), block.name,
                        block.components, block.encoded, "        ");
      }
    }
    output << "      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n";
    if (options.format == VtuDataFormat3D::kAppendedRaw) {
      output << "  <AppendedData encoding=\"raw\">\n_";
      for (const auto& block : pointData) {
        output.write(reinterpret_cast<const char*>(block.encoded.data()),
                     static_cast<std::streamsize>(block.encoded.size()));
      }
      for (const auto& block : cellData) {
        output.write(reinterpret_cast<const char*>(block.encoded.data()),
                     static_cast<std::streamsize>(block.encoded.size()));
      }
      output.write(reinterpret_cast<const char*>(points.encoded.data()),
                   static_cast<std::streamsize>(points.encoded.size()));
      for (const auto& block : cells) {
        output.write(reinterpret_cast<const char*>(block.encoded.data()),
                     static_cast<std::streamsize>(block.encoded.size()));
      }
      output << "\n  </AppendedData>\n";
    }
    output << "</VTKFile>\n";
    output.flush();
    if (!output) {
      throw std::runtime_error("Failed while flushing VTU rank output.");
    }
    output.close();
    replaceOutputFile(temporaryPath, finalPath);
  } catch (...) {
    std::filesystem::remove(temporaryPath, ignored);
    throw;
  }
}

void writeParallelDescriptor(const std::filesystem::path& finalPath,
                             const std::filesystem::path& outputDirectory,
                             const std::string& baseName,
                             const Selection& selection, int size,
                             bool writeCellMetadata, bool adaptive = false) {
  const std::filesystem::path temporaryPath = finalPath.string() + ".tmp";
  std::error_code ignored;
  std::filesystem::remove(temporaryPath, ignored);
  try {
    std::ofstream output(temporaryPath);
    if (!output) {
      throw std::runtime_error("Could not open PVTU output file: " +
                               temporaryPath.string());
    }
    output << "<?xml version=\"1.0\"?>\n"
           << "<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" "
              "byte_order=\"LittleEndian\">\n"
           << "  <PUnstructuredGrid GhostLevel=\"0\">\n"
           << "    <PPointData";
    if (!selection.names.empty()) {
      output << " Scalars=\"" << xmlEscape(selection.names.front()) << "\"";
    }
    output << ">\n";
    for (const auto& name : selection.names) {
      output << "      <PDataArray type=\"Float64\" Name=\"" << xmlEscape(name)
             << "\"/>\n";
    }
    output << "    </PPointData>\n";
    if (writeCellMetadata) {
      output << "    <PCellData>\n";
      if (adaptive) {
        for (const char* name : {"root_id", "morton_path", "level"})
          output << "<PDataArray type=\"Int64\" Name=\"" << name << "\"/>\n";
      } else
        output << "<PDataArray type=\"Int64\" Name=\"global_element_id\"/>\n";
      for (const char* name : {"local_element_id", "owner_rank"})
        output << "<PDataArray type=\"Int32\" Name=\"" << name << "\"/>\n";
      output << "    </PCellData>\n";
    } else
      output << "    <PCellData/>\n";
    output << "    <PPoints>\n"
           << "      <PDataArray type=\"Float64\" "
              "NumberOfComponents=\"3\"/>\n"
           << "    </PPoints>\n";
    for (int rank = 0; rank < size; ++rank) {
      const auto piece = mpiVtuPiecePath3D(outputDirectory, baseName, rank);
      output << "    <Piece Source=\"" << xmlEscape(piece.filename().string())
             << "\"/>\n";
    }
    output << "  </PUnstructuredGrid>\n</VTKFile>\n";
    output.flush();
    if (!output) {
      throw std::runtime_error("Failed while flushing PVTU output.");
    }
    output.close();
    replaceOutputFile(temporaryPath, finalPath);
  } catch (...) {
    std::filesystem::remove(temporaryPath, ignored);
    throw;
  }
}

} // namespace

const char* vtuDataFormatName3D(VtuDataFormat3D format) noexcept {
  return format == VtuDataFormat3D::kAppendedRaw ? "appended-raw" : "ascii";
}

const char* vtuCompressionName3D(VtuCompression3D compression) noexcept {
  return compression == VtuCompression3D::kZlib ? "zlib" : "none";
}

bool vtuZlibCompressionAvailable3D() noexcept {
#if DGSEM_USE_ZLIB
  return true;
#else
  return false;
#endif
}

std::string mpiVtuRankSuffix3D(int rank) {
  if (rank < 0) {
    throw std::invalid_argument("mpiVtuRankSuffix3D requires rank >= 0.");
  }
  std::ostringstream stream;
  stream << "rank" << std::setw(4) << std::setfill('0') << rank;
  return stream.str();
}

std::filesystem::path
mpiVtuPiecePath3D(const std::filesystem::path& outputDirectory,
                  const std::string& baseName, int rank) {
  if (baseName.empty()) {
    throw std::invalid_argument(
        "mpiVtuPiecePath3D requires a non-empty base name.");
  }
  return outputDirectory / (baseName + "_" + mpiVtuRankSuffix3D(rank) + ".vtu");
}

std::filesystem::path
mpiPvtuPath3D(const std::filesystem::path& outputDirectory,
              const std::string& baseName) {
  if (baseName.empty()) {
    throw std::invalid_argument(
        "mpiPvtuPath3D requires a non-empty base name.");
  }
  return outputDirectory / (baseName + ".pvtu");
}

void writeMPIFieldSolutionVtu3D(const std::filesystem::path& outputDirectory,
                                const std::string& baseName,
                                const OrthonormalLegendre3D& reference,
                                const Mesh3D& mesh,
                                const StaticLocalMesh3D& localMesh,
                                const Field3D& field,
                                const std::vector<std::string>& variableNames,
                                double timeValue, MPI_Comm communicator) {
  writeMPIFieldSolutionVtu3D(outputDirectory, baseName, reference, mesh,
                             localMesh, field, variableNames, timeValue,
                             VtuOutputOptions3D{}, communicator);
}

void writeMPIFieldSolutionVtu3D(
    const std::filesystem::path& outputDirectory, const std::string& baseName,
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const StaticLocalMesh3D& localMesh, const Field3D& field,
    const std::vector<std::string>& variableNames, double timeValue,
    const VtuOutputOptions3D& options, MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);

  bool locallyValid = true;
  Selection selection;
  try {
    validateOutput(outputDirectory, baseName, reference, mesh, localMesh, field,
                   variableNames, timeValue, options, rank, size);
    selection = selectVariables(variableNames, options);
  } catch (...) {
    locallyValid = false;
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument("Distributed 3D VTU output validation failed.");
  }

  bool rootSuccess = true;
  if (rank == 0) {
    try {
      std::filesystem::create_directories(outputDirectory);
    } catch (...) {
      rootSuccess = false;
    }
  }
  broadcastRootStatus(rootSuccess, communicator);

  bool localWriteSuccess = true;
  try {
    writeRankPiece(mpiVtuPiecePath3D(outputDirectory, baseName, rank),
                   reference, &mesh, &localMesh, field, selection, timeValue,
                   rank, options);
  } catch (...) {
    localWriteSuccess = false;
  }
  if (!allRanksTrue(localWriteSuccess, communicator)) {
    throw std::runtime_error(
        "At least one MPI rank failed to write its 3D VTU piece.");
  }

  rootSuccess = true;
  if (rank == 0) {
    try {
      writeParallelDescriptor(mpiPvtuPath3D(outputDirectory, baseName),
                              outputDirectory, baseName, selection, size,
                              options.writeCellMetadata);
    } catch (...) {
      rootSuccess = false;
    }
  }
  broadcastRootStatus(rootSuccess, communicator);
}

void writeDistributedAdaptiveSolutionVtu3D(
    const std::filesystem::path& path,
    const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& fields, const std::vector<std::string>& names,
    double time, std::uint64_t revision, const VtuOutputOptions3D& options) {
  const auto comm = h.communicator();
  const int rank = amr_mpi3d::rank(comm), size = amr_mpi3d::size(comm);
  Selection selection;
  ElementGeometryCache3D geometry;
  adaptiveMPICollectiveTry3D(comm, "Adaptive solution VTU validation", [&] {
    if (path.extension() != ".pvtu" || fields.layout() != h.layout() ||
        fields.numNodesPerElement() != h.reference().numNodes() ||
        fields.numVars() != static_cast<int>(names.size()) ||
        !std::isfinite(time) || options.subcellsPerDirection < 0 ||
        options.subcellsPerDirection > 64 ||
        (options.format != VtuDataFormat3D::kAscii &&
         options.format != VtuDataFormat3D::kAppendedRaw) ||
        (options.compression != VtuCompression3D::kNone &&
         options.compression != VtuCompression3D::kZlib) ||
        (options.compression != VtuCompression3D::kNone &&
         options.format != VtuDataFormat3D::kAppendedRaw) ||
        (options.compression == VtuCompression3D::kZlib &&
         !vtuZlibCompressionAvailable3D()))
      throw std::invalid_argument("Invalid adaptive nodal VTU layout/options");
    std::unordered_set<std::string> unique;
    for (int v = 0; v < fields.numVars(); ++v)
      if (names[v].empty() || !unique.insert(names[v]).second ||
          !fields.var(v).allFinite())
        throw std::invalid_argument("Invalid adaptive nodal VTU variables");
    selection = selectVariables(names, options);
    geometry.x.resize(h.reference().numNodes(), h.numElements());
    geometry.y = geometry.x;
    geometry.z = geometry.x;
    for (int e = 0; e < h.numElements(); ++e) {
      const int k = h.localKnownIndex(e);
      const auto& g = h.localGeometry().elements();
      geometry.x.col(e) = g.x.col(k);
      geometry.y.col(e) = g.y.col(k);
      geometry.z.col(e) = g.z.col(k);
    }
  });
  std::vector<std::uint64_t> schema{
      static_cast<std::uint64_t>(options.subcellsPerDirection),
      static_cast<std::uint64_t>(options.format),
      static_cast<std::uint64_t>(options.compression),
      static_cast<std::uint64_t>(options.writeCellMetadata),
      static_cast<std::uint64_t>(h.reference().degree()),
      revision};
  for (const auto& name : selection.names) {
    schema.push_back(name.size());
    for (unsigned char c : name)
      schema.push_back(c);
  }
  const auto all = amr_mpi3d::gatherWords(schema, comm);
  adaptiveMPICollectiveTry3D(comm, "Adaptive solution VTU schema", [&] {
    if (all.size() != schema.size() * size)
      throw std::invalid_argument("Adaptive nodal VTU schemas differ");
    for (int p = 0; p < size; ++p)
      if (!std::equal(schema.begin(), schema.end(),
                      all.begin() + p * schema.size()))
        throw std::invalid_argument("Adaptive nodal VTU schemas differ");
  });
  if (mpiAllReduceMin(time, comm) != mpiAllReduceMax(time, comm))
    throw std::invalid_argument("Adaptive nodal VTU times differ");
  auto directory = path.parent_path();
  if (directory.empty())
    directory = ".";
  const auto stem = path.stem().string();
  adaptiveMPICollectiveTry3D(comm, "Adaptive solution VTU directory", [&] {
    if (rank == 0)
      std::filesystem::create_directories(directory);
  });
  adaptiveMPICollectiveTry3D(comm, "Adaptive solution VTU pieces", [&] {
    writeRankPiece(mpiVtuPiecePath3D(directory, stem, rank), h.reference(),
                   nullptr, nullptr, fields.values(), selection, time, rank,
                   options, &geometry, &fields.layout(), revision);
  });
  adaptiveMPICollectiveTry3D(comm, "Adaptive solution PVTU publication", [&] {
    if (rank == 0)
      writeParallelDescriptor(path, directory, stem, selection, size,
                              options.writeCellMetadata, true);
  });
}

} // namespace dgsem
