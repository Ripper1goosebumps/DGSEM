#include "dgsem/io/2d/mpi_output_2d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace dgsem {
namespace {

Eigen::Vector4d nodalState(const Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void validateMPIEulerSolutionShape(const Mesh2D& mesh,
                                   const StaticLocalMesh2D& localMesh,
                                   const Field2D& state) {
  if (state.numVars() != 4 ||
      state.numNodesPerElement() != mesh.numNodesPerElement() ||
      state.numElements() != mesh.numElements() ||
      localMesh.numLocalElements() != mesh.numElements()) {
    throw std::invalid_argument(
        "writeMPIEulerStateSolutionCsv2D shape mismatch.");
  }
}

bool hasPrefixAndSuffix(const std::string& text, const std::string& prefix,
                        const std::string& suffix) {
  return text.size() >= prefix.size() + suffix.size() &&
         text.compare(0, prefix.size(), prefix) == 0 &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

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
                "MPI_Comm_rank adaptive output");
  checkMpiError(MPI_Comm_size(communicator, &size),
                "MPI_Comm_size adaptive output");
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
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce adaptive output status");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

void broadcastRootStatus(bool rootSuccess, int rank,
                         MPI_Comm communicator, const char* context) {
#if DGSEM_USE_MPI
  int success = rootSuccess ? 1 : 0;
  checkMpiError(MPI_Bcast(&success, 1, MPI_INT, 0, communicator),
                context);
  if (success == 0) {
    throw std::runtime_error(
        "Root rank failed while publishing distributed adaptive output.");
  }
#else
  (void)rank;
  (void)communicator;
  (void)context;
  if (!rootSuccess) {
    throw std::runtime_error(
        "Failed while publishing distributed adaptive output.");
  }
#endif
  (void)rank;
}

void replaceOutputFile(const std::filesystem::path& temporaryPath,
                       const std::filesystem::path& finalPath) {
  std::error_code error;
  std::filesystem::rename(temporaryPath, finalPath, error);
  if (error) {
    std::error_code ignored;
    std::filesystem::remove(temporaryPath, ignored);
    throw std::runtime_error(
        "Could not atomically publish adaptive output file: " +
        finalPath.string());
  }
}

void validateAdaptiveEulerOutput(
    const DistributedAdaptiveAMRState2D& state, double timeValue,
    int rank, int size) {
  if (!std::isfinite(timeValue) || state.directory().rank() != rank ||
      state.directory().size() != size) {
    throw std::invalid_argument(
        "Distributed adaptive Euler output metadata is inconsistent.");
  }
  const int localLeaves = state.directory().numLocalLeaves();
  if (localLeaves == 0) {
    if (!state.localSolution().empty() ||
        state.localMesh().ownedGeometry().x.cols() != 0) {
      throw std::invalid_argument(
          "Empty adaptive output rank contains local data.");
    }
    return;
  }
  const Field2D& field = state.localSolution();
  const ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  if (field.empty() || field.numVars() != 4 ||
      field.numElements() != localLeaves ||
      geometry.x.rows() != field.numNodesPerElement() ||
      geometry.x.cols() != localLeaves ||
      geometry.y.rows() != field.numNodesPerElement() ||
      geometry.y.cols() != localLeaves) {
    throw std::invalid_argument(
        "Distributed adaptive Euler output field/geometry shape mismatch.");
  }
}

void writeAdaptiveRankFile(
    const std::filesystem::path& finalPath,
    const EulerEquation2D& equation,
    const DistributedAdaptiveAMRState2D& state, double timeValue,
    int rank) {
  const std::filesystem::path temporaryPath =
      finalPath.string() + ".tmp";
  std::error_code ignored;
  std::filesystem::remove(temporaryPath, ignored);
  try {
    std::ofstream output(temporaryPath);
    if (!output) {
      throw std::runtime_error(
          "Could not open adaptive rank output file: " +
          temporaryPath.string());
    }
    output << std::setprecision(17)
           << "time,mesh_revision,rank,global_leaf_index,"
              "owner_local_index,root_id,morton_path,level,node,x,y,"
              "rho,u,v,p,mach,total_energy\n";
    const Field2D& field = state.localSolution();
    const ElementGeometryCache2D& geometry =
        state.localMesh().ownedGeometry();
    for (const DistributedLeafRecord2D& leaf :
         state.directory().localRecords()) {
      for (int node = 0; node < field.numNodesPerElement(); ++node) {
        const Eigen::Vector4d conservative =
            nodalState(field, node, leaf.ownerLocalIndex);
        const Eigen::Vector4d primitive =
            equation.conservativeToPrimitive(conservative);
        const double speed =
            std::hypot(primitive(1), primitive(2));
        const double mach =
            speed / equation.soundSpeed(conservative);
        output << timeValue << ',' << state.meshRevision() << ',' << rank
               << ',' << leaf.globalLeafIndex << ','
               << leaf.ownerLocalIndex << ',' << leaf.cell.rootId() << ','
               << leaf.cell.mortonPath() << ',' << leaf.cell.level() << ','
               << node << ','
               << geometry.x(node, leaf.ownerLocalIndex) << ','
               << geometry.y(node, leaf.ownerLocalIndex) << ','
               << primitive(0) << ',' << primitive(1) << ','
               << primitive(2) << ',' << primitive(3) << ',' << mach
               << ','
               << conservative(EulerEquation2D::kEnergyIndex) << '\n';
      }
    }
    output.flush();
    if (!output) {
      throw std::runtime_error(
          "Failed while flushing adaptive rank output file.");
    }
    output.close();
    replaceOutputFile(temporaryPath, finalPath);
  } catch (...) {
    std::filesystem::remove(temporaryPath, ignored);
    throw;
  }
}

}  // namespace

std::string mpiRankSuffix(int rank) {
  if (rank < 0) {
    throw std::invalid_argument("mpiRankSuffix requires rank >= 0.");
  }
  std::ostringstream stream;
  stream << "rank" << std::setw(4) << std::setfill('0') << rank;
  return stream.str();
}

std::string mpiRankFilePattern(const std::string& baseName,
                               const std::string& quantity) {
  if (baseName.empty() || quantity.empty()) {
    throw std::invalid_argument(
        "mpiRankFilePattern requires non-empty baseName and quantity.");
  }
  return baseName + "_" + quantity + "_rankXXXX.csv";
}

std::filesystem::path mpiRankCsvPath(const std::filesystem::path& outputDir,
                                     const std::string& baseName,
                                     const std::string& quantity, int rank) {
  if (baseName.empty() || quantity.empty()) {
    throw std::invalid_argument(
        "mpiRankCsvPath requires non-empty baseName and quantity.");
  }
  return outputDir /
         (baseName + "_" + quantity + "_" + mpiRankSuffix(rank) + ".csv");
}

void removeMPIRankCsvFiles(const std::filesystem::path& outputDir,
                           const std::string& baseName,
                           const std::string& quantity) {
  if (baseName.empty() || quantity.empty()) {
    throw std::invalid_argument(
        "removeMPIRankCsvFiles requires non-empty baseName and quantity.");
  }
  if (!std::filesystem::exists(outputDir)) {
    return;
  }
  if (!std::filesystem::is_directory(outputDir)) {
    throw std::invalid_argument(
        "removeMPIRankCsvFiles outputDir is not a directory: " +
        outputDir.string());
  }

  const std::string prefix = baseName + "_" + quantity + "_rank";
  constexpr const char* suffix = ".csv";
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(outputDir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    if (hasPrefixAndSuffix(filename, prefix, suffix)) {
      std::filesystem::remove(entry.path());
    }
  }
}

void writeMPIEulerStateSolutionCsv2D(
    const std::filesystem::path& path, const EulerEquation2D& equation,
    const Mesh2D& mesh, const StaticLocalMesh2D& localMesh,
    const Field2D& state, double timeValue, int rank) {
  validateMPIEulerSolutionShape(mesh, localMesh, state);

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI solution CSV output file: " +
                             path.string());
  }

  out << "time,rank,local_element,global_element,node,x,y,rho,u,v,p,mach,"
         "total_energy\n";
  out << std::setprecision(16);

  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, localElement);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      out << timeValue << ',' << rank << ',' << localElement << ','
          << globalElement << ',' << node << ',' << mesh.x()(node, localElement)
          << ',' << mesh.y()(node, localElement) << ',' << primitive(0) << ','
          << primitive(1) << ',' << primitive(2) << ',' << primitive(3) << ','
          << mach << ','
          << conservative(EulerEquation2D::kEnergyIndex) << '\n';
    }
  }
}

void writeMPIAdaptiveEulerStateSolutionCsv2D(
    const std::filesystem::path& outputDir, const std::string& baseName,
    const EulerEquation2D& equation,
    const DistributedAdaptiveAMRState2D& state, double timeValue,
    MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);
  if (outputDir.empty() || baseName.empty()) {
    throw std::invalid_argument(
        "Adaptive MPI output requires a directory and base name.");
  }
  bool locallyValid = true;
  try {
    validateAdaptiveEulerOutput(state, timeValue, rank, size);
  } catch (...) {
    locallyValid = false;
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument(
        "Distributed adaptive Euler output validation failed.");
  }

  constexpr const char* quantity = "solution";
  const std::filesystem::path manifestPath =
      outputDir / (baseName + "_" + quantity + "_manifest.csv");
  bool rootSuccess = true;
  if (rank == 0) {
    try {
      std::filesystem::create_directories(outputDir);
      removeMPIRankCsvFiles(outputDir, baseName, quantity);
      std::error_code ignored;
      std::filesystem::remove(manifestPath, ignored);
      std::filesystem::remove(manifestPath.string() + ".tmp", ignored);
    } catch (...) {
      rootSuccess = false;
    }
  }
  broadcastRootStatus(rootSuccess, rank, communicator,
                      "MPI_Bcast adaptive output directory status");

  bool localWriteSuccess = true;
  try {
    writeAdaptiveRankFile(
        mpiRankCsvPath(outputDir, baseName, quantity, rank), equation,
        state, timeValue, rank);
  } catch (...) {
    localWriteSuccess = false;
  }
  if (!allRanksTrue(localWriteSuccess, communicator)) {
    throw std::runtime_error(
        "At least one rank failed to write its adaptive solution shard.");
  }

  const int localLeaves = state.directory().numLocalLeaves();
  std::vector<int> leafCounts(
      rank == 0 ? static_cast<std::size_t>(size) : 0, 0);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Gather(&localLeaves, 1, MPI_INT,
                 rank == 0 ? leafCounts.data() : nullptr, 1, MPI_INT, 0,
                 communicator),
      "MPI_Gather adaptive output leaf counts");
#else
  leafCounts[0] = localLeaves;
#endif

  rootSuccess = true;
  if (rank == 0) {
    const std::filesystem::path temporaryPath =
        manifestPath.string() + ".tmp";
    try {
      std::ofstream manifest(temporaryPath);
      if (!manifest) {
        throw std::runtime_error(
            "Could not open adaptive output manifest.");
      }
      manifest << std::setprecision(17)
               << "format_version,time,mesh_revision,num_ranks,"
                  "num_global_leaves,num_nodes_per_leaf,rank,"
                  "owned_leaves,file\n";
      for (int owner = 0; owner < size; ++owner) {
        manifest << 1 << ',' << timeValue << ',' << state.meshRevision()
                 << ',' << size << ',' << state.numGlobalLeaves() << ','
                 << (state.localSolution().empty()
                         ? state.traceExchange().numVolumeNodes()
                         : state.localSolution().numNodesPerElement())
                 << ',' << owner << ','
                 << leafCounts[static_cast<std::size_t>(owner)] << ','
                 << mpiRankCsvPath(outputDir, baseName, quantity, owner)
                        .filename()
                        .string()
                 << '\n';
      }
      manifest.flush();
      if (!manifest) {
        throw std::runtime_error(
            "Failed while flushing adaptive output manifest.");
      }
      manifest.close();
      replaceOutputFile(temporaryPath, manifestPath);
    } catch (...) {
      std::error_code ignored;
      std::filesystem::remove(temporaryPath, ignored);
      rootSuccess = false;
    }
  }
  broadcastRootStatus(rootSuccess, rank, communicator,
                      "MPI_Bcast adaptive output manifest status");
}

}  // namespace dgsem
