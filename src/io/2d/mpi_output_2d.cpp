#include "dgsem/io/2d/mpi_output_2d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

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

}  // namespace dgsem
