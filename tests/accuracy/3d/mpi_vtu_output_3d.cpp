#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void barrier(MPI_Comm communicator) {
#if DGSEM_USE_MPI
  if (MPI_Barrier(communicator) != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Barrier failed in 3D VTU output test.");
  }
#else
  (void)communicator;
#endif
}

std::string readFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Could not read VTK regression file.");
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

int countOccurrences(const std::string& text, const std::string& pattern) {
  int count = 0;
  std::size_t position = 0;
  while ((position = text.find(pattern, position)) != std::string::npos) {
    ++count;
    position += pattern.size();
  }
  return count;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  constexpr int degree = 2;
  constexpr int nx = 4;
  constexpr int ny = 2;
  constexpr int nz = 2;
  constexpr double time = 0.25;
  const std::filesystem::path outputDirectory =
      std::filesystem::temp_directory_path() /
      "dgsem_mpi_vtu_output_3d_regression";
  if (mpi.isRoot()) {
    std::filesystem::remove_all(outputDirectory);
  }
  barrier(mpi.communicator());

  const dgsem::OrthonormalLegendre3D reference(degree);
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(nx, ny, nz);
  const dgsem::StaticElementPartition3D partition(
      nx, ny, nz, mpi.rank(), mpi.size());
  require(partition.localNumElements() > 0,
          "VTU output regression requires one element per rank.");
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          -1.0, 1.0, -0.5, 0.5, -0.25, 0.75, nx, ny, nz, reference,
          partition, dgsem::CartesianPeriodicFaces3D{true, false, true});
  dgsem::Field3D field(2, reference.numNodes(),
                       localMesh.numLocalElements());
  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double x = localMesh.mesh().x()(node, element);
      const double y = localMesh.mesh().y()(node, element);
      const double z = localMesh.mesh().z()(node, element);
      field.var(0)(node, element) = x + 2.0 * y - z;
      field.var(1)(node, element) = x * y * z;
    }
  }

  constexpr const char* baseName = "solution_000025";
  dgsem::writeMPIFieldSolutionVtu3D(
      outputDirectory, baseName, reference, localMesh.mesh(), localMesh,
      field, {"scalar", "auxiliary"}, time, mpi.communicator());

  const std::filesystem::path piecePath = dgsem::mpiVtuPiecePath3D(
      outputDirectory, baseName, mpi.rank());
  require(std::filesystem::is_regular_file(piecePath),
          "MPI rank did not write its VTU piece.");
  const std::string piece = readFile(piecePath);
  const long long expectedPoints =
      static_cast<long long>(partition.localNumElements()) *
      reference.numNodes();
  const long long expectedCells =
      static_cast<long long>(partition.localNumElements()) * degree * degree *
      degree;
  const std::string expectedCounts =
      "NumberOfPoints=\"" + std::to_string(expectedPoints) +
      "\" NumberOfCells=\"" + std::to_string(expectedCells) + "\"";
  require(piece.find(expectedCounts) != std::string::npos,
          "VTU piece point/cell counts are incorrect.");
  require(piece.find("Name=\"scalar\"") != std::string::npos &&
              piece.find("Name=\"auxiliary\"") != std::string::npos &&
              piece.find("Name=\"global_element_id\"") !=
                  std::string::npos &&
              piece.find("Name=\"owner_rank\"") != std::string::npos &&
              piece.find("Name=\"connectivity\"") != std::string::npos,
          "VTU piece is missing required data arrays.");

  if (mpi.isRoot()) {
    const std::filesystem::path descriptorPath =
        dgsem::mpiPvtuPath3D(outputDirectory, baseName);
    require(std::filesystem::is_regular_file(descriptorPath),
            "Root rank did not write the PVTU descriptor.");
    const std::string descriptor = readFile(descriptorPath);
    require(countOccurrences(descriptor, "<Piece Source=") == mpi.size(),
            "PVTU descriptor has the wrong number of pieces.");
    for (int rank = 0; rank < mpi.size(); ++rank) {
      const std::string filename =
          dgsem::mpiVtuPiecePath3D(outputDirectory, baseName, rank)
              .filename()
              .string();
      require(descriptor.find(filename) != std::string::npos,
              "PVTU descriptor omitted an MPI rank piece.");
    }
  }

  constexpr const char* binaryBaseName = "solution_binary_reduced";
  dgsem::VtuOutputOptions3D binaryOptions;
  binaryOptions.format = dgsem::VtuDataFormat3D::kAppendedRaw;
  binaryOptions.compression = dgsem::vtuZlibCompressionAvailable3D()
                                  ? dgsem::VtuCompression3D::kZlib
                                  : dgsem::VtuCompression3D::kNone;
  binaryOptions.subcellsPerDirection = 1;
  binaryOptions.selectedVariables = {"scalar"};
  dgsem::writeMPIFieldSolutionVtu3D(
      outputDirectory, binaryBaseName, reference, localMesh.mesh(),
      localMesh, field, {"scalar", "auxiliary"}, time, binaryOptions,
      mpi.communicator());
  const auto binaryPiecePath = dgsem::mpiVtuPiecePath3D(
      outputDirectory, binaryBaseName, mpi.rank());
  const std::string binaryPiece = readFile(binaryPiecePath);
  const std::size_t appended = binaryPiece.find("<AppendedData");
  require(appended != std::string::npos,
          "Binary VTU piece omitted appended raw data.");
  const std::string binaryXml = binaryPiece.substr(0, appended);
  const long long reducedPoints =
      static_cast<long long>(partition.localNumElements()) * 8;
  const long long reducedCells = partition.localNumElements();
  const std::string reducedCounts =
      "NumberOfPoints=\"" + std::to_string(reducedPoints) +
      "\" NumberOfCells=\"" + std::to_string(reducedCells) + "\"";
  require(binaryXml.find(reducedCounts) != std::string::npos &&
              binaryXml.find("format=\"appended\"") != std::string::npos &&
              binaryXml.find("Name=\"scalar\"") != std::string::npos &&
              binaryXml.find("Name=\"auxiliary\"") == std::string::npos,
          "Binary VTU resolution/field selection is incorrect.");
  if (dgsem::vtuZlibCompressionAvailable3D()) {
    require(binaryXml.find("vtkZLibDataCompressor") != std::string::npos,
            "Compressed VTU piece omitted its zlib declaration.");
  }

  barrier(mpi.communicator());
  if (mpi.isRoot()) {
    std::filesystem::remove_all(outputDirectory);
  }
  return 0;
}
