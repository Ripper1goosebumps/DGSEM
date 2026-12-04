#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace dgsem {

enum class VtuDataFormat3D {
  kAscii,
  kAppendedRaw,
};

enum class VtuCompression3D {
  kNone,
  kZlib,
};

struct VtuOutputOptions3D {
  // Zero keeps the native LGL points. A positive value samples each element
  // on a uniform tensor grid with this many linear subcells per direction.
  // In particular, one emits only the eight element corners.
  int subcellsPerDirection = 0;
  VtuDataFormat3D format = VtuDataFormat3D::kAscii;
  VtuCompression3D compression = VtuCompression3D::kNone;
  // Empty means all variables. Names are emitted in the order listed here.
  std::vector<std::string> selectedVariables;
  bool writeCellMetadata = true;
};

const char* vtuDataFormatName3D(VtuDataFormat3D format) noexcept;
const char* vtuCompressionName3D(VtuCompression3D compression) noexcept;
bool vtuZlibCompressionAvailable3D() noexcept;

std::string mpiVtuRankSuffix3D(int rank);

std::filesystem::path mpiVtuPiecePath3D(
    const std::filesystem::path& outputDirectory,
    const std::string& baseName, int rank);

std::filesystem::path mpiPvtuPath3D(
    const std::filesystem::path& outputDirectory,
    const std::string& baseName);

// Writes one discontinuous, linear-hexahedron VTU piece per MPI rank and a
// root-owned PVTU descriptor. Each DG element owns its visualization points;
// adjacent elements intentionally do not share points, preserving jumps.
void writeMPIFieldSolutionVtu3D(
    const std::filesystem::path& outputDirectory,
    const std::string& baseName, const OrthonormalLegendre3D& reference,
    const Mesh3D& mesh, const StaticLocalMesh3D& localMesh,
    const Field3D& field, const std::vector<std::string>& variableNames,
    double timeValue, MPI_Comm communicator = MPI_COMM_WORLD);

void writeMPIFieldSolutionVtu3D(
    const std::filesystem::path& outputDirectory,
    const std::string& baseName, const OrthonormalLegendre3D& reference,
    const Mesh3D& mesh, const StaticLocalMesh3D& localMesh,
    const Field3D& field, const std::vector<std::string>& variableNames,
    double timeValue, const VtuOutputOptions3D& options,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
