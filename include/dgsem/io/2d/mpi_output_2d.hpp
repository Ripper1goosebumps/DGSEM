#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"

#include <filesystem>
#include <string>

namespace dgsem {

std::string mpiRankSuffix(int rank);

std::string mpiRankFilePattern(const std::string& baseName,
                               const std::string& quantity);

std::filesystem::path mpiRankCsvPath(const std::filesystem::path& outputDir,
                                     const std::string& baseName,
                                     const std::string& quantity, int rank);

void removeMPIRankCsvFiles(const std::filesystem::path& outputDir,
                           const std::string& baseName,
                           const std::string& quantity);

void writeMPIEulerStateSolutionCsv2D(
    const std::filesystem::path& path, const EulerEquation2D& equation,
    const Mesh2D& mesh, const StaticLocalMesh2D& localMesh,
    const Field2D& state, double timeValue, int rank);

// Write one owner-local nodal CSV per rank plus a root manifest. No solution,
// adaptive geometry, or leaf catalog is gathered. The manifest records the
// file pattern and per-rank owned-leaf counts for parallel post-processing.
void writeMPIAdaptiveEulerStateSolutionCsv2D(
    const std::filesystem::path& outputDir, const std::string& baseName,
    const EulerEquation2D& equation,
    const DistributedAdaptiveAMRState2D& state, double timeValue,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
