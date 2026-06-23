#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"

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

}  // namespace dgsem
