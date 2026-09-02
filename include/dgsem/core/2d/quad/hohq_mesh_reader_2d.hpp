#pragma once

#include "dgsem/core/2d/quad/curvilinear_quad_mesh_data_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <filesystem>

namespace dgsem {

CurvilinearQuadMeshData2D readHohqMesh2D(const std::filesystem::path& path);

// Collectively read disjoint byte ranges with MPI-IO, form the complete
// HOHQMesh text only during initialization, and parse the same validated root
// mesh on every rank. This avoids one independent filesystem open/read per
// rank while the current Mesh2D root topology remains replicated.
CurvilinearQuadMeshData2D readHohqMeshDistributed2D(
    const std::filesystem::path& path,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
