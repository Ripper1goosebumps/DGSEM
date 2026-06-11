#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

std::vector<Eigen::MatrixXd> exchangeMPIInterfaceFaceStates2D(
    const Field2D& localField,
    const StaticLocalMesh2D& localMesh,
    const OrthonormalLegendre2D& reference,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
