#pragma once

#include "dgsem/core/2d/quad/curvilinear_quad_mesh_data_2d.hpp"

#include <filesystem>

namespace dgsem {

CurvilinearQuadMeshData2D readHohqMesh2D(const std::filesystem::path& path);

}  // namespace dgsem
