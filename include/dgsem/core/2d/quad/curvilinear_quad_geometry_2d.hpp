#pragma once

#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/core/2d/mesh_topology_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_data_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

namespace dgsem {

ElementGeometryCache2D buildCurvilinearQuadGeometry2D(
    const CurvilinearQuadMeshData2D& data, const MeshTopology2D& topology,
    const OrthonormalLegendre2D& reference);

}  // namespace dgsem
