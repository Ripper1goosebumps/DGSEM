#pragma once

#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/core/2d/mesh_topology_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

namespace dgsem {

ElementGeometryCache2D buildStraightSidedQuadGeometry2D(
    const MeshTopology2D& topology, const OrthonormalLegendre2D& reference);

FaceGeometry2D extractQuadFaceGeometry2D(const ElementGeometryCache2D& geometry,
                                         int element, int localFace,
                                         int numFaceNodes);

}  // namespace dgsem
