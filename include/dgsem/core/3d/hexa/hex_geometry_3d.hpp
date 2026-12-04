#pragma once

#include "dgsem/core/3d/mesh_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_topology_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

namespace dgsem {

ElementGeometryCache3D buildStraightSidedHexGeometry3D(
    const MeshTopology3D& topology, const OrthonormalLegendre3D& reference);

FaceGeometry3D extractHexFaceGeometry3D(const ElementGeometryCache3D& geometry,
                                        int element, int localFace,
                                        int numFaceNodes);

}  // namespace dgsem
