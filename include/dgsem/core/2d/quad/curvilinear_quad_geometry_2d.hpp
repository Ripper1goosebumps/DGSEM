#pragma once

#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/core/2d/mesh_topology_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_data_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

namespace dgsem {

class Mesh2D;

ElementGeometryCache2D buildCurvilinearQuadGeometry2D(
    const CurvilinearQuadMeshData2D& data, const MeshTopology2D& topology,
    const OrthonormalLegendre2D& reference);

// Rebuild all mapping derivatives, Jacobians, inverse metrics, and face
// metrics from the nodal coordinates using the same DG differentiation
// matrices as the solution discretization. In two dimensions this curl-form
// construction makes the discrete metric identities hold up to roundoff.
void rebuildDiscreteCurvilinearMetricTerms2D(
    ElementGeometryCache2D& geometry,
    const OrthonormalLegendre2D& reference);

// Return max |D_r (J a^1) + D_s (J a^2)| over both physical components,
// elements, and volume nodes. A free-stream-preserving curved mesh should
// produce a value near roundoff.
double maxDiscreteMetricIdentityResidual2D(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh);

}  // namespace dgsem
