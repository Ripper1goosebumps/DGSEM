#pragma once

#include "dgsem/core/3d/mesh_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_topology_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <Eigen/Dense>

namespace dgsem {

class Mesh3D;

// Build an isoparametric hexahedral geometry from physical coordinates at
// the tensor-product LGL nodes. The geometry polynomial degree therefore
// equals the solution polynomial degree represented by `reference`.
ElementGeometryCache3D buildCurvilinearHexGeometry3D(
    const Eigen::MatrixXd& x, const Eigen::MatrixXd& y,
    const Eigen::MatrixXd& z,
    const OrthonormalLegendre3D& reference);

// Build geometry from nodal coordinates represented at a geometry degree
// independent of the solution degree. Tensor-product barycentric
// interpolation transfers the fixed geometry polynomial to the solution LGL
// nodes before the invariant-curl metric construction is applied.
ElementGeometryCache3D buildCurvilinearHexGeometry3D(
    const Eigen::MatrixXd& geometryX,
    const Eigen::MatrixXd& geometryY,
    const Eigen::MatrixXd& geometryZ,
    const OrthonormalLegendre3D& geometryReference,
    const OrthonormalLegendre3D& solutionReference);

// Give every conforming face one authoritative scaled metric. Side zero of an
// ordinary face and the primary side of a periodic pair own the metric; the
// matched secondary trace is assigned its exact negative.
void synchronizeConformingFaceMetrics3D(
    ElementGeometryCache3D& geometry, const MeshTopology3D& topology,
    const OrthonormalLegendre3D& reference);

// Rebuild coordinate derivatives, Jacobians, inverse metrics, face metrics,
// and the scaled contravariant vectors Ja^i. The latter use Kopriva's
// invariant curl form, as in Trixi's three-dimensional structured DGSEM, so
// their discrete divergence vanishes up to roundoff.
void rebuildDiscreteCurvilinearMetricTerms3D(
    ElementGeometryCache3D& geometry,
    const OrthonormalLegendre3D& reference);

// Return max |D_r(Ja^1) + D_s(Ja^2) + D_t(Ja^3)| over all physical
// components, elements, and LGL nodes.
double maxDiscreteMetricIdentityResidual3D(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh);

}  // namespace dgsem
