#pragma once

#include "dgsem/boundaries/3d/hyperbolic_boundary_3d.hpp"
#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/mesh_cache_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"

#include <string>
#include <vector>

namespace dgsem {

class StaticLocalMesh3D;
class MPIInterfaceExchangeCache3D;

enum class HyperbolicBoundaryAssembly3D {
  kAll,
  kPhysicalOnly,
  kNone,
};

// Conforming-hexahedron surface operator. Numerical fluxes are evaluated once
// per interface node using the primary outward normal and applied to both
// elements with opposite signs. LGL face terms are lifted directly into the
// six endpoint planes; no dense three-dimensional lift matrix is assembled.
class HyperbolicSurfaceIntegral3D final {
 public:
  std::string name() const { return "HyperbolicSurfaceIntegral3D"; }

  Field3D computeSurfaceRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const MeshComputationCache3D& meshCache,
      const HyperbolicEquation3D& equation,
      const HyperbolicNumericalFlux3D& numericalFlux,
      const HyperbolicBoundaryRegistry3D& boundaryRegistry,
      const Field3D& state, double time = 0.0) const;

  void addSurfaceRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const MeshComputationCache3D& meshCache,
      const HyperbolicEquation3D& equation,
      const HyperbolicNumericalFlux3D& numericalFlux,
      const HyperbolicBoundaryRegistry3D& boundaryRegistry,
      const Field3D& state, Field3D& rhs, double time = 0.0,
      HyperbolicBoundaryAssembly3D boundaryAssembly =
          HyperbolicBoundaryAssembly3D::kAll) const;

  void addMPIInterfaceRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation,
      const HyperbolicNumericalFlux3D& numericalFlux,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache,
      const std::vector<Eigen::MatrixXd>& ghostFaceStates,
      const Field3D& state, Field3D& rhs) const;
};

}  // namespace dgsem
