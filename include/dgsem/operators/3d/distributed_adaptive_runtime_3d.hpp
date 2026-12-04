#pragma once
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include "dgsem/core/3d/amr/distributed_amr_adaptation_3d.hpp"
#include "dgsem/operators/3d/distributed_adaptive_br1_parabolic_operator_3d.hpp"

namespace dgsem {
// Immutable discretization recipe. roots and shared model objects must outlive
// the runtime and must not be mutated while any snapshot uses them.
struct DistributedAdaptiveDiscretization3D {
  OrthonormalLegendre3D reference;
  const Mesh3D* roots;
  std::shared_ptr<HyperbolicEquation3D> equation;
  std::shared_ptr<HyperbolicNumericalFlux3D> flux;
  std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary =
      std::make_shared<HyperbolicBoundaryRegistry3D>();
  std::shared_ptr<VolumeIntegral3D> volume =
      std::make_shared<StandardVolumeIntegral3D>();
  SourceTermFunction3D source;
  std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion;
  std::shared_ptr<ParabolicBoundaryCondition3D> parabolicBoundary =
      std::make_shared<ParabolicBoundaryRegistry3D>();
};
// Owns one published mesh/solution/operator snapshot. Adapt ONLY between
// accepted full steps. A rejected candidate leaves this snapshot and revision
// intact. All methods except const accessors are collective on communicator().
class DistributedAdaptiveRuntime3D final {
 public:
  DistributedAdaptiveRuntime3D(DistributedAdaptiveDiscretization3D,
                               AdaptiveField3D initial,
                               MPI_Comm = MPI_COMM_WORLD);
  const AdaptiveField3D& state() const noexcept { return state_; }
  const DistributedAdaptiveDGSpatialOperator3D& hyperbolic() const noexcept {
    return *bundle_.h;
  }
  const DistributedAdaptiveBR1ParabolicOperator3D* parabolic() const noexcept {
    return bundle_.p.get();
  }
  const DistributedAdaptiveHyperbolicParabolicOperator3D*
  combined() const noexcept {
    return bundle_.ns.get();
  }
  std::uint64_t meshRevision() const noexcept { return revision_; }
  void acceptState(AdaptiveField3D);
  DistributedAMRStatistics3D adapt(const std::vector<AMRDecision3D>&,
                                   DistributedAMROptions3D = {});

 private:
  struct Bundle {
    std::shared_ptr<DistributedAdaptiveDGSpatialOperator3D> h;
    std::shared_ptr<DistributedAdaptiveBR1ParabolicOperator3D> p;
    std::shared_ptr<DistributedAdaptiveHyperbolicParabolicOperator3D> ns;
  };
  Bundle build(DistributedLocalLeafForest3D) const;
  void validate(const AdaptiveField3D&,
                const DistributedAdaptiveDGSpatialOperator3D&) const;
  DistributedAdaptiveDiscretization3D config_;
  amr_mpi3d::Communicator comm_;
  AdaptiveField3D state_;
  Bundle bundle_;
  std::uint64_t revision_ = 0;
};
} // namespace dgsem
