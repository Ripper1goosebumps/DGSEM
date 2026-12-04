#include "dgsem/operators/3d/distributed_adaptive_runtime_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include <limits>

namespace dgsem {
DistributedAdaptiveRuntime3D::DistributedAdaptiveRuntime3D(
    DistributedAdaptiveDiscretization3D c, AdaptiveField3D u, MPI_Comm comm)
    : config_(std::move(c)), comm_(comm), state_(std::move(u)) {
  adaptiveMPICollectiveTry3D(comm_.get(), "AMR3D runtime configuration", [&] {
    if (!config_.roots || !config_.equation || !config_.flux ||
        !config_.volume || !config_.boundary || !config_.parabolicBoundary)
      throw std::invalid_argument(
          "Incomplete adaptive runtime discretization.");
  });
  auto present = amr_mpi3d::gatherWords(
      {std::uint64_t(config_.diffusion != nullptr)}, comm_.get());
  for (auto flag : present)
    if (flag != present.front())
      throw std::invalid_argument(
          "Adaptive runtime diffusion presence differs across ranks.");
  bundle_ = build(discoverDistributedOctForest3D(
      config_.roots->topology(), state_.layout().leafCells(), comm_.get()));
  validate(state_, *bundle_.h);
}
DistributedAdaptiveRuntime3D::Bundle
DistributedAdaptiveRuntime3D::build(DistributedLocalLeafForest3D f) const {
  Bundle b;
  b.h = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
      config_.reference, *config_.roots, std::move(f), config_.equation,
      config_.flux, config_.boundary, config_.volume, config_.source,
      comm_.get());
  if (config_.diffusion) {
    b.p = std::make_shared<DistributedAdaptiveBR1ParabolicOperator3D>(
        b.h, config_.diffusion, config_.parabolicBoundary);
    b.ns =
        std::make_shared<DistributedAdaptiveHyperbolicParabolicOperator3D>(b.p);
  }
  return b;
}
void DistributedAdaptiveRuntime3D::validate(
    const AdaptiveField3D& u,
    const DistributedAdaptiveDGSpatialOperator3D& h) const {
  adaptiveMPICollectiveTry3D(comm_.get(), "AMR3D runtime candidate state", [&] {
    if (u.layout() != h.layout() || u.numVars() != h.numVariables() ||
        u.numNodesPerElement() != h.reference().numNodes())
      throw std::invalid_argument("Adaptive runtime state/layout mismatch.");
    for (int v = 0; v < u.numVars(); ++v)
      if (!u.var(v).allFinite())
        throw std::invalid_argument("Nonfinite adaptive runtime state.");
  });
}
void DistributedAdaptiveRuntime3D::acceptState(AdaptiveField3D u) {
  validate(u, *bundle_.h);
  state_ = std::move(u);
}
DistributedAMRStatistics3D
DistributedAdaptiveRuntime3D::adapt(const std::vector<AMRDecision3D>& decisions,
                                    DistributedAMROptions3D options) {
  auto candidate = adaptDistributedField3D(
      config_.reference, *config_.roots, bundle_.h->forest(), state_, decisions,
      options,
      dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
          config_.equation.get()),
      comm_.get());
  bool changed = candidate.statistics.meshChanged() ||
                 candidate.statistics.migratedCells > 0;
  if (!changed)
    return candidate.statistics;
  auto replacement = build(std::move(candidate.forest));
  validate(candidate.state, *replacement.h);
  adaptiveMPICollectiveTry3D(comm_.get(), "AMR3D revision overflow", [&] {
    if (revision_ == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("AMR mesh revision overflow.");
  });
  // Everything that can reject has completed collectively. Publish by moves.
  state_ = std::move(candidate.state);
  bundle_ = std::move(replacement);
  ++revision_;
  return candidate.statistics;
}
} // namespace dgsem
