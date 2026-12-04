#pragma once
#include "dgsem/core/3d/amr/distributed_oct_forest_3d.hpp"
#include "dgsem/core/3d/amr/three_level_amr_controller_3d.hpp"
#include "dgsem/limiters/3d/adaptive_pressure_equilibrium_positivity_3d.hpp"

namespace dgsem {
struct DistributedAMROptions3D {
  int minimumLevel = 0, maximumLevel = CellId3D::kMaxLevel;
  bool repartition = true;
  // Zero disables a budget. Reject the whole transaction before allocating
  // candidate nodal storage; never silently drop only some refinements.
  std::uint64_t maximumGlobalLeaves = 0, maximumLocalLeaves = 0;
  std::size_t chunkEntries = 1u << 20;
  AdaptivePressureEquilibriumFloors3D floors;
};
struct DistributedAMRStatistics3D {
  // Global counts (identical on all ranks).
  std::uint64_t oldLeaves = 0, newLeaves = 0, requestedRefinedParents = 0;
  std::uint64_t balanceRefinedParents = 0, coarsenedParents = 0;
  std::uint64_t incompleteCoarseningFamilies = 0, balanceVetoedFamilies = 0;
  std::uint64_t limitedRefinedFamilies = 0, limitedCoarsenedParents = 0;
  std::uint64_t migratedCells = 0;
  int balanceIterations = 0;
  double minimumScaling = 1;
  bool meshChanged() const noexcept {
    return requestedRefinedParents || balanceRefinedParents || coarsenedParents;
  }
};
struct DistributedAMRResult3D {
  AdaptiveField3D state;
  DistributedLocalLeafForest3D forest;
  DistributedAMRStatistics3D statistics;
};
// Collective owner-local transaction. Input forest must be complete globally,
// rank-Morton ordered and face-2:1 balanced. Coarsen requires eight actual leaf
// siblings requesting it, even when they span ranks. All variables including
// independent theta use the same conservative projection; PE transfer uses a
// single scaling factor for all eight refined children. The old snapshot is
// immutable and remains usable on any rejection.
DistributedAMRResult3D adaptDistributedField3D(
    const OrthonormalLegendre3D&, const Mesh3D& roots,
    const DistributedLocalLeafForest3D&, const AdaptiveField3D&,
    const std::vector<AMRDecision3D>&, DistributedAMROptions3D = {},
    const PressureEquilibriumMulticomponentEulerEquation3D* = nullptr,
    MPI_Comm = MPI_COMM_WORLD);
} // namespace dgsem
