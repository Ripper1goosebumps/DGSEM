#pragma once

#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"

#include <cstddef>
#include <filesystem>
#include <utility>
#include <vector>

namespace dgsem {

struct DistributedAMRRestartMetadata2D {
  double time = 0.0;
  double stepSize = 0.0;
  std::size_t acceptedSteps = 0;
  std::vector<std::pair<CellId2D, std::size_t>>
      coarseningDelayHistory;
};

struct LoadedDistributedAMRRestart2D {
  LoadedDistributedAMRRestart2D(
      DistributedAdaptiveAMRState2D stateIn,
      DistributedAMRRestartMetadata2D metadataIn)
      : state(std::move(stateIn)), metadata(std::move(metadataIn)) {}

  DistributedAdaptiveAMRState2D state;
  DistributedAMRRestartMetadata2D metadata;

  DistributedAdaptiveSolveStart2D solveStart() const {
    DistributedAdaptiveSolveStart2D start;
    start.acceptedSteps = metadata.acceptedSteps;
    start.runInitialConditionAdaptation = false;
    start.coarseningDelayHistory = metadata.coarseningDelayHistory;
    return start;
  }
};

// Collective single-file MPI-IO checkpoint. Each rank writes only its owned
// topology records and solution shard directly at stable global Morton
// offsets. Rank zero only atomically publishes the completed temporary file.
void writeDistributedAMRRestart2D(
    const std::filesystem::path& path,
    const DistributedAdaptiveAMRState2D& state,
    const DistributedAMRRestartMetadata2D& metadata,
    MPI_Comm communicator = MPI_COMM_WORLD);

// Collective MPI-IO load. Topology is temporarily cataloged during the
// restart transaction; solution values are read directly by their target
// owners. The original partition is restored when the communicator size
// matches, otherwise a new uniform Morton partition is used. Geometry,
// connectivity, owner/ghost views, and trace caches are rebuilt locally.
LoadedDistributedAMRRestart2D loadDistributedAMRRestart2D(
    const std::filesystem::path& path,
    const DistributedAdaptiveDGSolver2D& solver);

}  // namespace dgsem
