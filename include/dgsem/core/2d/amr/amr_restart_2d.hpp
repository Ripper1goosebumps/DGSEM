#pragma once

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"

#include <cstddef>
#include <filesystem>
#include <utility>

namespace dgsem {

// Time-integration context stored alongside an adaptive mesh and its
// conservative DG degrees of freedom. acceptedSteps is the global number of
// accepted steps and is needed to preserve interval-based callback schedules
// when a restarted solve is connected to the adaptive solver loop.
struct AMRRestartMetadata2D {
  double time = 0.0;
  double stepSize = 0.0;
  std::size_t acceptedSteps = 0;
};

struct LoadedAMRRestart2D {
  LoadedAMRRestart2D(AdaptiveAMRState2D stateIn,
                     AMRRestartMetadata2D metadataIn)
      : state(std::move(stateIn)), metadata(metadataIn) {}

  AdaptiveAMRState2D state;
  AMRRestartMetadata2D metadata;
};

// Write a versioned, endian-stable serial restart file. The file stores the
// stable leaf CellId2D partition, conservative nodal values, mesh revision,
// time, last step size, and accepted-step count. Geometry/connectivity are not
// duplicated; they are deterministically rebuilt from the immutable root mesh
// when loading, following Trixi's separation of mesh and solution restart
// data. A geometry fingerprint prevents accidentally loading the state onto a
// different root mesh with the same number of elements, while a second
// fingerprint protects metadata, topology, and solution values from silent
// corruption.
void writeAMRRestart2D(const std::filesystem::path& path,
                       const AdaptiveAMRState2D& state,
                       const AMRRestartMetadata2D& metadata);

// Load a restart through the supplied transaction so all normal root-mesh,
// polynomial-degree, level-bound, 2:1-balance, geometry, and connectivity
// checks are applied before a state is returned. expectedNumVars must match
// the equation that will consume the state.
LoadedAMRRestart2D loadAMRRestart2D(
    const std::filesystem::path& path,
    const AMRTransaction2D& transaction, int expectedNumVars);

}  // namespace dgsem
