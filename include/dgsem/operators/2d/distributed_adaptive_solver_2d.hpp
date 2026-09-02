#pragma once

#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"
#include "dgsem/core/2d/amr/amr_types_2d.hpp"
#include "dgsem/core/2d/amr/distributed_amr_boundary_exchange_2d.hpp"
#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"
#include "dgsem/core/2d/amr/distributed_morton_load_balancer_2d.hpp"
#include "dgsem/core/2d/amr/distributed_two_to_one_balance_2d.hpp"
#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/time/2d/distributed_adaptive_stage_hook_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace dgsem {

class Mesh2D;
class ConsecutiveAMRCoarseningDelay2D;

// Distributed solution and geometry storage. Owned and face-ghost geometry,
// and the owned/ghost/topology-halo directory, are rank-local. A replicated
// leaf catalog and global connectivity are formed only during topology
// transactions. The production AMR path transforms a validated stable-ID leaf
// layout directly; a QuadForest2D is reconstructed only by the explicit
// compatibility/diagnostic helper. Local mesh and communication caches are
// rebuilt atomically when a transaction is published.
class DistributedAdaptiveAMRState2D final {
 public:
  DistributedAdaptiveAMRState2D(DistributedAdaptiveAMRState2D&&) noexcept =
      default;
  DistributedAdaptiveAMRState2D& operator=(
      DistributedAdaptiveAMRState2D&&) noexcept = default;

  DistributedAdaptiveAMRState2D(const DistributedAdaptiveAMRState2D&) =
      delete;
  DistributedAdaptiveAMRState2D& operator=(
      const DistributedAdaptiveAMRState2D&) = delete;

  std::size_t numRoots() const noexcept { return numRoots_; }
  int numGlobalLeaves() const noexcept {
    return directory_->numGlobalLeaves();
  }
  int maximumGlobalLeafLevel() const noexcept;
  // Collective AMR transaction helper. It gathers a temporary global catalog
  // from owned records and reconstructs a temporary replicated forest.
  QuadForest2D reconstructReplicatedForest() const;
  std::size_t numGlobalMortars() const noexcept {
    return numGlobalMortars_;
  }
  const DistributedLeafDirectory2D& directory() const noexcept {
    return *directory_;
  }
  const AdaptiveMPITraceExchangeCache2D& traceExchange() const noexcept {
    return *traceExchange_;
  }
  const DistributedAdaptiveMeshStorage2D& localMesh() const noexcept {
    return *localMesh_;
  }
  const DistributedAMRBoundaryExchange2D& amrBoundaryExchange()
      const noexcept {
    return *amrBoundaryExchange_;
  }
  Field2D& localSolution() noexcept { return localSolution_; }
  const Field2D& localSolution() const noexcept { return localSolution_; }
  std::uint64_t meshRevision() const noexcept { return meshRevision_; }

 private:
  DistributedAdaptiveAMRState2D(
      const AdaptiveLeafLayout2D& layout,
      const QuadForestConnectivity2D& connectivity,
      std::unique_ptr<DistributedLeafDirectory2D> directory,
      std::unique_ptr<DistributedAdaptiveMeshStorage2D> localMesh,
      Field2D localSolution,
      std::unique_ptr<AdaptiveMPITraceExchangeCache2D> traceExchange,
      std::uint64_t meshRevision);

  void publish(
      const AdaptiveLeafLayout2D& layout,
      const QuadForestConnectivity2D& connectivity,
      std::unique_ptr<DistributedLeafDirectory2D> directory,
      std::unique_ptr<DistributedAdaptiveMeshStorage2D> localMesh,
      Field2D localSolution,
      std::unique_ptr<AdaptiveMPITraceExchangeCache2D> traceExchange);

  std::size_t numRoots_ = 0;
  std::size_t numGlobalMortars_ = 0;
  std::unique_ptr<DistributedLeafDirectory2D> directory_;
  std::unique_ptr<DistributedAdaptiveMeshStorage2D> localMesh_;
  std::unique_ptr<DistributedAMRBoundaryExchange2D>
      amrBoundaryExchange_;
  Field2D localSolution_;
  std::unique_ptr<AdaptiveMPITraceExchangeCache2D> traceExchange_;
  std::uint64_t meshRevision_ = 0;

  friend class DistributedAdaptiveDGSolver2D;
};

// Decisions are aligned with state.directory().localRecords(). Only locally
// owned leaves may issue requests. A parent is eligible for distributed
// coarsening only when all four current leaf children request it globally.
using DistributedAdaptiveAMRControllerFunction2D = std::function<
    std::vector<AMRDecision>(const DistributedAdaptiveAMRState2D& state,
                             double time,
                             std::size_t acceptedSteps)>;

enum class DistributedAdaptiveTimeScheme2D : std::uint8_t {
  kForwardEuler = 0,
  kSSPRK3 = 1,
  kSSPRK54 = 2,
  kRDPK3SpFSAL49Adaptive = 3,
  kCarpenterKennedy2N54 = 4,
};

struct DistributedAdaptiveSolveObservation2D {
  double time = 0.0;
  double stepSize = 0.0;
  std::size_t acceptedSteps = 0;
  bool initialState = false;
  bool finalState = false;
  bool terminationConditionEvaluated = false;
  bool terminationRequested = false;
  bool amrEvaluated = false;
  bool meshChanged = false;
  bool ownershipChanged = false;
  int rejectedAttempts = 0;
  int rhsEvaluations = 0;
  double errorEstimate = 0.0;
  double nextSuggestedStepSize = 0.0;
  std::size_t requiredConsecutiveCoarseningRequests = 1;
  std::size_t controllerRequestedCoarsenedLeaves = 0;
  std::size_t delayedCoarsenedLeaves = 0;
  std::size_t coarsenedParents = 0;
  double loadWeightImbalanceBefore = 0.0;
  double loadWeightImbalanceAfter = 0.0;
};

using DistributedAdaptiveSolveObserverFunction2D = std::function<void(
    const DistributedAdaptiveAMRState2D& state,
    const DistributedAdaptiveSolveObservation2D& observation)>;

// Collective termination predicate evaluated at a caller-selected accepted
// step interval. Every rank must enter the predicate and return the same
// decision; the solver verifies that agreement before stopping. The predicate
// runs after an accepted RK step and before any AMR transaction scheduled for
// that step, so residual monitors see one fixed published mesh.
using DistributedAdaptiveSolveTerminationFunction2D = std::function<bool(
    const DistributedAdaptiveAMRState2D& state,
    const DistributedAdaptiveSolveObservation2D& observation)>;

// Public summary for one collectively executed AMR transaction outside the
// explicit Runge--Kutta loop. This is used by steady nonlinear solvers, which
// must keep the mesh immutable during one nonlinear iteration and may adapt
// only between completed iterations.
struct DistributedAdaptiveAMRCycleResult2D {
  bool meshChanged = false;
  bool ownershipChanged = false;
  std::size_t requestedRefinedParents = 0;
  std::size_t balanceRefinedParents = 0;
  std::size_t controllerRequestedCoarsenedLeaves = 0;
  std::size_t delayedCoarsenedLeaves = 0;
  std::size_t requestedCoarsenedLeaves = 0;
  std::size_t candidateCoarsenedParents = 0;
  std::size_t coarsenedParents = 0;
  std::size_t skippedCoarsenedParents = 0;
  std::size_t migratedLeaves = 0;
  double migratedWeight = 0.0;
  double loadWeightImbalanceBefore = 0.0;
  double loadWeightImbalanceAfter = 0.0;
};

struct DistributedAdaptiveSolveStatistics2D {
  std::size_t acceptedSteps = 0;
  std::size_t acceptedStepsAtStart = 0;
  std::size_t acceptedStepsAtEnd = 0;
  std::size_t rejectedSteps = 0;
  std::size_t rhsEvaluations = 0;
  std::size_t adaptiveFsalResets = 0;
  std::size_t terminationConditionEvaluations = 0;
  std::size_t controllerEvaluations = 0;
  std::size_t initialAdaptationCycles = 0;
  std::size_t runtimeAdaptationCycles = 0;
  std::size_t meshChangingAdaptationCycles = 0;
  std::size_t ownershipChangingAdaptationCycles = 0;
  std::size_t communicationCacheRebuilds = 0;
  std::size_t totalRequestedRefinedParents = 0;
  std::size_t totalBalanceRefinedParents = 0;
  std::size_t totalControllerRequestedCoarsenedLeaves = 0;
  std::size_t totalDelayedCoarsenedLeaves = 0;
  std::size_t totalRequestedCoarsenedLeaves = 0;
  std::size_t totalCandidateCoarsenedParents = 0;
  std::size_t totalCoarsenedParents = 0;
  std::size_t totalSkippedCoarsenedParents = 0;
  std::size_t totalMigratedLeaves = 0;
  double totalMigratedWeight = 0.0;
  double maximumLoadWeightImbalanceBefore = 0.0;
  double maximumLoadWeightImbalanceAfter = 0.0;
  double minimumAcceptedStepSize = 0.0;
  double maximumAcceptedStepSize = 0.0;
  double lastAcceptedStepSize = 0.0;
  double lastErrorEstimate = 0.0;
  double nextSuggestedStepSize = 0.0;
  double finalTime = 0.0;
  std::uint64_t meshRevisionBefore = 0;
  std::uint64_t meshRevisionAfter = 0;
  bool initialAdaptationConverged = true;
  bool stoppedByTerminationCondition = false;
  std::vector<std::pair<CellId2D, std::size_t>>
      coarseningDelayHistory;
};

// Progress restored from a distributed checkpoint. acceptedSteps remains the
// global counter used by interval-based AMR scheduling. Initial adaptation is
// normally disabled for a reconstructed checkpoint state.
struct DistributedAdaptiveSolveStart2D {
  std::size_t acceptedSteps = 0;
  bool runInitialConditionAdaptation = true;
  std::vector<std::pair<CellId2D, std::size_t>>
      coarseningDelayHistory;
};

// MPI AMR hyperbolic/optional Navier--Stokes solver. Solution, geometry, and
// the stable-ID directory
// contain only owned/ghost/halo leaves. A global leaf catalog and connectivity
// exist only during topology transactions. Each
// accepted RK step uses one immutable directory/trace cache. AMR is evaluated
// only between steps:
// controller -> global 2:1 refinement -> complete-family balanced coarsening
// -> conservative local prolongation/restriction -> Morton repartition and
// migration -> directory and communication-cache rebuild.
class DistributedAdaptiveDGSolver2D final {
 public:
  DistributedAdaptiveDGSolver2D(
      const Mesh2D& rootMesh, AdaptiveDGSpatialOperator2D spatial,
      AMRConfig2D amrConfig,
      DistributedAdaptiveTimeScheme2D timeScheme =
          DistributedAdaptiveTimeScheme2D::kSSPRK3,
      MPI_Comm communicator = MPI_COMM_WORLD,
      std::shared_ptr<DistributedAdaptiveHyperbolicStageHook2D> stageHook =
          std::make_shared<NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      std::shared_ptr<AdaptiveBR1ParabolicOperator2D> parabolic = nullptr,
      RDPK3SpFSAL49Options2D adaptiveTimeOptions = {});

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  MPI_Comm communicator() const noexcept { return communicator_; }
  const AdaptiveDGSpatialOperator2D& spatialOperator() const noexcept {
    return spatial_;
  }
  const AMRConfig2D& amrConfig() const noexcept { return amrConfig_; }
  DistributedAdaptiveTimeScheme2D timeScheme() const noexcept {
    return timeScheme_;
  }
  const RDPK3SpFSAL49Options2D& adaptiveTimeOptions() const noexcept {
    return adaptiveTimeOptions_;
  }
  const DistributedAdaptiveHyperbolicStageHook2D& stageHook() const {
    return *stageHook_;
  }
  bool hasParabolicOperator() const noexcept {
    return static_cast<bool>(parabolic_);
  }
  const AdaptiveBR1ParabolicOperator2D& parabolicOperator() const;

  // Bootstrap from a replicated initial field. Only owned columns are kept in
  // the returned state. ownerRanks defaults to a uniform Morton partition.
  DistributedAdaptiveAMRState2D createInitialState(
      QuadForest2D forest, const AdaptiveField2D& globalInitialSolution,
      std::vector<int> ownerRanks = {},
      std::uint64_t meshRevision = 0) const;

  // Rebuild a distributed state from a transient global stable-ID layout and
  // an owner-local solution shard. This is the restart publication path: it
  // never materializes a replicated global Field2D.
  DistributedAdaptiveAMRState2D createRestartState(
      std::size_t numRoots, std::vector<CellId2D> globalLeafCells,
      std::vector<int> ownerRanks, Field2D localSolution,
      std::uint64_t meshRevision = 0) const;

  Field2D computeHyperbolicRHS(
      const DistributedAdaptiveAMRState2D& state,
      double time = 0.0,
      const AdaptiveRHSContext2D& rhsContext = {}) const;
  double estimateHyperbolicDt(
      const DistributedAdaptiveAMRState2D& state, double cfl) const;
  Field2D computeNavierStokesRHS(
      const DistributedAdaptiveAMRState2D& state,
      double time = 0.0,
      const AdaptiveRHSContext2D& rhsContext = {}) const;
  double estimateParabolicDt(
      const DistributedAdaptiveAMRState2D& state,
      double cflParabolic) const;
  double estimateNavierStokesDt(
      const DistributedAdaptiveAMRState2D& state, double cfl,
      double cflParabolic) const;
  void advanceOneStepHyperbolic(DistributedAdaptiveAMRState2D& state,
                                double time, double dt,
                                std::size_t attemptedStep = 0) const;
  void advanceOneStepNavierStokes(DistributedAdaptiveAMRState2D& state,
                                  double time, double dt,
                                  std::size_t attemptedStep = 0) const;

  // Execute exactly one AMR transaction between steady nonlinear
  // iterations. coarseningDelayHistory is both input and output, so delayed
  // coarsening streaks survive repeated calls and checkpoints. Passing
  // allowCoarsening=false is the refine-only initial-adaptation path.
  DistributedAdaptiveAMRCycleResult2D adaptSteadyStateOnce(
      DistributedAdaptiveAMRState2D& state, double pseudoTime,
      std::size_t nonlinearIteration,
      const DistributedAdaptiveAMRControllerFunction2D& controller,
      bool allowCoarsening, bool applyCoarseningDelay,
      std::vector<std::pair<CellId2D, std::size_t>>&
          coarseningDelayHistory) const;

  DistributedAdaptiveSolveStatistics2D solveHyperbolicWithCfl(
      DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
      double cfl,
      DistributedAdaptiveAMRControllerFunction2D controller = {},
      DistributedAdaptiveSolveObserverFunction2D observer = {},
      const DistributedAdaptiveSolveStart2D& start = {},
      DistributedAdaptiveSolveTerminationFunction2D termination = {},
      std::size_t terminationInterval = 1) const;

  DistributedAdaptiveSolveStatistics2D solveNavierStokesWithCfl(
      DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
      double cfl, double cflParabolic,
      DistributedAdaptiveAMRControllerFunction2D controller = {},
      DistributedAdaptiveSolveObserverFunction2D observer = {},
      const DistributedAdaptiveSolveStart2D& start = {},
      DistributedAdaptiveSolveTerminationFunction2D termination = {},
      std::size_t terminationInterval = 1) const;

 private:
  struct AdaptationResult2D {
    bool meshChanged = false;
    bool ownershipChanged = false;
    std::size_t requestedRefinedParents = 0;
    std::size_t balanceRefinedParents = 0;
    std::size_t controllerRequestedCoarsenedLeaves = 0;
    std::size_t delayedCoarsenedLeaves = 0;
    std::size_t requestedCoarsenedLeaves = 0;
    std::size_t candidateCoarsenedParents = 0;
    std::size_t coarsenedParents = 0;
    std::size_t skippedCoarsenedParents = 0;
    std::size_t migratedLeaves = 0;
    double migratedWeight = 0.0;
    double loadWeightImbalanceBefore = 0.0;
    double loadWeightImbalanceAfter = 0.0;
  };

  AdaptationResult2D adaptOnce(
      DistributedAdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps,
      const DistributedAdaptiveAMRControllerFunction2D& controller,
      bool allowCoarsening, bool applyCoarseningDelay,
      ConsecutiveAMRCoarseningDelay2D& coarseningDelay) const;

  Field2D transferRefinedOwnedSolution(
      const DistributedAdaptiveAMRState2D& oldState,
      const ElementGeometryCache2D& newOwnedGeometry,
      const DistributedLeafDirectory2D& inheritedDirectory) const;

  Field2D transferCoarsenedOwnedSolution(
      const Field2D& gatheredRefinedSolution,
      const ElementGeometryCache2D& refinedOwnedGeometry,
      const DistributedLeafDirectory2D& gatheredRefinedDirectory,
      const ElementGeometryCache2D& coarsenedOwnedGeometry,
      const DistributedLeafDirectory2D& coarsenedDirectory) const;

  void advanceOneStep(
      DistributedAdaptiveAMRState2D& state, double time, double dt,
      std::size_t attemptedStep, bool includeParabolic) const;
  RDPK3SpFSAL49StepResult2D advanceOneAdaptiveRDPK3SpFSAL49Step(
      DistributedAdaptiveAMRState2D& state, double time,
      double requestedDt, std::size_t attemptedStep,
      bool includeParabolic, Field2D& fsalFirst, bool& hasFsal,
      double& fsalTime) const;
  DistributedAdaptiveSolveStatistics2D solveWithCfl(
      DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
      double cfl, double cflParabolic, bool includeParabolic,
      DistributedAdaptiveAMRControllerFunction2D controller,
      DistributedAdaptiveSolveObserverFunction2D observer,
      const DistributedAdaptiveSolveStart2D& start,
      DistributedAdaptiveSolveTerminationFunction2D termination,
      std::size_t terminationInterval) const;

  const Mesh2D* rootMesh_ = nullptr;
  AdaptiveDGSpatialOperator2D spatial_;
  std::shared_ptr<AdaptiveBR1ParabolicOperator2D> parabolic_;
  AMRConfig2D amrConfig_;
  DistributedAdaptiveTimeScheme2D timeScheme_ =
      DistributedAdaptiveTimeScheme2D::kSSPRK3;
  RDPK3SpFSAL49Options2D adaptiveTimeOptions_;
  std::shared_ptr<DistributedAdaptiveHyperbolicStageHook2D> stageHook_;
  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
  DGSEMAMRTransfer2D transfer_;
  QuadForestConnectivityBuilder2D connectivityBuilder_;
  DistributedTwoToOneBalancer2D twoToOneBalancer_;
  DistributedMortonLoadBalancer2D loadBalancer_;
};

}  // namespace dgsem
