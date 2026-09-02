#pragma once

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/time/2d/adaptive_time_integrator_2d.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace dgsem {

// Decisions must be returned in the current leaf-layout order. acceptedSteps
// is the global completed Runge--Kutta step count, including progress restored
// from a checkpoint. It is zero during fresh initial-condition AMR, matching
// Trixi's accepted-step scheduling.
using AdaptiveAMRControllerFunction2D = std::function<
    std::vector<AMRDecision>(const AdaptiveAMRState2D& state,
                             double time,
                             std::size_t acceptedSteps)>;

// Read-only observation emitted after initial-condition AMR and after every
// accepted Runge--Kutta step. Step observations see the state after any AMR
// transaction scheduled for that step, so topology, geometry, connectivity,
// and solution always form one consistent snapshot.
struct AdaptiveHyperbolicSolveObservation2D {
  double time = 0.0;
  double stepSize = 0.0;
  std::size_t acceptedSteps = 0;
  bool initialState = false;
  bool finalState = false;
  bool scheduledTimeStop = false;
  bool amrEvaluated = false;
  bool meshChanged = false;
};

using AdaptiveHyperbolicSolveObserverFunction2D = std::function<void(
    const AdaptiveAMRState2D& state,
    const AdaptiveHyperbolicSolveObservation2D& observation)>;

// Emitted after every AMR transaction, including no-op controller
// evaluations and every initial-condition iteration. The state has already
// published the transaction result when the mesh changed. Stable CellId2D
// lists in result allow exact refine/coarsen churn analysis without inferring
// topology changes from leaf counts.
struct AdaptiveAMRCycleObservation2D {
  double time = 0.0;
  std::size_t acceptedSteps = 0;
  std::size_t controllerEvaluation = 0;
  bool initialCondition = false;
  AMRExecutionMode2D executionMode =
      AMRExecutionMode2D::kRefineAndCoarsen;
  std::size_t requiredConsecutiveCoarseningRequests = 1;
  std::vector<CellId2D> controllerRequestedCoarsenedLeaves;
  std::vector<CellId2D> delayedCoarsenedLeaves;
  std::size_t immediatelyRerefinedParentCount = 0;
  std::size_t immediatelyRecoarsenedParentCount = 0;
  AMRStepResult2D result;
};

using AdaptiveAMRCycleObserverFunction2D = std::function<void(
    const AdaptiveAMRState2D& state,
    const AdaptiveAMRCycleObservation2D& observation)>;

// Interior timeStops force the adaptive solver to land exactly at requested
// physical times, matching the time-stop behavior used by Trixi save
// callbacks. Values must be finite, strictly increasing, and lie in (t0,
// tEnd). Initial and final observations are emitted automatically.
struct AdaptiveHyperbolicSolveCallbacks2D {
  std::vector<double> timeStops;
  AdaptiveHyperbolicSolveObserverFunction2D observer;
  AdaptiveAMRCycleObserverFunction2D amrObserver;
};

// Progress restored from an earlier solve/checkpoint. acceptedSteps is the
// global accepted-step count before t0 and therefore preserves AMR interval
// scheduling across restarts. Initial-condition AMR must normally be skipped
// for a state reconstructed from an AMR checkpoint.
struct AdaptiveHyperbolicSolveStart2D {
  std::size_t acceptedSteps = 0;
  bool runInitialConditionAdaptation = true;
};

struct AdaptiveHyperbolicSolveStatistics2D {
  // Number of accepted steps taken by this invocation.
  std::size_t acceptedSteps = 0;
  std::size_t acceptedStepsAtStart = 0;
  std::size_t acceptedStepsAtEnd = 0;
  std::size_t controllerEvaluations = 0;
  std::size_t initialAdaptationCycles = 0;
  std::size_t runtimeAdaptationCycles = 0;
  std::size_t meshChangingAdaptationCycles = 0;
  std::size_t scheduledTimeStopsReached = 0;
  std::size_t observerEvaluations = 0;
  std::size_t amrObserverEvaluations = 0;
  std::size_t totalRequestedRefinedParentOperations = 0;
  std::size_t totalBalanceRefinedParentOperations = 0;
  std::size_t totalControllerRequestedCoarsenedLeafOperations = 0;
  std::size_t totalDelayedCoarsenedLeafOperations = 0;
  std::size_t totalRequestedCoarsenedLeafOperations = 0;
  std::size_t totalCandidateCoarsenedParentOperations = 0;
  std::size_t totalCoarsenedParentOperations = 0;
  std::size_t totalSkippedCoarsenedParentOperations = 0;
  std::size_t immediatelyRerefinedParentOperations = 0;
  std::size_t immediatelyRecoarsenedParentOperations = 0;
  bool initialAdaptationConverged = true;
  double finalTime = 0.0;
  std::uint64_t meshRevisionBefore = 0;
  std::uint64_t meshRevisionAfter = 0;
};

// Serial adaptive hyperbolic solver. A leaf layout is immutable during each
// Runge--Kutta step; an AMR transaction may publish a new layout only after an
// accepted, non-final step or during initial-condition adaptation.
class AdaptiveDGSolver2D final {
 public:
  AdaptiveDGSolver2D(
      AdaptiveDGSpatialOperator2D spatial,
      std::shared_ptr<AdaptiveHyperbolicTimeIntegrator2D>
          hyperbolicIntegrator,
      std::shared_ptr<AdaptiveHyperbolicStageHook2D>
          hyperbolicStageHook =
              std::make_shared<NoOpAdaptiveHyperbolicStageHook2D>());

  const AdaptiveDGSpatialOperator2D& spatialOperator() const noexcept {
    return spatial_;
  }
  const TimeIntegrator2D& integrator() const noexcept;
  const AdaptiveHyperbolicTimeIntegrator2D& hyperbolicIntegrator() const;
  const AdaptiveHyperbolicStageHook2D& hyperbolicStageHook() const;

  void advanceOneStepHyperbolic(AdaptiveAMRState2D& state,
                                double time, double dt) const;
  double estimateHyperbolicDt(const AdaptiveAMRState2D& state,
                              double cfl) const;
  AdaptiveField2D computeHyperbolicRHS(
      const AdaptiveAMRState2D& state, double time = 0.0) const;

  AdaptiveHyperbolicSolveStatistics2D solveHyperbolic(
      AdaptiveAMRState2D& state, double t0, double tEnd, double dt,
      const AMRTransaction2D* amrTransaction = nullptr,
      AdaptiveAMRControllerFunction2D amrController = {},
      const AdaptiveHyperbolicSolveCallbacks2D& callbacks = {},
      const AdaptiveHyperbolicSolveStart2D& start = {}) const;

  AdaptiveHyperbolicSolveStatistics2D solveHyperbolicWithCfl(
      AdaptiveAMRState2D& state, double t0, double tEnd, double cfl,
      const AMRTransaction2D* amrTransaction = nullptr,
      AdaptiveAMRControllerFunction2D amrController = {},
      const AdaptiveHyperbolicSolveCallbacks2D& callbacks = {},
      const AdaptiveHyperbolicSolveStart2D& start = {}) const;

 private:
  AdaptiveHyperbolicSolveStatistics2D solveHyperbolicImpl(
      AdaptiveAMRState2D& state, double t0, double tEnd,
      double stepControl, bool useCfl,
      const AMRTransaction2D* amrTransaction,
      const AdaptiveAMRControllerFunction2D& amrController,
      const AdaptiveHyperbolicSolveCallbacks2D& callbacks,
      const AdaptiveHyperbolicSolveStart2D& start) const;

  AdaptiveDGSpatialOperator2D spatial_;
  std::shared_ptr<AdaptiveHyperbolicTimeIntegrator2D>
      hyperbolicIntegrator_;
  std::shared_ptr<AdaptiveHyperbolicStageHook2D> hyperbolicStageHook_;
};

}  // namespace dgsem
