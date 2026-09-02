#include "dgsem/operators/2d/adaptive_solver_2d.hpp"

#include "dgsem/core/2d/amr/coarsening_delay_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

void validateTimeInterval(double t0, double tEnd, const char* context) {
  if (!std::isfinite(t0) || !std::isfinite(tEnd)) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite time bounds.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(std::string(context) +
                                " requires tEnd >= t0.");
  }
}

void validateAMRArguments(
    const AMRTransaction2D* amrTransaction,
    const AdaptiveAMRControllerFunction2D& amrController) {
  const bool hasTransaction = amrTransaction != nullptr;
  const bool hasController = static_cast<bool>(amrController);
  if (hasTransaction != hasController) {
    throw std::invalid_argument(
        "Adaptive solver requires the AMR transaction and controller to be "
        "provided together.");
  }
}

void validateCallbacks(
    const AdaptiveHyperbolicSolveCallbacks2D& callbacks,
    double t0, double tEnd) {
  double previousTime = t0;
  for (double timeStop : callbacks.timeStops) {
    if (!std::isfinite(timeStop) || !(timeStop > t0) ||
        !(timeStop < tEnd)) {
      throw std::invalid_argument(
          "Adaptive solver time stops must be finite and lie strictly "
          "inside (t0, tEnd).");
    }
    if (!(timeStop > previousTime)) {
      throw std::invalid_argument(
          "Adaptive solver time stops must be strictly increasing.");
    }
    previousTime = timeStop;
  }
}

std::vector<CellId2D> refinedParents(const AMRStepResult2D& result) {
  std::vector<CellId2D> parents = result.requestedRefinedParents;
  parents.insert(parents.end(), result.balanceRefinedParents.begin(),
                 result.balanceRefinedParents.end());
  std::sort(parents.begin(), parents.end());
  parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
  return parents;
}

std::size_t intersectionCount(std::vector<CellId2D> lhs,
                              std::vector<CellId2D> rhs) {
  std::sort(lhs.begin(), lhs.end());
  lhs.erase(std::unique(lhs.begin(), lhs.end()), lhs.end());
  std::sort(rhs.begin(), rhs.end());
  rhs.erase(std::unique(rhs.begin(), rhs.end()), rhs.end());
  std::size_t count = 0;
  std::size_t lhsIndex = 0;
  std::size_t rhsIndex = 0;
  while (lhsIndex < lhs.size() && rhsIndex < rhs.size()) {
    if (lhs[lhsIndex] < rhs[rhsIndex]) {
      ++lhsIndex;
    } else if (rhs[rhsIndex] < lhs[lhsIndex]) {
      ++rhsIndex;
    } else {
      ++count;
      ++lhsIndex;
      ++rhsIndex;
    }
  }
  return count;
}

}  // namespace

AdaptiveDGSolver2D::AdaptiveDGSolver2D(
    AdaptiveDGSpatialOperator2D spatial,
    std::shared_ptr<AdaptiveHyperbolicTimeIntegrator2D>
        hyperbolicIntegrator,
    std::shared_ptr<AdaptiveHyperbolicStageHook2D> hyperbolicStageHook)
    : spatial_(std::move(spatial)),
      hyperbolicIntegrator_(std::move(hyperbolicIntegrator)),
      hyperbolicStageHook_(std::move(hyperbolicStageHook)) {
  if (!hyperbolicIntegrator_) {
    throw std::invalid_argument(
        "AdaptiveDGSolver2D requires a non-null time integrator.");
  }
  if (!hyperbolicStageHook_) {
    throw std::invalid_argument(
        "AdaptiveDGSolver2D requires a non-null stage hook.");
  }
}

const TimeIntegrator2D& AdaptiveDGSolver2D::integrator() const noexcept {
  return *hyperbolicIntegrator_;
}

const AdaptiveHyperbolicTimeIntegrator2D&
AdaptiveDGSolver2D::hyperbolicIntegrator() const {
  if (!hyperbolicIntegrator_) {
    throw std::logic_error(
        "AdaptiveDGSolver2D does not hold a time integrator.");
  }
  return *hyperbolicIntegrator_;
}

const AdaptiveHyperbolicStageHook2D&
AdaptiveDGSolver2D::hyperbolicStageHook() const {
  if (!hyperbolicStageHook_) {
    throw std::logic_error(
        "AdaptiveDGSolver2D does not hold a stage hook.");
  }
  return *hyperbolicStageHook_;
}

void AdaptiveDGSolver2D::advanceOneStepHyperbolic(
    AdaptiveAMRState2D& state, double time, double dt) const {
  // Stage into a separate field so a failed RHS or hook cannot leave a
  // partially accepted Runge--Kutta update in the published AMR snapshot.
  AdaptiveField2D stagedSolution = state.solution();
  hyperbolicIntegrator().stepHyperbolic(
      spatial_, stagedSolution, state.geometry(), state.connectivity(),
      time, dt, hyperbolicStageHook());
  if (stagedSolution.layout() != state.solution().layout()) {
    throw std::logic_error(
        "Adaptive time step changed the leaf layout before acceptance.");
  }
  state.solution() = std::move(stagedSolution);
}

double AdaptiveDGSolver2D::estimateHyperbolicDt(
    const AdaptiveAMRState2D& state, double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}

AdaptiveField2D AdaptiveDGSolver2D::computeHyperbolicRHS(
    const AdaptiveAMRState2D& state, double time) const {
  return spatial_.computeHyperbolicRHS(state, time);
}

AdaptiveHyperbolicSolveStatistics2D
AdaptiveDGSolver2D::solveHyperbolic(
    AdaptiveAMRState2D& state, double t0, double tEnd, double dt,
    const AMRTransaction2D* amrTransaction,
    AdaptiveAMRControllerFunction2D amrController,
    const AdaptiveHyperbolicSolveCallbacks2D& callbacks,
    const AdaptiveHyperbolicSolveStart2D& start) const {
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "AdaptiveDGSolver2D::solveHyperbolic requires finite dt > 0.");
  }
  return solveHyperbolicImpl(state, t0, tEnd, dt, false,
                             amrTransaction, amrController, callbacks,
                             start);
}

AdaptiveHyperbolicSolveStatistics2D
AdaptiveDGSolver2D::solveHyperbolicWithCfl(
    AdaptiveAMRState2D& state, double t0, double tEnd, double cfl,
    const AMRTransaction2D* amrTransaction,
    AdaptiveAMRControllerFunction2D amrController,
    const AdaptiveHyperbolicSolveCallbacks2D& callbacks,
    const AdaptiveHyperbolicSolveStart2D& start) const {
  if (!(cfl > 0.0) || !std::isfinite(cfl)) {
    throw std::invalid_argument(
        "AdaptiveDGSolver2D::solveHyperbolicWithCfl requires finite cfl > "
        "0.");
  }
  return solveHyperbolicImpl(state, t0, tEnd, cfl, true,
                             amrTransaction, amrController, callbacks,
                             start);
}

AdaptiveHyperbolicSolveStatistics2D
AdaptiveDGSolver2D::solveHyperbolicImpl(
    AdaptiveAMRState2D& state, double t0, double tEnd,
    double stepControl, bool useCfl,
    const AMRTransaction2D* amrTransaction,
    const AdaptiveAMRControllerFunction2D& amrController,
    const AdaptiveHyperbolicSolveCallbacks2D& callbacks,
    const AdaptiveHyperbolicSolveStart2D& start) const {
  validateTimeInterval(t0, tEnd,
                       "AdaptiveDGSolver2D::solveHyperbolic");
  validateAMRArguments(amrTransaction, amrController);
  validateCallbacks(callbacks, t0, tEnd);

  AdaptiveHyperbolicSolveStatistics2D statistics;
  statistics.acceptedStepsAtStart = start.acceptedSteps;
  statistics.acceptedStepsAtEnd = start.acceptedSteps;
  statistics.finalTime = t0;
  statistics.meshRevisionBefore = state.meshRevision();
  statistics.meshRevisionAfter = state.meshRevision();

  std::vector<CellId2D> previousRefinedParents;
  std::vector<CellId2D> previousCoarsenedParents;
  ConsecutiveAMRCoarseningDelay2D coarseningDelay(
      amrTransaction == nullptr
          ? 1
          : static_cast<std::size_t>(
                amrTransaction->config().coarseningDelay));
  std::size_t globalAcceptedSteps = start.acceptedSteps;

  const auto adaptOnce =
      [&](double time, std::size_t acceptedSteps,
          AMRExecutionMode2D mode, bool initialCondition) {
        const std::vector<AMRDecision> controllerDecisions =
            amrController(state, time, acceptedSteps);
        ++statistics.controllerEvaluations;
        AMRCoarseningDelayResult2D delayResult = coarseningDelay.filter(
            state.solution().layout().leafCells(), controllerDecisions,
            !initialCondition && allowsCoarsening(mode));
        statistics.totalControllerRequestedCoarsenedLeafOperations +=
            delayResult.controllerRequestedCoarsenedLeaves.size();
        statistics.totalDelayedCoarsenedLeafOperations +=
            delayResult.delayedCoarsenedLeaves.size();
        const AMRTransferPostprocessor2D postprocessor =
            [&](const AMRTransferContext2D& context) {
              hyperbolicStageHook().applyAfterAMRTransfer(
                  spatial_, context.oldSolution, context.oldGeometry,
                  context.newSolution, context.newGeometry,
                  context.newConnectivity, context.refinedParents,
                  context.coarsenedParents);
            };
        AMRStepResult2D result =
            amrTransaction->adapt(state, delayResult.decisions, mode,
                                  postprocessor);
        const bool meshChanged = result.meshChanged();
        if (meshChanged) {
          ++statistics.meshChangingAdaptationCycles;
        }
        statistics.totalRequestedRefinedParentOperations +=
            result.statistics.requestedRefinedParentCount;
        statistics.totalBalanceRefinedParentOperations +=
            result.statistics.balanceRefinedParentCount;
        statistics.totalRequestedCoarsenedLeafOperations +=
            result.statistics.requestedCoarsenedLeafCount;
        statistics.totalCandidateCoarsenedParentOperations +=
            result.statistics.candidateCoarsenedParentCount;
        statistics.totalCoarsenedParentOperations +=
            result.statistics.coarsenedParentCount;
        statistics.totalSkippedCoarsenedParentOperations +=
            result.statistics.skippedCoarsenedParentCount;
        const std::vector<CellId2D> currentRefinedParents =
            refinedParents(result);
        const std::vector<CellId2D> currentCoarsenedParents =
            result.coarsenedParents;
        const std::size_t immediatelyRerefinedParentCount =
            intersectionCount(currentRefinedParents,
                              previousCoarsenedParents);
        const std::size_t immediatelyRecoarsenedParentCount =
            intersectionCount(currentCoarsenedParents,
                              previousRefinedParents);
        statistics.immediatelyRerefinedParentOperations +=
            immediatelyRerefinedParentCount;
        statistics.immediatelyRecoarsenedParentOperations +=
            immediatelyRecoarsenedParentCount;
        statistics.meshRevisionAfter = state.meshRevision();
        if (callbacks.amrObserver) {
          AdaptiveAMRCycleObservation2D observation;
          observation.time = time;
          observation.acceptedSteps = acceptedSteps;
          observation.controllerEvaluation =
              statistics.controllerEvaluations;
          observation.initialCondition = initialCondition;
          observation.executionMode = mode;
          observation.requiredConsecutiveCoarseningRequests =
              coarseningDelay.requiredConsecutiveRequests();
          observation.controllerRequestedCoarsenedLeaves =
              std::move(
                  delayResult.controllerRequestedCoarsenedLeaves);
          observation.delayedCoarsenedLeaves =
              std::move(delayResult.delayedCoarsenedLeaves);
          observation.immediatelyRerefinedParentCount =
              immediatelyRerefinedParentCount;
          observation.immediatelyRecoarsenedParentCount =
              immediatelyRecoarsenedParentCount;
          observation.result = std::move(result);
          callbacks.amrObserver(state, observation);
          ++statistics.amrObserverEvaluations;
        }
        previousRefinedParents = currentRefinedParents;
        previousCoarsenedParents = currentCoarsenedParents;
        return meshChanged;
      };

  if (amrTransaction != nullptr &&
      start.runInitialConditionAdaptation &&
      amrTransaction->config().adaptInitialCondition) {
    statistics.initialAdaptationConverged = false;
    const int maximumInitialCycles =
        std::max(10, amrTransaction->config().maxLevel);
    const AMRExecutionMode2D initialMode =
        amrTransaction->config().adaptInitialConditionOnlyRefine
            ? AMRExecutionMode2D::kRefineOnly
            : AMRExecutionMode2D::kRefineAndCoarsen;
    for (int cycle = 0; cycle < maximumInitialCycles; ++cycle) {
      ++statistics.initialAdaptationCycles;
      if (!adaptOnce(t0, globalAcceptedSteps, initialMode, true)) {
        statistics.initialAdaptationConverged = true;
        break;
      }
    }
  }

  const auto observe = [&](const AdaptiveHyperbolicSolveObservation2D& event) {
    if (callbacks.observer) {
      callbacks.observer(state, event);
      ++statistics.observerEvaluations;
    }
  };

  AdaptiveHyperbolicSolveObservation2D initialObservation;
  initialObservation.time = t0;
  initialObservation.acceptedSteps = globalAcceptedSteps;
  initialObservation.initialState = true;
  initialObservation.finalState = t0 == tEnd;
  initialObservation.amrEvaluated =
      statistics.initialAdaptationCycles > 0;
  initialObservation.meshChanged =
      state.meshRevision() != statistics.meshRevisionBefore;
  observe(initialObservation);

  double time = t0;
  std::size_t nextTimeStop = 0;
  while (time < tEnd) {
    const bool hasScheduledTimeStop =
        nextTimeStop < callbacks.timeStops.size();
    const double targetTime = hasScheduledTimeStop
                                  ? callbacks.timeStops[nextTimeStop]
                                  : tEnd;
    const double remaining = targetTime - time;
    const double proposedDt =
        useCfl ? estimateHyperbolicDt(state, stepControl) : stepControl;
    if (!(proposedDt > 0.0) && !std::isinf(proposedDt)) {
      throw std::runtime_error(
          "Adaptive solver obtained a non-positive or NaN time step.");
    }
    const double localDt = std::min(proposedDt, remaining);
    if (!(localDt > 0.0) || !std::isfinite(localDt)) {
      throw std::runtime_error(
          "Adaptive solver could not form a finite positive time step.");
    }

    advanceOneStepHyperbolic(state, time, localDt);
    const bool reachedTargetTime = localDt == remaining;
    time = reachedTargetTime ? targetTime : time + localDt;
    if (globalAcceptedSteps ==
        std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error(
          "Adaptive solver accepted-step counter overflowed.");
    }
    ++statistics.acceptedSteps;
    ++globalAcceptedSteps;
    statistics.acceptedStepsAtEnd = globalAcceptedSteps;
    statistics.finalTime = time;

    const bool reachedScheduledTimeStop =
        reachedTargetTime && hasScheduledTimeStop;
    if (reachedScheduledTimeStop) {
      ++nextTimeStop;
      ++statistics.scheduledTimeStopsReached;
    }

    // Trixi's AMRCallback is disabled at the final time. A changed mesh is
    // therefore always followed by at least one new accepted RK step.
    bool amrEvaluated = false;
    bool meshChanged = false;
    if (amrTransaction != nullptr && time < tEnd &&
        amrTransaction->config().runtimeAdaptationEnabled() &&
        globalAcceptedSteps %
                static_cast<std::size_t>(amrTransaction->config().interval) ==
            0) {
      ++statistics.runtimeAdaptationCycles;
      amrEvaluated = true;
      meshChanged = adaptOnce(time, globalAcceptedSteps,
                              AMRExecutionMode2D::kRefineAndCoarsen,
                              false);
    }

    AdaptiveHyperbolicSolveObservation2D observation;
    observation.time = time;
    observation.stepSize = localDt;
    observation.acceptedSteps = globalAcceptedSteps;
    observation.finalState = time == tEnd;
    observation.scheduledTimeStop = reachedScheduledTimeStop;
    observation.amrEvaluated = amrEvaluated;
    observation.meshChanged = meshChanged;
    observe(observation);
  }

  statistics.meshRevisionAfter = state.meshRevision();
  return statistics;
}

}  // namespace dgsem
