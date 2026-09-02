#include "dgsem/operators/2d/adaptive_solver_2d.hpp"

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/operators/2d/solver_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tolerance,
                 const char* message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message);
  }
}

double maxDifference(const dgsem::AdaptiveField2D& adaptive,
                     const dgsem::Field2D& fixed) {
  require(adaptive.numVars() == fixed.numVars() &&
              adaptive.numNodesPerElement() ==
                  fixed.numNodesPerElement() &&
              adaptive.numElements() == fixed.numElements(),
          "Adaptive/static time integration shape mismatch.");
  double maximum = 0.0;
  for (int variable = 0; variable < adaptive.numVars(); ++variable) {
    maximum = std::max(
        maximum,
        (adaptive.var(variable) - fixed.var(variable))
            .cwiseAbs()
            .maxCoeff());
  }
  return maximum;
}

double integrate(const dgsem::AdaptiveAMRState2D& state,
                 const dgsem::OrthonormalLegendre2D& reference,
                 int variable = 0) {
  double integral = 0.0;
  for (int element = 0; element < state.solution().numElements();
       ++element) {
    integral +=
        (reference.weights().array() *
         state.geometry().elements().jacobian.col(element).array() *
         state.solution().var(variable).col(element).array())
            .sum();
  }
  return integral;
}

dgsem::AMRConfig2D config(int maxLevel = 3) {
  dgsem::AMRConfig2D result;
  result.minLevel = 0;
  result.maxLevel = maxLevel;
  result.interval = 1;
  result.adaptInitialCondition = false;
  return result;
}

void testAdaptiveIntegratorsMatchStaticIntegrators() {
  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 2, 2, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.65, -0.3));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D adaptiveSpatial(
      reference, equation, flux, boundary);
  const dgsem::DGSpatialOperator2D staticSpatial(
      reference, rootMesh, equation, flux, boundary);

  dgsem::QuadForest2D forest(4);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             config());
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  const auto initializer = [](double x, double y) {
    const double pi = std::acos(-1.0);
    return 0.7 + std::sin(2.0 * pi * x) +
           0.2 * std::cos(2.0 * pi * y);
  };
  const dgsem::AdaptiveField2D adaptiveInitial =
      adaptiveSpatial.sampleScalar(state, initializer);
  const dgsem::Field2D staticInitial =
      staticSpatial.sampleScalar(initializer);
  constexpr double time = 0.17;
  constexpr double dt = 1.0e-3;

  const auto compareStep = [&](const auto& staticIntegrator,
                               const auto& adaptiveIntegrator,
                               const char* message) {
    dgsem::Field2D fixed = staticInitial;
    dgsem::AdaptiveField2D adaptive = adaptiveInitial;
    staticIntegrator.stepHyperbolic(staticSpatial, fixed, time, dt);
    adaptiveIntegrator.stepHyperbolic(
        adaptiveSpatial, adaptive, state.geometry(), state.connectivity(),
        time, dt);
    require(maxDifference(adaptive, fixed) < 3.0e-13, message);
  };

  compareStep(dgsem::RK1Integrator2D(),
              dgsem::AdaptiveRK1Integrator2D(),
              "Adaptive RK1 must match static RK1 on the root mesh.");
  compareStep(dgsem::RK4Integrator2D(),
              dgsem::AdaptiveRK4Integrator2D(),
              "Adaptive RK4 must match static RK4 on the root mesh.");
  compareStep(dgsem::SSPRK3Integrator2D(),
              dgsem::AdaptiveSSPRK3Integrator2D(),
              "Adaptive SSPRK3 must match static SSPRK3 on the root mesh.");
  compareStep(dgsem::SSPRK54Integrator2D(),
              dgsem::AdaptiveSSPRK54Integrator2D(),
              "Adaptive SSPRK54 must match static SSPRK54 on the root mesh.");
  compareStep(
      dgsem::CarpenterKennedy2N54Integrator2D(),
      dgsem::AdaptiveCarpenterKennedy2N54Integrator2D(),
      "Adaptive Carpenter--Kennedy 2N54 must match the static Trixi-style "
      "integrator on the root mesh.");
}

void testAdaptiveCflTracksLeafScale() {
  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.8, -0.25));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D adaptiveSpatial(
      reference, equation, flux, boundary);
  const dgsem::DGSpatialOperator2D staticSpatial(
      reference, rootMesh, equation, flux, boundary);
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             config(2));

  dgsem::QuadForest2D rootForest(1);
  dgsem::AdaptiveField2D rootEmpty(1, reference.numNodes(), rootForest);
  dgsem::AdaptiveAMRState2D rootState = transaction.createInitialState(
      rootForest, std::move(rootEmpty));
  rootState.solution() = adaptiveSpatial.sampleScalar(
      rootState, [](double, double) { return 1.0; });

  dgsem::QuadForest2D fineForest(1);
  fineForest.refineUniformly(1);
  dgsem::AdaptiveField2D fineEmpty(1, reference.numNodes(), fineForest);
  dgsem::AdaptiveAMRState2D fineState = transaction.createInitialState(
      fineForest, std::move(fineEmpty));
  fineState.solution() = adaptiveSpatial.sampleScalar(
      fineState, [](double, double) { return 1.0; });

  constexpr double cfl = 0.7;
  const double adaptiveRootDt =
      adaptiveSpatial.estimateHyperbolicDt(rootState, cfl);
  const dgsem::Field2D staticState = staticSpatial.sampleScalar(
      [](double, double) { return 1.0; });
  const double staticRootDt =
      staticSpatial.estimateHyperbolicDt(staticState, cfl);
  const double fineDt =
      adaptiveSpatial.estimateHyperbolicDt(fineState, cfl);
  requireNear(adaptiveRootDt, staticRootDt, 2.0e-15,
              "Adaptive CFL must match static CFL on the root mesh.");
  requireNear(fineDt, 0.5 * adaptiveRootDt, 2.0e-15,
              "Uniform level-one refinement must halve the hyperbolic CFL "
              "step.");

  auto zeroEquation =
      std::make_shared<dgsem::LinearAdvectionEquation2D>(
          Eigen::Vector2d::Zero());
  const dgsem::AdaptiveDGSpatialOperator2D zeroSpatial(
      reference, zeroEquation, flux, boundary);
  require(std::isinf(zeroSpatial.estimateHyperbolicDt(rootState, cfl)),
          "A zero-speed adaptive equation should have an infinite CFL "
          "limit.");
}

void testInitialAdaptationIteratesUntilStable() {
  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.5, -0.1));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  dgsem::AMRConfig2D amrConfig = config(2);
  amrConfig.adaptInitialCondition = true;
  amrConfig.adaptInitialConditionOnlyRefine = true;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig);
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(
      state, [](double, double) { return 1.25; });

  dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>());
  const auto refineToMaximum = [](
                                   const dgsem::AdaptiveAMRState2D& current,
                                   double time,
                                   std::size_t acceptedSteps) {
    require(time == 0.0 && acceptedSteps == 0,
            "Initial AMR controller context is inconsistent.");
    std::vector<dgsem::AMRDecision> decisions(
        static_cast<std::size_t>(current.solution().numElements()),
        dgsem::AMRDecision::kKeep);
    for (int element = 0; element < current.solution().numElements();
         ++element) {
      if (current.solution().layout().cell(element).level() < 2) {
        decisions[static_cast<std::size_t>(element)] =
            dgsem::AMRDecision::kRefine;
      }
    }
    return decisions;
  };
  std::vector<dgsem::AdaptiveAMRCycleObservation2D> amrObservations;
  std::vector<std::size_t> observedLeafCounts;
  dgsem::AdaptiveHyperbolicSolveCallbacks2D callbacks;
  callbacks.amrObserver =
      [&](const dgsem::AdaptiveAMRState2D& current,
          const dgsem::AdaptiveAMRCycleObservation2D& observation) {
        amrObservations.push_back(observation);
        observedLeafCounts.push_back(current.forest().numLeaves());
      };
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.0, 1.0e-2,
                             &transaction, refineToMaximum, callbacks);
  require(statistics.acceptedSteps == 0 &&
              statistics.initialAdaptationCycles == 3 &&
              statistics.controllerEvaluations == 3 &&
              statistics.meshChangingAdaptationCycles == 2 &&
              statistics.amrObserverEvaluations == 3 &&
              statistics.totalRequestedRefinedParentOperations == 5 &&
              statistics.initialAdaptationConverged &&
              statistics.meshRevisionBefore == 0 &&
              statistics.meshRevisionAfter == 2 &&
              state.forest().numLeaves() == 16 &&
              state.forest().minimumLeafLevel() == 2 &&
              state.forest().maximumLeafLevel() == 2,
          "Initial AMR must repeat until the controller no longer changes "
          "the mesh.");
  require(amrObservations.size() == 3 &&
              observedLeafCounts ==
                  std::vector<std::size_t>({4, 16, 16}) &&
              amrObservations[0].initialCondition &&
              amrObservations[0].controllerEvaluation == 1 &&
              amrObservations[0].executionMode ==
                  dgsem::AMRExecutionMode2D::kRefineOnly &&
              amrObservations[0].result.requestedRefinedParents ==
                  std::vector<dgsem::CellId2D>{
                      dgsem::CellId2D::root(0)} &&
              amrObservations[1].result.requestedRefinedParents.size() ==
                  4 &&
              !amrObservations[2].result.meshChanged() &&
              amrObservations[2].result.requestedRefinedParents.empty(),
          "Initial AMR observer must report every convergence iteration, "
          "including the final no-op cycle.");
}

void testRuntimeAMRUsesAcceptedNonFinalStepsAndConserves() {
  const dgsem::OrthonormalLegendre2D reference(4);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.35, -0.2));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  dgsem::AMRConfig2D amrConfig = config(2);
  amrConfig.interval = 2;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig);
  dgsem::QuadForest2D forest(1);
  const dgsem::CellId2D root = dgsem::CellId2D::root(0);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(state, [](double x, double y) {
    const double pi = std::acos(-1.0);
    return 1.0 + 0.2 * std::sin(2.0 * pi * x) -
           0.1 * std::cos(2.0 * pi * y);
  });
  const double initialMass = integrate(state, reference);

  std::vector<std::size_t> controllerSteps;
  const auto controller = [&](const dgsem::AdaptiveAMRState2D& current,
                              double time,
                              std::size_t acceptedSteps) {
    require(time > 0.0,
            "Runtime AMR must be called after an accepted time step.");
    controllerSteps.push_back(acceptedSteps);
    const dgsem::AMRDecision decision =
        acceptedSteps == 4 ? dgsem::AMRDecision::kCoarsen
                           : dgsem::AMRDecision::kRefine;
    return std::vector<dgsem::AMRDecision>(
        static_cast<std::size_t>(current.solution().numElements()),
        decision);
  };

  dgsem::AdaptiveDGSolver2D solver(
      spatial,
      std::make_shared<dgsem::AdaptiveCarpenterKennedy2N54Integrator2D>());
  std::vector<dgsem::AdaptiveAMRCycleObservation2D> amrObservations;
  std::vector<std::size_t> amrObservedLeafCounts;
  dgsem::AdaptiveHyperbolicSolveCallbacks2D callbacks;
  callbacks.amrObserver =
      [&](const dgsem::AdaptiveAMRState2D& current,
          const dgsem::AdaptiveAMRCycleObservation2D& observation) {
        amrObservations.push_back(observation);
        amrObservedLeafCounts.push_back(current.forest().numLeaves());
        current.solution().validateForest(current.forest());
        current.geometry().validateForest(current.forest());
      };
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.08, 0.01,
                             &transaction, controller, callbacks);
  require(statistics.acceptedSteps == 8 &&
              statistics.runtimeAdaptationCycles == 3 &&
              statistics.controllerEvaluations == 3 &&
              statistics.meshChangingAdaptationCycles == 3 &&
              statistics.amrObserverEvaluations == 3 &&
              statistics.totalRequestedRefinedParentOperations == 2 &&
              statistics.totalBalanceRefinedParentOperations == 0 &&
              statistics.totalControllerRequestedCoarsenedLeafOperations ==
                  4 &&
              statistics.totalDelayedCoarsenedLeafOperations == 0 &&
              statistics.totalRequestedCoarsenedLeafOperations == 4 &&
              statistics.totalCandidateCoarsenedParentOperations == 1 &&
              statistics.totalCoarsenedParentOperations == 1 &&
              statistics.totalSkippedCoarsenedParentOperations == 0 &&
              statistics.immediatelyRerefinedParentOperations == 1 &&
              statistics.immediatelyRecoarsenedParentOperations == 1 &&
              controllerSteps == std::vector<std::size_t>({2, 4, 6}),
          "Runtime AMR must use accepted-step intervals and skip the final "
          "time.");
  require(amrObservations.size() == 3 &&
              amrObservedLeafCounts ==
                  std::vector<std::size_t>({4, 1, 4}) &&
              amrObservations[0].acceptedSteps == 2 &&
              amrObservations[0].controllerEvaluation == 1 &&
              !amrObservations[0].initialCondition &&
              amrObservations[0].executionMode ==
                  dgsem::AMRExecutionMode2D::kRefineAndCoarsen &&
              amrObservations[0].result.requestedRefinedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              amrObservations[0].result.coarsenedParents.empty() &&
              amrObservations[0].immediatelyRerefinedParentCount == 0 &&
              amrObservations[0].immediatelyRecoarsenedParentCount == 0 &&
              amrObservations[1].acceptedSteps == 4 &&
              amrObservations[1].controllerEvaluation == 2 &&
              amrObservations[1].result.requestedCoarsenedLeaves.size() ==
                  4 &&
              amrObservations[1].result.candidateCoarsenedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              amrObservations[1].result.coarsenedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              amrObservations[1].immediatelyRerefinedParentCount == 0 &&
              amrObservations[1].immediatelyRecoarsenedParentCount == 1 &&
              amrObservations[2].acceptedSteps == 6 &&
              amrObservations[2].result.requestedRefinedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              amrObservations[2].immediatelyRerefinedParentCount == 1 &&
              amrObservations[2].immediatelyRecoarsenedParentCount == 0,
          "AMR cycle observer must expose exact published refine/coarsen "
          "transactions.");
  require(state.forest().numLeaves() == 4 &&
              state.meshRevision() == 3 &&
              statistics.meshRevisionAfter == 3,
          "Runtime refine/coarsen cycles must publish the expected final "
          "mesh.");
  requireNear(statistics.finalTime, 0.08, 0.0,
              "Adaptive solver must land exactly on tEnd.");
  requireNear(integrate(state, reference), initialMass, 2.0e-11,
              "Adaptive RK evolution plus refine/coarsen transfer must "
              "conserve global mass.");
}

void testRuntimeCoarseningDelayRequiresConsecutiveRequests() {
  const dgsem::OrthonormalLegendre2D reference(2);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d::Zero());
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  dgsem::AMRConfig2D amrConfig = config(1);
  amrConfig.interval = 1;
  amrConfig.coarseningDelay = 3;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig);
  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(
      state, [](double, double) { return 1.0; });

  const auto requestCoarsening = [](
                                     const dgsem::AdaptiveAMRState2D& current,
                                     double,
                                     std::size_t) {
    return std::vector<dgsem::AMRDecision>(
        static_cast<std::size_t>(current.solution().numElements()),
        dgsem::AMRDecision::kCoarsen);
  };
  std::vector<dgsem::AdaptiveAMRCycleObservation2D> observations;
  std::vector<std::size_t> observedLeafCounts;
  dgsem::AdaptiveHyperbolicSolveCallbacks2D callbacks;
  callbacks.amrObserver =
      [&](const dgsem::AdaptiveAMRState2D& current,
          const dgsem::AdaptiveAMRCycleObservation2D& observation) {
        observations.push_back(observation);
        observedLeafCounts.push_back(current.forest().numLeaves());
      };

  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>());
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.04, 0.01,
                             &transaction, requestCoarsening, callbacks);

  require(statistics.acceptedSteps == 4 &&
              statistics.runtimeAdaptationCycles == 3 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.totalControllerRequestedCoarsenedLeafOperations ==
                  12 &&
              statistics.totalDelayedCoarsenedLeafOperations == 8 &&
              statistics.totalRequestedCoarsenedLeafOperations == 4 &&
              statistics.totalCoarsenedParentOperations == 1 &&
              state.forest().numLeaves() == 1,
          "K=3 runtime coarsening must execute on the third consecutive "
          "controller request.");
  require(observations.size() == 3 &&
              observedLeafCounts ==
                  std::vector<std::size_t>({4, 4, 1}) &&
              observations[0].requiredConsecutiveCoarseningRequests == 3 &&
              observations[0].controllerRequestedCoarsenedLeaves.size() ==
                  4 &&
              observations[0].delayedCoarsenedLeaves.size() == 4 &&
              observations[0].result.requestedCoarsenedLeaves.empty() &&
              observations[1].delayedCoarsenedLeaves.size() == 4 &&
              observations[2].delayedCoarsenedLeaves.empty() &&
              observations[2].result.requestedCoarsenedLeaves.size() == 4 &&
              observations[2].result.coarsenedParents ==
                  std::vector<dgsem::CellId2D>{
                      dgsem::CellId2D::root(0)},
          "AMR cycle diagnostics must distinguish controller, delayed, and "
          "executed coarsening requests.");
}

void testInitialCoarseningBypassesRuntimeDelay() {
  const dgsem::OrthonormalLegendre2D reference(2);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d::Zero());
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  dgsem::AMRConfig2D amrConfig = config(1);
  amrConfig.adaptInitialCondition = true;
  amrConfig.adaptInitialConditionOnlyRefine = false;
  amrConfig.coarseningDelay = 3;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig);
  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(
      state, [](double, double) { return 1.0; });

  const auto coarsenToRoot = [](
                                 const dgsem::AdaptiveAMRState2D& current,
                                 double,
                                 std::size_t) {
    std::vector<dgsem::AMRDecision> decisions(
        static_cast<std::size_t>(current.solution().numElements()),
        dgsem::AMRDecision::kKeep);
    for (int element = 0; element < current.solution().numElements();
         ++element) {
      if (!current.solution().layout().cell(element).isRoot()) {
        decisions[static_cast<std::size_t>(element)] =
            dgsem::AMRDecision::kCoarsen;
      }
    }
    return decisions;
  };
  std::vector<dgsem::AdaptiveAMRCycleObservation2D> observations;
  dgsem::AdaptiveHyperbolicSolveCallbacks2D callbacks;
  callbacks.amrObserver =
      [&](const dgsem::AdaptiveAMRState2D&,
          const dgsem::AdaptiveAMRCycleObservation2D& observation) {
        observations.push_back(observation);
      };

  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>());
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.0, 0.01,
                             &transaction, coarsenToRoot, callbacks);

  require(statistics.initialAdaptationCycles == 2 &&
              statistics.initialAdaptationConverged &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.totalControllerRequestedCoarsenedLeafOperations ==
                  4 &&
              statistics.totalDelayedCoarsenedLeafOperations == 0 &&
              statistics.totalCoarsenedParentOperations == 1 &&
              observations.size() == 2 &&
              observations[0].initialCondition &&
              observations[0].delayedCoarsenedLeaves.empty() &&
              observations[0].result.coarsenedParents.size() == 1 &&
              state.forest().numLeaves() == 1,
          "Initial-condition coarsening must bypass the runtime delay so "
          "fixed-point convergence remains valid.");
}

void testCflSolverLoop() {
  const dgsem::OrthonormalLegendre2D reference(2);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.4, 0.1));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             config(1));
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(
      state, [](double, double) { return 2.0; });

  dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveSSPRK3Integrator2D>());
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolicWithCfl(state, 0.2, 0.31, 0.4);
  require(statistics.acceptedSteps >= 1 &&
              statistics.finalTime == 0.31 &&
              state.meshRevision() == 0,
          "Adaptive CFL loop must advance to the requested final time "
          "without requiring AMR.");
  require((state.solution().var(0).array() - 2.0).abs().maxCoeff() <
              2.0e-12,
          "Adaptive CFL time stepping must preserve a periodic constant "
          "state.");
}

void testCallbacksLandOnTimeStopsAndObservePublishedAMRState() {
  const dgsem::OrthonormalLegendre2D reference(2);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.3, -0.1));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  dgsem::AMRConfig2D amrConfig = config(1);
  amrConfig.interval = 2;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig);
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(forest, std::move(empty));
  state.solution() = spatial.sampleScalar(
      state, [](double, double) { return 1.5; });

  const auto controller = [](
                              const dgsem::AdaptiveAMRState2D& current,
                              double,
                              std::size_t acceptedSteps) {
    const dgsem::AMRDecision decision =
        acceptedSteps == 2 ? dgsem::AMRDecision::kRefine
                           : dgsem::AMRDecision::kKeep;
    return std::vector<dgsem::AMRDecision>(
        static_cast<std::size_t>(current.solution().numElements()),
        decision);
  };

  std::vector<dgsem::AdaptiveHyperbolicSolveObservation2D> observations;
  std::vector<std::size_t> observedLeafCounts;
  dgsem::AdaptiveHyperbolicSolveCallbacks2D callbacks;
  callbacks.timeStops = {0.025, 0.055};
  callbacks.observer =
      [&](const dgsem::AdaptiveAMRState2D& current,
          const dgsem::AdaptiveHyperbolicSolveObservation2D& observation) {
        observations.push_back(observation);
        observedLeafCounts.push_back(current.forest().numLeaves());
        current.solution().validateForest(current.forest());
        current.geometry().validateForest(current.forest());
        require(current.connectivity().numCoveredLeafFaces() ==
                    4 * current.forest().numLeaves(),
                "Solve observer must receive a fully published AMR state.");
      };

  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>());
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.07, 0.02,
                             &transaction, controller, callbacks);

  require(statistics.acceptedSteps == 5 &&
              statistics.scheduledTimeStopsReached == 2 &&
              statistics.observerEvaluations == 6 &&
              statistics.runtimeAdaptationCycles == 2 &&
              statistics.meshChangingAdaptationCycles == 1,
          "Solve callback statistics mismatch.");
  require(observations.size() == 6 &&
              observedLeafCounts.size() == observations.size(),
          "Solve observer must run once initially and after every accepted "
          "step.");
  const std::vector<double> expectedTimes{
      0.0, 0.02, 0.025, 0.045, 0.055, 0.07};
  for (std::size_t index = 0; index < observations.size(); ++index) {
    requireNear(observations[index].time, expectedTimes[index], 2.0e-16,
                "Solve observer time mismatch.");
  }
  require(observations.front().initialState &&
              !observations.front().finalState &&
              observations.front().acceptedSteps == 0 &&
              observedLeafCounts.front() == 1,
          "Initial solve observation mismatch.");
  require(observations[2].scheduledTimeStop &&
              observations[2].amrEvaluated &&
              observations[2].meshChanged &&
              observations[2].acceptedSteps == 2 &&
              observedLeafCounts[2] == 4,
          "Time-stop observation must see the state after scheduled AMR.");
  require(observations[4].scheduledTimeStop &&
              observations[4].amrEvaluated &&
              !observations[4].meshChanged &&
              observations[4].acceptedSteps == 4 &&
              observedLeafCounts[4] == 4,
          "A no-op AMR evaluation must be visible to the observer.");
  require(observations.back().finalState &&
              !observations.back().scheduledTimeStop &&
              !observations.back().amrEvaluated &&
              observations.back().acceptedSteps == 5 &&
              observedLeafCounts.back() == 4,
          "Final solve observation mismatch.");
  require((state.solution().var(0).array() - 1.5).abs().maxCoeff() <
              2.0e-12,
          "Time stops and observers must preserve a periodic constant "
          "state.");

  dgsem::AdaptiveHyperbolicSolveCallbacks2D invalidCallbacks;
  invalidCallbacks.timeStops = {0.08, 0.08};
  bool rejectedInvalidTimeStops = false;
  try {
    (void)solver.solveHyperbolic(
        state, 0.07, 0.1, 0.01, nullptr,
        dgsem::AdaptiveAMRControllerFunction2D{}, invalidCallbacks);
  } catch (const std::invalid_argument&) {
    rejectedInvalidTimeStops = true;
  }
  require(rejectedInvalidTimeStops,
          "Solve callbacks must reject non-increasing time stops.");
}

}  // namespace

int main() {
  testAdaptiveIntegratorsMatchStaticIntegrators();
  testAdaptiveCflTracksLeafScale();
  testInitialAdaptationIteratesUntilStable();
  testRuntimeAMRUsesAcceptedNonFinalStepsAndConserves();
  testRuntimeCoarseningDelayRequiresConsecutiveRequests();
  testInitialCoarseningBypassesRuntimeDelay();
  testCflSolverLoop();
  testCallbacksLandOnTimeStopsAndObservePublishedAMRState();
  return 0;
}
