#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/quad/unstructured_quad_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/adaptive_solver_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Callable>
void requireThrows(Callable&& callable, const char* message) {
  try {
    callable();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error(message);
}

dgsem::AMRConfig2D amrConfig(int maxLevel = 2) {
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = maxLevel;
  config.interval = 1;
  config.adaptInitialCondition = false;
  return config;
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeTrapezoidMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {2.0, 0.0}, {1.55, 1.2}, {-0.2, 1.0}};
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 2, 3}};
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaries = {
      {0, 3, "copy"}, {1, 2, "copy"}, {0, 1, "copy"},
      {3, 2, "copy"}};
  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaries, reference);
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeDistortedFourRootMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.00, 0.00}, {1.15, 0.08}, {2.25, 0.00},
      {0.12, 0.88}, {1.05, 1.05}, {2.08, 0.82},
      {0.00, 1.78}, {1.02, 1.92}, {2.22, 1.70},
  };
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 4, 3},
      {1, 2, 5, 4},
      {3, 4, 7, 6},
      {4, 5, 8, 7},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaries = {
      {0, 1, "copy"},
      {1, 2, "copy"},
      {2, 5, "copy"},
      {5, 8, "copy"},
      {8, 7, "copy"},
      {7, 6, "copy"},
      {6, 3, "copy"},
      {3, 0, "copy"},
  };
  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaries, reference);
}

class CopyBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override { return "CopyBoundary2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (equation.numVars() < 1) {
      throw std::invalid_argument(
          "CopyBoundary2D requires at least one variable.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)time;
    return interiorState;
  }
};

dgsem::AdaptiveAMRState2D makeState(
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::AMRTransaction2D& transaction, bool refined) {
  dgsem::QuadForest2D forest(1);
  if (refined) {
    forest.refineUniformly(1);
  }
  dgsem::AdaptiveField2D solution(4, reference.numNodes(), forest);
  return transaction.createInitialState(forest, std::move(solution));
}

Eigen::Vector4d nodalState(const dgsem::AdaptiveField2D& state, int node,
                           int element) {
  Eigen::Vector4d result = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

std::array<double, 4> elementIntegrals(
    const dgsem::AdaptiveField2D& state,
    const dgsem::AdaptiveLeafGeometry2D& geometry,
    const dgsem::OrthonormalLegendre2D& reference, int element) {
  std::array<double, 4> result{};
  const Eigen::ArrayXd measure =
      reference.weights().array() *
      geometry.elements().jacobian.col(element).array();
  for (int variable = 0; variable < 4; ++variable) {
    result[static_cast<std::size_t>(variable)] =
        (measure * state.var(variable).col(element).array()).sum();
  }
  return result;
}

std::array<double, 4> globalIntegrals(
    const dgsem::AdaptiveField2D& state,
    const dgsem::AdaptiveLeafGeometry2D& geometry,
    const dgsem::OrthonormalLegendre2D& reference) {
  std::array<double, 4> result{};
  for (int element = 0; element < state.numElements(); ++element) {
    const std::array<double, 4> local =
        elementIntegrals(state, geometry, reference, element);
    for (int variable = 0; variable < 4; ++variable) {
      result[static_cast<std::size_t>(variable)] +=
          local[static_cast<std::size_t>(variable)];
    }
  }
  return result;
}

Eigen::Vector4d elementAverage(
    const dgsem::AdaptiveField2D& state,
    const dgsem::AdaptiveLeafGeometry2D& geometry,
    const dgsem::OrthonormalLegendre2D& reference, int element) {
  const Eigen::ArrayXd measure =
      reference.weights().array() *
      geometry.elements().jacobian.col(element).array();
  Eigen::Vector4d result = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    result(variable) =
        (measure * state.var(variable).col(element).array()).sum() /
        measure.sum();
  }
  return result;
}

double rawPressure(const Eigen::Vector4d& state, double gamma) {
  const double kineticEnergy =
      0.5 * (state(1) * state(1) + state(2) * state(2)) / state(0);
  return (gamma - 1.0) * (state(3) - kineticEnergy);
}

void testPositiveDGNodesWithNegativeMortarInterpolation() {
  constexpr double densityFloor = 1.0e-12;
  constexpr double pressureFloor = 1.0e-12;
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::EulerEquation2D equation(1.4);

  Eigen::MatrixXd coarseFaceState(reference.numFaceNodes(), 4);
  const std::array<double, 4> nodalDensity = {
      0.01, 0.01, 1.0, 0.01};
  for (int node = 0; node < reference.numFaceNodes(); ++node) {
    const Eigen::Vector4d state = equation.primitiveToConservative(
        nodalDensity[static_cast<std::size_t>(node)],
        0.0, 0.0, 1.0);
    require(equation.density(state) > densityFloor &&
                equation.pressure(state) > pressureFloor,
            "Mortar positivity fixture requires admissible DG face nodes.");
    coarseFaceState.row(node) = state.transpose();
  }

  const Eigen::MatrixXd rawMortar =
      transfer.forwardLower() * coarseFaceState;
  require(rawMortar.col(dgsem::EulerEquation2D::kDensityIndex).minCoeff() <
              0.0,
          "Mortar positivity fixture must interpolate a negative density "
          "from positive DG nodes.");

  const Eigen::Vector4d cellAverage =
      equation.primitiveToConservative(1.0, 0.0, 0.0, 1.0);
  dgsem::EulerMortarDiagnosticContext2D context;
  context.rank = 17;
  context.coarseCell = dgsem::CellId2D(9, 6, 2);
  context.coarseFace = 1;
  context.mortarHalf = 0;
  context.stage = "SSPRK54 stage 3 RHS";
  context.time = 0.125;
  context.step = 4321;

  const dgsem::EulerMortarProjectionResult2D limited =
      dgsem::projectAdmissibleEulerMortarState2D(
          equation, transfer.forwardLower(), coarseFaceState,
          cellAverage, context, densityFloor, pressureFloor);
  require(limited.limited && limited.theta >= 0.0 &&
              limited.theta < 1.0,
          "Negative mortar interpolation must scale the coarse face "
          "polynomial toward its cell average.");
  for (int node = 0; node < limited.stateOnMortar.rows(); ++node) {
    const Eigen::Vector4d state =
        limited.stateOnMortar.row(node).transpose();
    require(equation.density(state) >= densityFloor &&
                equation.pressure(state) >= pressureFloor,
            "Limited mortar states must satisfy both Euler floors.");
  }

  Eigen::MatrixXd pressureFaceState(reference.numFaceNodes(), 4);
  const std::array<double, 4> nodalPressure = {
      0.01, 0.01, 1.0, 0.01};
  for (int node = 0; node < reference.numFaceNodes(); ++node) {
    pressureFaceState.row(node) =
        equation
            .primitiveToConservative(
                1.0, 0.0, 0.0,
                nodalPressure[static_cast<std::size_t>(node)])
            .transpose();
  }
  const Eigen::MatrixXd rawPressureMortar =
      transfer.forwardLower() * pressureFaceState;
  require(rawPressure(rawPressureMortar.row(1).transpose(), 1.4) < 0.0,
          "Mortar positivity fixture must also interpolate negative pressure "
          "from positive DG nodes.");
  const dgsem::EulerMortarProjectionResult2D pressureLimited =
      dgsem::projectAdmissibleEulerMortarState2D(
          equation, transfer.forwardLower(), pressureFaceState,
          cellAverage, context, densityFloor, pressureFloor);
  require(pressureLimited.limited && pressureLimited.theta < 1.0,
          "Negative mortar pressure must activate coarse-face scaling.");
  for (int node = 0; node < pressureLimited.stateOnMortar.rows(); ++node) {
    const Eigen::Vector4d state =
        pressureLimited.stateOnMortar.row(node).transpose();
    require(equation.density(state) >= densityFloor &&
                equation.pressure(state) >= pressureFloor,
            "Pressure-limited mortar states must be Euler-admissible.");
  }

  const std::string diagnostic =
      dgsem::formatEulerMortarDiagnosticContext2D(context);
  for (const std::string& field :
       {"rank=17", "cell={root=9,level=2,morton=6}", "face=1",
        "mortar-half=0", "stage=SSPRK54 stage 3 RHS", "time=0.125",
        "step=4321"}) {
    require(diagnostic.find(field) != std::string::npos,
            "Euler mortar diagnostic must contain every localization field.");
  }

  bool caughtDiagnostic = false;
  try {
    Eigen::Vector4d invalidAverage = cellAverage;
    invalidAverage(dgsem::EulerEquation2D::kDensityIndex) = -1.0;
    (void)dgsem::projectAdmissibleEulerMortarState2D(
        equation, transfer.forwardLower(), coarseFaceState,
        invalidAverage, context, densityFloor, pressureFloor);
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    caughtDiagnostic =
        message.find("rank=17") != std::string::npos &&
        message.find("cell={root=9,level=2,morton=6}") !=
            std::string::npos &&
        message.find("face=1") != std::string::npos &&
        message.find("mortar-half=0") != std::string::npos &&
        message.find("stage=SSPRK54 stage 3 RHS") !=
            std::string::npos &&
        message.find("time=0.125") != std::string::npos &&
        message.find("step=4321") != std::string::npos;
  }
  require(caughtDiagnostic,
          "Euler mortar exceptions must retain complete localization data.");
}

double maxDifference(const dgsem::AdaptiveField2D& lhs,
                     const dgsem::AdaptiveField2D& rhs) {
  require(lhs.layout() == rhs.layout() && lhs.numVars() == rhs.numVars(),
          "Adaptive positivity comparison shape mismatch.");
  double maximum = 0.0;
  for (int variable = 0; variable < lhs.numVars(); ++variable) {
    maximum = std::max(
        maximum,
        (lhs.var(variable) - rhs.var(variable)).cwiseAbs().maxCoeff());
  }
  return maximum;
}

void fillConstantEulerState(dgsem::AdaptiveField2D& state,
                            const Eigen::Vector4d& conservativeState) {
  for (int element = 0; element < state.numElements(); ++element) {
    for (int variable = 0; variable < state.numVars(); ++variable) {
      state.var(variable).col(element).setConstant(
          conservativeState(variable));
    }
  }
}

void fillJointRefinementCase(
    dgsem::AdaptiveAMRState2D& state,
    const dgsem::OrthonormalLegendre2D& reference,
    bool pressureCase) {
  const Eigen::ArrayXd measure =
      reference.weights().array() *
      state.geometry().elements().jacobian.col(0).array();
  const double meanR =
      (measure * reference.rNodes().array()).sum() / measure.sum();
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double centeredR = reference.rNodes()(node) - meanR;
    state.solution().var(0)(node, 0) =
        pressureCase ? 1.0 : 1.0 + 4.0 * centeredR;
    state.solution().var(1)(node, 0) =
        pressureCase ? 8.0 * centeredR : 0.0;
    state.solution().var(2)(node, 0) = 0.0;
    state.solution().var(3)(node, 0) = 2.5;
  }
}

std::vector<dgsem::AMRDecision> refineRootThenKeep(
    const dgsem::AdaptiveAMRState2D& current, double,
    std::size_t) {
  return std::vector<dgsem::AMRDecision>(
      static_cast<std::size_t>(current.solution().numElements()),
      current.forest().maximumLeafLevel() == 0
          ? dgsem::AMRDecision::kRefine
          : dgsem::AMRDecision::kKeep);
}

void testCurvedLeafLimiterIsAdmissibleAndConservative() {
  constexpr double gamma = 1.4;
  constexpr double densityFloor = 0.1;
  constexpr double pressureFloor = 0.1;
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = makeTrapezoidMesh(reference);
  const dgsem::AMRTransaction2D transaction(
      *rootMesh, reference, amrConfig());
  dgsem::AdaptiveAMRState2D state =
      makeState(reference, transaction, true);

  auto equation = std::make_shared<dgsem::EulerEquation2D>(gamma);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  const Eigen::Vector4d freeStream =
      equation->primitiveToConservative(1.0, 0.2, -0.1, 1.0);
  fillConstantEulerState(state.solution(), freeStream);
  const dgsem::AdaptiveField2D unchanged = state.solution();
  const dgsem::AdaptiveEulerPositivityPreservingHook2D hook(
      densityFloor, pressureFloor);
  hook.apply(spatial, state.solution(), state.geometry(),
             state.connectivity());
  require(maxDifference(state.solution(), unchanged) == 0.0,
          "Adaptive positivity hook must leave admissible constants unchanged.");

  const int element = 0;
  const Eigen::Vector4d badState(-0.2, 0.9, -0.35, 0.08);
  for (int variable = 0; variable < 4; ++variable) {
    state.solution().var(variable)(0, element) = badState(variable);
  }
  const std::array<double, 4> integralsBefore = elementIntegrals(
      state.solution(), state.geometry(), reference, element);

  hook.apply(spatial, state.solution(), state.geometry(),
             state.connectivity());

  bool changed = false;
  for (int node = 0; node < state.solution().numNodesPerElement(); ++node) {
    const Eigen::Vector4d value = nodalState(state.solution(), node, element);
    require(equation->density(value) >= densityFloor,
            "Adaptive positivity hook must enforce the density floor.");
    require(equation->pressure(value) >= pressureFloor,
            "Adaptive positivity hook must enforce the pressure floor.");
    changed = changed ||
              (value - nodalState(unchanged, node, element)).norm() > 0.0;
  }
  require(changed, "Adaptive positivity hook must modify an invalid state.");

  const std::array<double, 4> integralsAfter = elementIntegrals(
      state.solution(), state.geometry(), reference, element);
  for (int variable = 0; variable < 4; ++variable) {
    const double scale =
        std::max(1.0, std::abs(integralsBefore[static_cast<std::size_t>(
                          variable)]));
    require(std::abs(integralsAfter[static_cast<std::size_t>(variable)] -
                     integralsBefore[static_cast<std::size_t>(variable)]) <
                2.0e-13 * scale,
            "Adaptive positivity hook must conserve each Jacobian-weighted "
            "cell integral.");
  }
}

void testValidationAndEquationType() {
  requireThrows<std::invalid_argument>(
      [] {
        dgsem::AdaptiveEulerPositivityPreservingHook2D hook(
            std::numeric_limits<double>::quiet_NaN(), 1.0e-12);
        (void)hook;
      },
      "Adaptive positivity hook must reject non-finite floors.");

  const dgsem::OrthonormalLegendre2D reference(2);
  const auto rootMesh = makeTrapezoidMesh(reference);
  const dgsem::AMRTransaction2D transaction(
      *rootMesh, reference, amrConfig());
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D scalarState(1, reference.numNodes(), forest);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, std::move(scalarState));
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(1.0, 0.0));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AdaptiveEulerPositivityPreservingHook2D hook;
  requireThrows<std::logic_error>(
      [&] {
        hook.apply(spatial, state.solution(), state.geometry(),
                   state.connectivity());
      },
      "Adaptive Euler positivity hook must reject non-Euler equations.");
}

void testPostAdaptationHookIntegration() {
  constexpr double densityFloor = 1.0e-3;
  constexpr double pressureFloor = 1.0e-3;
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = makeTrapezoidMesh(reference);
  dgsem::AMRConfig2D config = amrConfig(1);
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference, config);

  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D initial(4, reference.numNodes(), forest);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  const Eigen::Vector4d freeStream =
      equation->primitiveToConservative(1.0, 0.15, -0.05, 1.0);
  fillConstantEulerState(initial, freeStream);
  const Eigen::Vector4d badState(-0.02, 0.35, 0.0, 0.04);
  for (int variable = 0; variable < 4; ++variable) {
    initial.var(variable)(0, 0) = badState(variable);
  }
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, std::move(initial));

  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  auto positivity =
      std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
          densityFloor, pressureFloor);
  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>(),
      positivity);
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(state, 0.0, 0.0, 1.0e-3,
                             &transaction, refineRootThenKeep);
  require(statistics.initialAdaptationCycles == 2 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              state.solution().numElements() == 4,
          "Adaptive solver must execute the positivity hook after initial "
          "AMR transfer.");
  for (int element = 0; element < state.solution().numElements(); ++element) {
    for (int node = 0; node < state.solution().numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = nodalState(state.solution(), node, element);
      require(equation->density(value) >= densityFloor &&
                  equation->pressure(value) >= pressureFloor,
              "Post-AMR positivity hook must publish only admissible leaf "
              "states.");
    }
  }
}

void testTrixiJointChildLimiterUsesOldParentMean() {
  constexpr double gamma = 1.4;
  constexpr double densityFloor = 1.0e-2;
  constexpr double pressureFloor = 1.0e-2;
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = makeTrapezoidMesh(reference);
  dgsem::AMRConfig2D config = amrConfig(1);
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference, config);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(gamma);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);

  for (const bool pressureCase : {false, true}) {
    dgsem::QuadForest2D baselineForest(1);
    dgsem::AdaptiveField2D baselineInitial(
        4, reference.numNodes(), baselineForest);
    dgsem::AdaptiveAMRState2D baseline = transaction.createInitialState(
        baselineForest, std::move(baselineInitial));
    fillJointRefinementCase(baseline, reference, pressureCase);
    const Eigen::Vector4d oldParentMean =
        elementAverage(baseline.solution(), baseline.geometry(), reference, 0);
    require(std::abs(oldParentMean(0) - 1.0) < 2.0e-14 &&
                std::abs(oldParentMean(1)) < 2.0e-14 &&
                rawPressure(oldParentMean, gamma) > pressureFloor,
            "Joint AMR positivity test requires an admissible old parent "
            "mean.");
    (void)transaction.adapt(
        baseline, {dgsem::AMRDecision::kRefine},
        dgsem::AMRExecutionMode2D::kRefineOnly);

    double minimumChildMeanDensity =
        std::numeric_limits<double>::infinity();
    double minimumChildMeanPressure =
        std::numeric_limits<double>::infinity();
    for (int element = 0; element < baseline.solution().numElements();
         ++element) {
      const Eigen::Vector4d mean = elementAverage(
          baseline.solution(), baseline.geometry(), reference, element);
      minimumChildMeanDensity = std::min(minimumChildMeanDensity, mean(0));
      minimumChildMeanPressure =
          std::min(minimumChildMeanPressure, rawPressure(mean, gamma));
    }
    require(pressureCase ? minimumChildMeanPressure <= pressureFloor
                         : minimumChildMeanDensity <= densityFloor,
            "The unmodified AMR transfer must expose an inadmissible child "
            "mean for this joint-limiter regression.");

    dgsem::QuadForest2D limitedForest(1);
    dgsem::AdaptiveField2D limitedInitial(
        4, reference.numNodes(), limitedForest);
    dgsem::AdaptiveAMRState2D limited = transaction.createInitialState(
        limitedForest, std::move(limitedInitial));
    fillJointRefinementCase(limited, reference, pressureCase);
    const std::array<double, 4> integralsBefore = globalIntegrals(
        limited.solution(), limited.geometry(), reference);
    auto positivity =
        std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
            densityFloor, pressureFloor);
    const dgsem::AdaptiveDGSolver2D solver(
        spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>(),
        positivity);
    const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
        solver.solveHyperbolic(limited, 0.0, 0.0, 1.0e-3,
                               &transaction, refineRootThenKeep);
    require(statistics.meshChangingAdaptationCycles == 1 &&
                limited.solution().numElements() == 4,
            "Joint AMR positivity limiter must publish one refined family.");
    for (int element = 0; element < limited.solution().numElements();
         ++element) {
      for (int node = 0; node < limited.solution().numNodesPerElement();
           ++node) {
        const Eigen::Vector4d value =
            nodalState(limited.solution(), node, element);
        require(equation->density(value) >= densityFloor &&
                    equation->pressure(value) >= pressureFloor,
                "Joint child limiter must make every child node "
                "Euler-admissible.");
      }
    }
    const std::array<double, 4> integralsAfter = globalIntegrals(
        limited.solution(), limited.geometry(), reference);
    for (int variable = 0; variable < 4; ++variable) {
      const std::size_t index = static_cast<std::size_t>(variable);
      const double scale = std::max(1.0, std::abs(integralsBefore[index]));
      require(std::abs(integralsAfter[index] - integralsBefore[index]) <
                  3.0e-12 * scale,
              "Joint child limiter must conserve every parent-family "
              "physical integral.");
    }
  }
}

void testFailedTransferLimiterRollsBackTransaction() {
  constexpr double densityFloor = 1.0e-3;
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = makeTrapezoidMesh(reference);
  dgsem::AMRConfig2D config = amrConfig(1);
  config.adaptInitialCondition = true;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference, config);
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D initial(4, reference.numNodes(), forest);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  fillConstantEulerState(
      initial,
      equation->primitiveToConservative(0.5 * densityFloor, 0.0, 0.0, 1.0));
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, std::move(initial));
  const dgsem::AdaptiveField2D solutionBefore = state.solution();

  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>(),
      std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
          densityFloor, 1.0e-3));
  requireThrows<std::runtime_error>(
      [&] {
        (void)solver.solveHyperbolic(state, 0.0, 0.0, 1.0e-3,
                                     &transaction, refineRootThenKeep);
      },
      "An inadmissible old parent mean must fail the AMR transfer limiter.");
  require(state.meshRevision() == 0 && state.forest().numLeaves() == 1 &&
              maxDifference(state.solution(), solutionBefore) == 0.0,
          "A failed AMR transfer limiter must roll back forest, revision and "
          "solution atomically.");
}

void fillCoarseningCase(dgsem::AdaptiveAMRState2D& state) {
  require(state.solution().numElements() == 4,
          "Coarsening positivity test requires four children.");
  for (int element = 0; element < state.solution().numElements(); ++element) {
    const double density = element == 0 ? 2.0e-2 : 100.0;
    state.solution().var(0).col(element).setConstant(density);
    state.solution().var(1).col(element).setZero();
    state.solution().var(2).col(element).setZero();
    state.solution().var(3).col(element).setConstant(2.5);
  }
}

std::vector<dgsem::AMRDecision> coarsenChildrenThenKeep(
    const dgsem::AdaptiveAMRState2D& current, double,
    std::size_t) {
  return std::vector<dgsem::AMRDecision>(
      static_cast<std::size_t>(current.solution().numElements()),
      current.forest().minimumLeafLevel() == 1
          ? dgsem::AMRDecision::kCoarsen
          : dgsem::AMRDecision::kKeep);
}

void testCoarsenedParentUsesTransferredMean() {
  constexpr double densityFloor = 1.0e-2;
  constexpr double pressureFloor = 1.0e-2;
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = makeTrapezoidMesh(reference);
  dgsem::AMRConfig2D config = amrConfig(1);
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = false;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference, config);

  dgsem::QuadForest2D baselineForest(1);
  baselineForest.refineUniformly(1);
  dgsem::AdaptiveField2D baselineInitial(
      4, reference.numNodes(), baselineForest);
  dgsem::AdaptiveAMRState2D baseline = transaction.createInitialState(
      baselineForest, std::move(baselineInitial));
  fillCoarseningCase(baseline);
  (void)transaction.adapt(
      baseline,
      std::vector<dgsem::AMRDecision>(4,
                                     dgsem::AMRDecision::kCoarsen));
  require(baseline.solution().var(0).minCoeff() < densityFloor,
          "The unmodified coarsening transfer must create a density "
          "undershoot for this regression.");

  dgsem::QuadForest2D limitedForest(1);
  limitedForest.refineUniformly(1);
  dgsem::AdaptiveField2D limitedInitial(
      4, reference.numNodes(), limitedForest);
  dgsem::AdaptiveAMRState2D limited = transaction.createInitialState(
      limitedForest, std::move(limitedInitial));
  fillCoarseningCase(limited);
  const std::array<double, 4> integralsBefore = globalIntegrals(
      limited.solution(), limited.geometry(), reference);

  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>(),
      std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
          densityFloor, pressureFloor));
  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolic(limited, 0.0, 0.0, 1.0e-3,
                             &transaction, coarsenChildrenThenKeep);
  require(statistics.meshChangingAdaptationCycles == 1 &&
              limited.solution().numElements() == 1,
          "AMR positivity limiter must process the newly coarsened parent.");
  for (int node = 0; node < limited.solution().numNodesPerElement(); ++node) {
    const Eigen::Vector4d value = nodalState(limited.solution(), node, 0);
    require(equation->density(value) >= densityFloor &&
                equation->pressure(value) >= pressureFloor,
            "Coarsened-parent limiter must make every node admissible.");
  }
  const std::array<double, 4> integralsAfter = globalIntegrals(
      limited.solution(), limited.geometry(), reference);
  for (int variable = 0; variable < 4; ++variable) {
    const std::size_t index = static_cast<std::size_t>(variable);
    const double scale = std::max(1.0, std::abs(integralsBefore[index]));
    require(std::abs(integralsAfter[index] - integralsBefore[index]) <
                3.0e-12 * scale,
            "Coarsened-parent limiter must conserve each physical "
            "integral.");
  }
}

void testUnstructuredQuadEulerAMRRegression() {
  constexpr double densityFloor = 1.0e-12;
  constexpr double pressureFloor = 1.0e-12;
  const dgsem::OrthonormalLegendre2D reference(2);
  const auto rootMesh = makeDistortedFourRootMesh(reference);

  dgsem::AMRConfig2D config = amrConfig(1);
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference, config);

  dgsem::QuadForest2D forest(4);
  dgsem::AdaptiveField2D initial(4, reference.numNodes(), forest);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  const Eigen::Vector4d freeStream =
      equation->primitiveToConservative(1.0, 0.25, -0.10, 1.0);
  fillConstantEulerState(initial, freeStream);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, std::move(initial));
  const std::array<double, 4> integralsBefore = globalIntegrals(
      state.solution(), state.geometry(), reference);

  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundary->registerBoundary("copy", std::make_shared<CopyBoundary2D>());
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveSSPRK3Integrator2D>(),
      std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
          densityFloor, pressureFloor));

  const auto refineOneRoot = [](
                                 const dgsem::AdaptiveAMRState2D& current,
                                 double, std::size_t) {
    std::vector<dgsem::AMRDecision> decisions(
        static_cast<std::size_t>(current.solution().numElements()),
        dgsem::AMRDecision::kKeep);
    if (current.forest().maximumLeafLevel() == 0) {
      decisions[static_cast<std::size_t>(current.solution().elementIndex(
          dgsem::CellId2D::root(1)))] = dgsem::AMRDecision::kRefine;
    }
    return decisions;
  };

  const dgsem::AdaptiveHyperbolicSolveStatistics2D statistics =
      solver.solveHyperbolicWithCfl(state, 0.0, 0.02, 0.1,
                                    &transaction, refineOneRoot);

  require(statistics.initialAdaptationConverged &&
              statistics.initialAdaptationCycles == 2 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.acceptedSteps >= 1 &&
              statistics.finalTime == 0.02,
          "Unstructured Euler AMR solve-loop statistics mismatch.");
  require(state.forest().numLeaves() == 7 &&
              state.meshRevision() == 1,
          "Refining one of four unstructured roots must publish seven "
          "stable-ID leaves.");
  require(state.connectivity().mortars.size() == 2 &&
              state.connectivity().boundaryFaces.size() == 10 &&
              state.connectivity().numCoveredLeafFaces() == 28,
          "Unstructured root refinement must rebuild two coarse-fine "
          "mortars and the inherited boundary faces.");
  for (const dgsem::AdaptiveBoundaryFace2D& face :
       state.connectivity().boundaryFaces) {
    require(face.boundaryName == "copy",
            "Refined unstructured boundary faces must inherit their root "
            "boundary name.");
  }
  const dgsem::QuadForestConnectivityBuilder2D connectivityBuilder(
      rootMesh->topology());
  require(connectivityBuilder.isTwoToOneBalanced(state.forest()),
          "The unstructured Euler AMR forest must remain 2:1 balanced.");

  require(state.geometry().elements().jacobian.array().isFinite().all() &&
              state.geometry().elements().jacobian.minCoeff() > 0.0,
          "All refined unstructured quadrilaterals must have positive "
          "finite Jacobians.");
  for (int element = 0; element < state.solution().numElements(); ++element) {
    for (int node = 0; node < state.solution().numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = nodalState(state.solution(), node, element);
      require((value - freeStream).cwiseAbs().maxCoeff() < 3.0e-12,
              "Unstructured Euler AMR and CFL stepping must preserve a "
              "constant free stream.");
      require(equation->density(value) >= densityFloor &&
                  equation->pressure(value) >= pressureFloor,
              "Unstructured Euler AMR must retain positivity at every "
              "refined leaf node.");
    }
  }

  const std::array<double, 4> integralsAfter = globalIntegrals(
      state.solution(), state.geometry(), reference);
  for (int variable = 0; variable < 4; ++variable) {
    const std::size_t index = static_cast<std::size_t>(variable);
    const double scale = std::max(1.0, std::abs(integralsBefore[index]));
    require(std::abs(integralsAfter[index] - integralsBefore[index]) <
                3.0e-12 * scale,
            "Unstructured Euler AMR must conserve every global physical "
            "integral.");
  }
}

}  // namespace

int main() {
  testPositiveDGNodesWithNegativeMortarInterpolation();
  testCurvedLeafLimiterIsAdmissibleAndConservative();
  testValidationAndEquationType();
  testPostAdaptationHookIntegration();
  testTrixiJointChildLimiterUsesOldParentMean();
  testFailedTransferLimiterRollsBackTransaction();
  testCoarsenedParentUsesTransferredMean();
  testUnstructuredQuadEulerAMRRegression();
  return 0;
}
