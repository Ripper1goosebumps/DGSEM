#include "tests/common/test_utils_3d.hpp"

#include "dgsem/boundaries/hyperbolic_boundary_3d.hpp"
#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/fluxes/hyperbolic_numerical_flux_3d.hpp"
#include "dgsem/operators/solver_3d.hpp"
#include "dgsem/operators/spatial_operator_3d.hpp"
#include "dgsem/time/time_integrator_3d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

class CountingHook3D final : public dgsem::HyperbolicStageHook3D {
 public:
  std::string name() const override { return "CountingHook3D"; }

  void apply(const dgsem::DGSpatialOperator3D&,
             dgsem::Field3D&) const override {
    ++count_;
  }

  int count() const noexcept { return count_; }

 private:
  mutable int count_ = 0;
};

class TimeTrackingBoundary3D final
    : public dgsem::HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "TimeTrackingBoundary3D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation3D&) const override {}

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation3D&,
      const dgsem::HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd& interiorState, double time) const override {
    roundedTimes_.insert(
        static_cast<long long>(std::llround(time * kTimeScale)));
    return interiorState;
  }

  bool sawTime(double time) const {
    return roundedTimes_.count(
               static_cast<long long>(std::llround(time * kTimeScale))) > 0;
  }

 private:
  static constexpr double kTimeScale = 1.0e13;
  mutable std::set<long long> roundedTimes_;
};

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

dgsem::DGSpatialOperator3D makePeriodicSpatial(
    const dgsem::OrthonormalLegendre3D& reference) {
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2, 2, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d(0.35, -0.2, 0.15));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  return dgsem::DGSpatialOperator3D(reference, mesh, equation, flux,
                                    boundary);
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry3D>
makeTrackingRegistry(
    const std::shared_ptr<TimeTrackingBoundary3D>& trackingBoundary) {
  auto registry =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  for (const char* boundaryName : {"left", "right", "bottom", "top",
                                   "back", "front"}) {
    registry->registerBoundary(boundaryName, trackingBoundary);
  }
  return registry;
}

template <typename Integrator>
void requireConstantPreservationAndHookCount(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& constantState, const Integrator& integrator,
    const std::string& expectedName, int expectedHookCount) {
  dgsem::test::require(integrator.name() == expectedName,
                       "3D time integrator name mismatch.");
  dgsem::Field3D evolved = constantState;
  const CountingHook3D hook;
  integrator.stepHyperbolic(spatial, evolved, 0.25, 1.0e-3, hook);
  dgsem::test::require(maxAbs(evolved - constantState) < 2.0e-12,
                       "3D time integrator did not preserve a constant "
                       "state.");
  dgsem::test::require(hook.count() == expectedHookCount,
                       "3D time integrator stage-hook count mismatch.");
}

void testIntegratorNamesConstantsAndHooks() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::DGSpatialOperator3D spatial = makePeriodicSpatial(reference);
  const dgsem::Field3D constantState = spatial.sampleScalar(
      [](double, double, double) { return 1.75; });

  requireConstantPreservationAndHookCount(
      spatial, constantState, dgsem::RK1Integrator3D(), "RK1", 1);
  requireConstantPreservationAndHookCount(
      spatial, constantState, dgsem::RK4Integrator3D(), "RK4", 4);
  requireConstantPreservationAndHookCount(
      spatial, constantState, dgsem::SSPRK3Integrator3D(), "SSPRK3", 3);
  requireConstantPreservationAndHookCount(
      spatial, constantState, dgsem::SSPRK54Integrator3D(), "SSPRK54", 5);
  requireConstantPreservationAndHookCount(
      spatial, constantState,
      dgsem::CarpenterKennedy2N54Integrator3D(),
      "CarpenterKennedy2N54", 5);

  dgsem::Field3D invalidState = constantState;
  const dgsem::RK4Integrator3D rk4;
  require(throws<std::invalid_argument>([&] {
            rk4.stepHyperbolic(spatial, invalidState, 0.0);
          }),
          "RK4Integrator3D should reject a non-positive step.");
  require(throws<std::invalid_argument>([&] {
            rk4.stepHyperbolic(
                spatial, invalidState,
                std::numeric_limits<double>::infinity(), 1.0e-3);
          }),
          "RK4Integrator3D should reject non-finite time.");
}

void testBoundaryStageTimes() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d(0.4, -0.15, 0.2));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto trackingBoundary = std::make_shared<TimeTrackingBoundary3D>();
  const auto registry = makeTrackingRegistry(trackingBoundary);
  const dgsem::DGSpatialOperator3D spatial(
      reference, mesh, equation, flux, registry);
  const dgsem::Field3D initial = spatial.sampleScalar(
      [](double x, double y, double z) {
        return 0.8 + x - 0.3 * y + 0.2 * z;
      });
  constexpr double time = 0.25;
  constexpr double dt = 0.1;

  dgsem::Field3D rk4State = initial;
  dgsem::RK4Integrator3D().stepHyperbolic(spatial, rk4State, time, dt);
  require(trackingBoundary->sawTime(time) &&
              trackingBoundary->sawTime(time + 0.5 * dt) &&
              trackingBoundary->sawTime(time + dt),
          "RK4Integrator3D did not pass all stage times to boundaries.");

  dgsem::Field3D ssprkState = initial;
  dgsem::SSPRK54Integrator3D().stepHyperbolic(
      spatial, ssprkState, time, dt);
  constexpr std::array<double, 5> ssprkTimes = {
      0.0, 0.39175222657189, 0.58607968931154,
      0.4745423631214, 0.935010630967653};
  for (double abscissa : ssprkTimes) {
    require(trackingBoundary->sawTime(time + abscissa * dt),
            "SSPRK54Integrator3D did not pass a stage time to boundaries.");
  }

  dgsem::Field3D carpenterKennedyState = initial;
  dgsem::CarpenterKennedy2N54Integrator3D().stepHyperbolic(
      spatial, carpenterKennedyState, time, dt);
  constexpr std::array<double, 5> carpenterKennedyTimes = {
      0.0,
      1432997174477.0 / 9575080441755.0,
      2526269341429.0 / 6820363962896.0,
      2006345519317.0 / 3224310063776.0,
      2802321613138.0 / 2924317926251.0};
  for (double abscissa : carpenterKennedyTimes) {
    require(trackingBoundary->sawTime(time + abscissa * dt),
            "CarpenterKennedy2N54Integrator3D did not pass a stage time to "
            "boundaries.");
  }
}

void testSourceStageTimes() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d::Zero());
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::SourceTermFunction3D source =
      [](const dgsem::HyperbolicEquation3D&, const Eigen::VectorXd&,
         const Eigen::Vector3d&, double time) {
        Eigen::VectorXd value(1);
        value(0) = time;
        return value;
      };
  const dgsem::DGSpatialOperator3D spatial(
      reference, mesh, equation, flux, boundary,
      std::make_shared<dgsem::StandardVolumeIntegral3D>(), source);
  dgsem::Field3D state = spatial.sampleScalar(
      [](double, double, double) { return 1.0; });
  constexpr double time = 0.25;
  constexpr double dt = 0.1;
  dgsem::RK4Integrator3D().stepHyperbolic(spatial, state, time, dt);
  const double expected = 1.0 + time * dt + 0.5 * dt * dt;
  require((state.var(0).array() - expected).abs().maxCoeff() < 3.0e-14,
          "RK4Integrator3D must evaluate the core source at every stage "
          "time.");
}

void testCarpenterKennedyRecurrence() {
  using dgsem::test::require;

  constexpr std::array<double, 5> coefficientsA = {
      0.0,
      567301805773.0 / 1357537059087.0,
      2404267990393.0 / 2016746695238.0,
      3550918686646.0 / 2091501179385.0,
      1275806237668.0 / 842570457699.0};
  constexpr std::array<double, 5> coefficientsB = {
      1432997174477.0 / 9575080441755.0,
      5161836677717.0 / 13612068292357.0,
      1720146321549.0 / 2090206949498.0,
      3134564353537.0 / 4481467310338.0,
      2277821191437.0 / 14882151754819.0};
  constexpr std::array<double, 5> abscissae = {
      0.0,
      1432997174477.0 / 9575080441755.0,
      2526269341429.0 / 6820363962896.0,
      2006345519317.0 / 3224310063776.0,
      2802321613138.0 / 2924317926251.0};
  constexpr double time = 0.125;
  constexpr double dt = 1.0e-3;

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::DGSpatialOperator3D spatial = makePeriodicSpatial(reference);
  const dgsem::Field3D initial = spatial.sampleScalar(
      [](double x, double y, double z) {
        return std::sin(2.0 * kPi * x) +
               0.2 * std::cos(2.0 * kPi * y) -
               0.1 * std::sin(2.0 * kPi * z);
      });

  dgsem::Field3D expected = initial;
  dgsem::Field3D residual = dgsem::Field3D::zerosLike(initial);
  for (std::size_t stage = 0; stage < coefficientsA.size(); ++stage) {
    const dgsem::Field3D rhs = spatial.computeHyperbolicRHS(
        expected, time + abscissae[stage] * dt);
    for (int variable = 0; variable < expected.numVars(); ++variable) {
      residual.var(variable) =
          rhs.var(variable) -
          coefficientsA[stage] * residual.var(variable);
      expected.var(variable) +=
          coefficientsB[stage] * dt * residual.var(variable);
    }
  }

  dgsem::Field3D actual = initial;
  dgsem::CarpenterKennedy2N54Integrator3D().stepHyperbolic(
      spatial, actual, time, dt);
  require(maxAbs(actual - expected) < 1.0e-14,
          "CarpenterKennedy2N54Integrator3D does not match Trixi's 2N "
          "recurrence.");
}

void testSolverFixedAndCflStepping() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::DGSpatialOperator3D spatial = makePeriodicSpatial(reference);
  const dgsem::Field3D constantState = spatial.sampleScalar(
      [](double, double, double) { return 1.3; });

  require(throws<std::invalid_argument>([&] {
            dgsem::DGSolver3D invalid(spatial, {});
            (void)invalid;
          }),
          "DGSolver3D should reject a null time integrator.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSolver3D invalid(
                spatial, std::make_shared<dgsem::RK4Integrator3D>(), {});
            (void)invalid;
          }),
          "DGSolver3D should reject a null stage hook.");

  const auto hook = std::make_shared<CountingHook3D>();
  const dgsem::DGSolver3D solver(
      spatial, std::make_shared<dgsem::SSPRK3Integrator3D>(), hook);
  require(solver.integrator().name() == "SSPRK3" &&
              solver.hyperbolicIntegrator().name() == "SSPRK3" &&
              solver.hyperbolicStageHook().name() == "CountingHook3D",
          "DGSolver3D integrator accessors mismatch.");
  require(solver.hyperbolicEquation().name() == "LinearAdvection3D" &&
              solver.numericalFlux().name() == "Rusanov" &&
              solver.volumeIntegral().name() == "StandardVolumeIntegral3D",
          "DGSolver3D spatial accessors mismatch.");
  require(maxAbs(solver.computeHyperbolicRHS(constantState)) < 3.0e-12,
          "DGSolver3D RHS forwarding mismatch.");

  const dgsem::Field3D fixed = solver.solveHyperbolic(
      constantState, 0.2, 0.203, 1.1e-3);
  require(maxAbs(fixed - constantState) < 3.0e-12,
          "DGSolver3D fixed-step solve did not preserve a constant.");
  const dgsem::Field3D cfl = solver.solveHyperbolicWithCfl(
      constantState, 0.2, 0.203, 0.2);
  require(maxAbs(cfl - constantState) < 3.0e-12,
          "DGSolver3D CFL solve did not preserve a constant.");
  require(hook->count() >= 6,
          "DGSolver3D did not invoke the configured stage hook.");

  require(throws<std::invalid_argument>([&] {
            (void)solver.solveHyperbolic(
                constantState, 1.0, 0.0, 1.0e-3);
          }),
          "DGSolver3D should reject reversed solve times.");
  require(throws<std::invalid_argument>([&] {
            (void)solver.solveHyperbolic(
                constantState, 0.0, 1.0, 0.0);
          }),
          "DGSolver3D should reject non-positive fixed dt.");
  require(throws<std::invalid_argument>([&] {
            (void)solver.solveHyperbolicWithCfl(
                constantState, 0.0, 1.0, 0.0);
          }),
          "DGSolver3D should reject non-positive CFL.");
}

}  // namespace

int main() {
  testIntegratorNamesConstantsAndHooks();
  testBoundaryStageTimes();
  testSourceStageTimes();
  testCarpenterKennedyRecurrence();
  testSolverFixedAndCflStepping();
  return 0;
}
