#include "tests/common/test_utils_2d.hpp"

#include "dgsem/time/2d/time_integrator_2d.hpp"

#include <array>
#include <memory>
#include <set>

namespace {

class CountingHook2D final : public dgsem::HyperbolicStageHook2D {
 public:
  std::string name() const override { return "CountingHook2D"; }

  void apply(const dgsem::DGSpatialOperator2D& spatial,
             dgsem::Field2D& state) const override {
    (void)spatial;
    (void)state;
    ++count_;
  }

  int count() const noexcept { return count_; }

 private:
  mutable int count_ = 0;
};

class TimeTrackingBoundary2D final : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override { return "TimeTrackingBoundary2D"; }

  void validateForEquation(const dgsem::HyperbolicEquation2D& equation) const override {
    if (equation.numVars() < 1) {
      throw std::runtime_error("TimeTrackingBoundary2D expects at least one variable.");
    }
  }

  Eigen::VectorXd exteriorState(const dgsem::HyperbolicEquation2D& equation,
                                const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
                                const Eigen::VectorXd& interiorState,
                                double time) const override {
    (void)equation;
    (void)faceGeometry;
    roundedTimes_.insert(static_cast<long long>(std::llround(time * 1.0e12)));
    return interiorState;
  }

  bool sawTime(double time, double scale = 1.0e12) const {
    return roundedTimes_.count(static_cast<long long>(std::llround(time * scale))) > 0;
  }

 private:
  mutable std::set<long long> roundedTimes_;
};

double maxAbs(const dgsem::Field2D& field, int var = 0) {
  return field.var(var).cwiseAbs().maxCoeff();
}

}  // namespace

int main() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre2D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 6, 5, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  const Eigen::Vector2d velocity(0.7, -0.25);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

  const dgsem::Field2D constantState = spatial.sampleScalar(
      [](double, double) { return 2.5; });

  {
    dgsem::Field2D evolved = constantState;
    dgsem::RK1Integrator2D integrator;
    integrator.stepHyperbolic(spatial, evolved, 1.0e-3);
    const double diff = maxAbs(evolved - constantState);
    require(diff < 1.0e-12,
            "RK1Integrator2D should preserve constant states.");
  }

  {
    dgsem::Field2D evolved = constantState;
    dgsem::RK4Integrator2D integrator;
    integrator.stepHyperbolic(spatial, evolved, 1.0e-3);
    const double diff = maxAbs(evolved - constantState);
    require(diff < 1.0e-12,
            "RK4Integrator2D should preserve constant states.");
  }

  {
    dgsem::Field2D evolved = constantState;
    dgsem::SSPRK3Integrator2D integrator;
    integrator.stepHyperbolic(spatial, evolved, 1.0e-3);
    const double diff = maxAbs(evolved - constantState);
    require(diff < 1.0e-12,
            "SSPRK3Integrator2D should preserve constant states.");
  }

  {
    dgsem::Field2D evolved = constantState;
    dgsem::SSPRK54Integrator2D integrator;
    integrator.stepHyperbolic(spatial, evolved, 1.0e-3);
    const double diff = maxAbs(evolved - constantState);
    require(diff < 1.0e-12,
            "SSPRK54Integrator2D should preserve constant states.");
  }

  {
    dgsem::Field2D evolved = constantState;
    dgsem::CarpenterKennedy2N54Integrator2D integrator;
    integrator.stepHyperbolic(spatial, evolved, 1.0e-3);
    const double diff = maxAbs(evolved - constantState);
    require(diff < 1.0e-12,
            "CarpenterKennedy2N54Integrator2D should preserve constant "
            "states.");
  }

  {
    dgsem::Field2D state = spatial.sampleScalar(
        [](double x, double y) { return x - 2.0 * y; });
    dgsem::RK1Integrator2D integrator;
    const CountingHook2D hook;
    integrator.stepHyperbolic(spatial, state, 1.0e-3, hook);
    require(hook.count() == 1,
            "RK1Integrator2D should trigger the stage hook once.");
  }

  {
    dgsem::Field2D state = spatial.sampleScalar(
        [](double x, double y) { return x + 2.0 * y; });
    dgsem::RK4Integrator2D integrator;
    const CountingHook2D hook;
    integrator.stepHyperbolic(spatial, state, 1.0e-3, hook);
    require(hook.count() == 4,
            "RK4Integrator2D should trigger the stage hook four times.");
  }

  {
    dgsem::Field2D state = spatial.sampleScalar(
        [](double x, double y) { return x - y; });
    dgsem::SSPRK3Integrator2D integrator;
    const CountingHook2D hook;
    integrator.stepHyperbolic(spatial, state, 1.0e-3, hook);
    require(hook.count() == 3,
            "SSPRK3Integrator2D should trigger the stage hook three times.");
  }

  {
    dgsem::Field2D state = spatial.sampleScalar(
        [](double x, double y) { return x + y; });
    dgsem::SSPRK54Integrator2D integrator;
    const CountingHook2D hook;
    integrator.stepHyperbolic(spatial, state, 1.0e-3, hook);
    require(hook.count() == 5,
            "SSPRK54Integrator2D should trigger the stage hook five times.");
  }

  {
    dgsem::Field2D state = spatial.sampleScalar(
        [](double x, double y) { return x - 0.5 * y; });
    dgsem::CarpenterKennedy2N54Integrator2D integrator;
    const CountingHook2D hook;
    integrator.stepHyperbolic(spatial, state, 1.0e-3, hook);
    require(
        hook.count() == 5,
        "CarpenterKennedy2N54Integrator2D should trigger the stage hook "
        "five times.");
  }

  {
    auto trackingBoundary = std::make_shared<TimeTrackingBoundary2D>();
    auto trackingRegistry = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    trackingRegistry->registerBoundary("left", trackingBoundary)
        .registerBoundary("right", trackingBoundary)
        .registerBoundary("bottom", trackingBoundary)
        .registerBoundary("top", trackingBoundary);
    auto nonPeriodicMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 6, 5, reference);
    dgsem::DGSpatialOperator2D nonPeriodicSpatial(reference, nonPeriodicMesh, equation, flux,
                                                  trackingRegistry);
    dgsem::Field2D state = nonPeriodicSpatial.sampleScalar(
        [](double x, double y) { return std::sin(x + y); });
    dgsem::RK4Integrator2D integrator;
    integrator.stepHyperbolic(nonPeriodicSpatial, state, 0.25, 0.1);
    require(trackingBoundary->sawTime(0.25),
            "RK4Integrator2D should pass stage time t to the boundary.");
    require(trackingBoundary->sawTime(0.30),
            "RK4Integrator2D should pass stage time t + 0.5 dt to the boundary.");
    require(trackingBoundary->sawTime(0.35),
            "RK4Integrator2D should pass stage time t + dt to the boundary.");
  }

  {
    auto trackingBoundary = std::make_shared<TimeTrackingBoundary2D>();
    auto trackingRegistry =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    trackingRegistry->registerBoundary("left", trackingBoundary)
        .registerBoundary("right", trackingBoundary)
        .registerBoundary("bottom", trackingBoundary)
        .registerBoundary("top", trackingBoundary);
    auto nonPeriodicMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 6, 5, reference);
    dgsem::DGSpatialOperator2D nonPeriodicSpatial(
        reference, nonPeriodicMesh, equation, flux, trackingRegistry);
    dgsem::Field2D state = nonPeriodicSpatial.sampleScalar(
        [](double x, double y) { return std::sin(x - y); });
    dgsem::SSPRK54Integrator2D integrator;
    constexpr double t = 0.25;
    constexpr double dt = 0.1;
    integrator.stepHyperbolic(nonPeriodicSpatial, state, t, dt);
    require(trackingBoundary->sawTime(t),
            "SSPRK54Integrator2D should pass the initial stage time.");
    require(trackingBoundary->sawTime(t + 0.39175222657189 * dt),
            "SSPRK54Integrator2D should pass the first stage time.");
    require(trackingBoundary->sawTime(t + 0.58607968931154 * dt),
            "SSPRK54Integrator2D should pass the second stage time.");
    require(trackingBoundary->sawTime(t + 0.4745423631214 * dt),
            "SSPRK54Integrator2D should pass the third stage time.");
    require(trackingBoundary->sawTime(t + 0.935010630967653 * dt),
            "SSPRK54Integrator2D should pass the fourth stage time.");
  }

  {
    auto trackingBoundary = std::make_shared<TimeTrackingBoundary2D>();
    auto trackingRegistry =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    trackingRegistry->registerBoundary("left", trackingBoundary)
        .registerBoundary("right", trackingBoundary)
        .registerBoundary("bottom", trackingBoundary)
        .registerBoundary("top", trackingBoundary);
    auto nonPeriodicMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 6, 5, reference);
    dgsem::DGSpatialOperator2D nonPeriodicSpatial(
        reference, nonPeriodicMesh, equation, flux, trackingRegistry);
    dgsem::Field2D state = nonPeriodicSpatial.sampleScalar(
        [](double x, double y) { return std::cos(x + 0.5 * y); });
    dgsem::CarpenterKennedy2N54Integrator2D integrator;
    constexpr double t = 0.25;
    constexpr double dt = 0.1;
    integrator.stepHyperbolic(nonPeriodicSpatial, state, t, dt);

    constexpr std::array<double, 5> stageAbscissae = {
        0.0,
        1432997174477.0 / 9575080441755.0,
        2526269341429.0 / 6820363962896.0,
        2006345519317.0 / 3224310063776.0,
        2802321613138.0 / 2924317926251.0};
    for (double abscissa : stageAbscissae) {
      require(
          trackingBoundary->sawTime(t + abscissa * dt),
          "CarpenterKennedy2N54Integrator2D should pass every Trixi stage "
          "time to the boundary.");
    }
  }

  {
    constexpr std::array<double, 5> a = {
        0.0,
        567301805773.0 / 1357537059087.0,
        2404267990393.0 / 2016746695238.0,
        3550918686646.0 / 2091501179385.0,
        1275806237668.0 / 842570457699.0};
    constexpr std::array<double, 5> b = {
        1432997174477.0 / 9575080441755.0,
        5161836677717.0 / 13612068292357.0,
        1720146321549.0 / 2090206949498.0,
        3134564353537.0 / 4481467310338.0,
        2277821191437.0 / 14882151754819.0};
    constexpr std::array<double, 5> c = {
        0.0,
        1432997174477.0 / 9575080441755.0,
        2526269341429.0 / 6820363962896.0,
        2006345519317.0 / 3224310063776.0,
        2802321613138.0 / 2924317926251.0};
    constexpr double t = 0.125;
    constexpr double dt = 2.5e-3;

    const dgsem::Field2D initial = spatial.sampleScalar(
        [](double x, double y) {
          return std::sin(2.0 * x) + 0.25 * std::cos(3.0 * y);
        });
    dgsem::Field2D expected = initial;
    dgsem::Field2D residual = dgsem::Field2D::zerosLike(initial);
    for (std::size_t stage = 0; stage < a.size(); ++stage) {
      const dgsem::Field2D rhs =
          spatial.computeHyperbolicRHS(expected, t + c[stage] * dt);
      for (int variable = 0; variable < expected.numVars(); ++variable) {
        residual.var(variable) =
            rhs.var(variable) - a[stage] * residual.var(variable);
        expected.var(variable) +=
            b[stage] * dt * residual.var(variable);
      }
    }

    dgsem::Field2D actual = initial;
    dgsem::CarpenterKennedy2N54Integrator2D integrator;
    integrator.stepHyperbolic(spatial, actual, t, dt);
    require(
        maxAbs(actual - expected) < 1.0e-14,
        "CarpenterKennedy2N54Integrator2D should match Trixi's Solution 3 "
        "2N recurrence and rational coefficients.");
  }

  {
    constexpr double finalTime = 0.04;
    const dgsem::Field2D initial = spatial.sampleScalar(
        [](double x, double y) {
          constexpr double pi = 3.14159265358979323846;
          return std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
        });
    const auto evolve = [&](int steps) {
      dgsem::Field2D state = initial;
      const double dt = finalTime / static_cast<double>(steps);
      dgsem::CarpenterKennedy2N54Integrator2D integrator;
      for (int step = 0; step < steps; ++step) {
        integrator.stepHyperbolic(
            spatial, state, static_cast<double>(step) * dt, dt);
      }
      return state;
    };

    const dgsem::Field2D coarse = evolve(2);
    const dgsem::Field2D medium = evolve(4);
    const dgsem::Field2D fine = evolve(8);
    const double coarseDifference = maxAbs(coarse - medium);
    const double fineDifference = maxAbs(medium - fine);
    const double observedOrder =
        std::log(coarseDifference / fineDifference) / std::log(2.0);
    require(
        observedOrder > 3.8,
        "CarpenterKennedy2N54Integrator2D should show fourth-order temporal "
        "self-convergence.");
  }

  return 0;
}
