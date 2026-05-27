#include "tests/common/test_utils_2d.hpp"

#include "dgsem/time/2d/time_integrator_2d.hpp"

#include <set>
#include <memory>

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

  return 0;
}
