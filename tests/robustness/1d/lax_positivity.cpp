#include "tests/common/1d/test_utils_1d.hpp"

#include <iostream>
#include <memory>

namespace {

struct PrimitiveState {
  double density = 0.0;
  double velocity = 0.0;
  double pressure = 0.0;
};

constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kDiscontinuity = 0.5;
constexpr double kEndTime = 0.14;
constexpr double kCfl = 0.08;
constexpr int kDegree = 3;
constexpr int kNumElements = 200;

PrimitiveState leftState() { return {0.445, 0.698, 3.528}; }
PrimitiveState rightState() { return {0.5, 0.0, 0.571}; }

Eigen::Vector3d toConservative(const dgsem::EulerEquation1D& equation,
                               const PrimitiveState& state) {
  return equation.primitiveToConservative(state.density, state.velocity, state.pressure);
}

Eigen::Vector3d initialState(const dgsem::EulerEquation1D& equation, double x) {
  return toConservative(equation, x < kDiscontinuity ? leftState() : rightState());
}

}  // namespace

int main() {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, kNumElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto flux = std::make_shared<dgsem::HLLCFlux1D>();
  auto boundary = std::make_shared<dgsem::DirichletHyperbolicBoundary1D>(
      toConservative(*equation, leftState()), toConservative(*equation, rightState()));
  auto limiter = dgsem::test::makeEulerShockLimiterHook();

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh, equation,
                                     flux, boundary);
  auto integrator = std::make_shared<dgsem::SSPRK3Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator, limiter);

  const dgsem::Field1D initial =
      spatial.sample([&](double x) { return initialState(*equation, x); });
  const dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initial, 0.0, kEndTime, kCfl);
  const dgsem::test::EulerExtrema extrema =
      dgsem::test::computeEulerExtrema(*equation, numerical);

  std::cout << "Lax positivity: min density = " << extrema.minDensity
            << ", min pressure = " << extrema.minPressure << "\n";

  dgsem::test::require(extrema.minDensity > 0.30,
                       "Lax positivity regression: minimum density dropped below 0.30.");
  dgsem::test::require(extrema.minPressure > 0.55,
                       "Lax positivity regression: minimum pressure dropped below 0.55.");

  return 0;
}
