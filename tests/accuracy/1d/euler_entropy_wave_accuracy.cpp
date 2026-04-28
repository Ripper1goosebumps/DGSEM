#include "tests/common/1d/test_utils_1d.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kBackgroundDensity = 1.0;
constexpr double kDensityAmplitude = 0.2;
constexpr double kVelocity = 1.0;
constexpr double kPressure = 1.0;
constexpr double kXLeft = -0.5;
constexpr double kXRight = 0.5;
constexpr double kEndTime = 0.2;
constexpr double kCfl = 0.1;
const std::vector<int> kDegrees = {1, 2, 3, 4};
const std::vector<int> kMeshSizes = {10, 20, 40};


double entropyWaveDensity(double x) {
  const double pi = std::acos(-1.0);
  return kBackgroundDensity + kDensityAmplitude * std::sin(2.0 * pi * x);
}

double exactDensity(double x, double timeValue) {
  const double x0 = dgsem::test::wrapPeriodic(x - kVelocity * timeValue, kXLeft, kXRight);
  return entropyWaveDensity(x0);
}

Eigen::Vector3d exactConservativeState(const dgsem::EulerEquation1D& equation, double x,
                                       double timeValue) {
  return equation.primitiveToConservative(exactDensity(x, timeValue), kVelocity, kPressure);
}

double runCase(int degree, int numElements) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, numElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto flux = std::make_shared<dgsem::HLLCFlux1D>();
  auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary1D>();

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(degree), mesh, equation,
                                     flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  const dgsem::Field1D initialState =
      spatial.sample([&](double x) { return exactConservativeState(*equation, x, 0.0); });
  const dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  const dgsem::Field1D exact = spatial.sample(
      [&](double x) { return exactConservativeState(*equation, x, kEndTime); });
  return dgsem::test::weightedDensityL2Error(spatial, numerical, exact);
}

}  // namespace

int main() {
  for (int degree : kDegrees) {
    std::vector<double> errors;
    errors.reserve(kMeshSizes.size());

    for (int numElements : kMeshSizes) {
      const double error = runCase(degree, numElements);
      std::cout << "entropy wave: N = " << degree << ", K = " << numElements
                << ", error = " << error << "\n";
      errors.push_back(error);
    }

    dgsem::test::require(errors[0] > errors[1] && errors[1] > errors[2],
                         "Euler entropy-wave accuracy regression: errors are not strictly decreasing.");

    const double order = std::log(errors[1] / errors[2]) /
                         std::log(static_cast<double>(kMeshSizes[2]) /
                                  static_cast<double>(kMeshSizes[1]));
    const double expectedOrder = static_cast<double>(degree + 1);
    std::cout << "N = " << degree << " observed order = " << order
              << ", expected ~= " << expectedOrder << "\n";

    dgsem::test::require(order > expectedOrder - 0.25,
                         "Euler entropy-wave accuracy regression: observed order dropped too far below N+1.");
  }

  return 0;
}
