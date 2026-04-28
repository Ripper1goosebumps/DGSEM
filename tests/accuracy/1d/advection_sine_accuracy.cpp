#include "tests/common/1d/test_utils_1d.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace {

constexpr int kDegree = 4;
constexpr double kXLeft = -0.5;
constexpr double kXRight = 0.5;
constexpr double kSpeed = 1.0;
constexpr double kEndTime = 0.20;
constexpr double kCfl = 0.10;
constexpr int kMode = 5;
const std::vector<int> kMeshSizes = {20, 40, 80};


double sineInitial(double x) {
  const double pi = std::acos(-1.0);
  return std::sin(2.0 * static_cast<double>(kMode) * pi * x);
}

double sineExact(double x, double timeValue) {
  return sineInitial(dgsem::test::wrapPeriodic(x - kSpeed * timeValue, kXLeft, kXRight));
}

double runCase(int numElements) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, numElements);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation>(kSpeed);

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh, equation,
                                     dgsem::BoundaryCondition1D::Periodic());
  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  const dgsem::Field1D initialState = spatial.sampleScalar(sineInitial);
  const dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  const dgsem::Field1D exact = spatial.sampleScalar(
      [&](double x) { return sineExact(x, kEndTime); });
  return dgsem::test::weightedL2Error(spatial, numerical, exact);
}

}  // namespace

int main() {
  std::vector<double> errors;
  errors.reserve(kMeshSizes.size());

  for (int numElements : kMeshSizes) {
    const double error = runCase(numElements);
    std::cout << "advection sine: K = " << numElements << ", error = " << error << "\n";
    errors.push_back(error);
  }

  dgsem::test::require(errors[0] > errors[1] && errors[1] > errors[2],
                       "Advection sine accuracy regression: errors are not strictly decreasing.");

  const double order1 = std::log(errors[0] / errors[1]) /
                        std::log(static_cast<double>(kMeshSizes[1]) /
                                 static_cast<double>(kMeshSizes[0]));
  const double order2 = std::log(errors[1] / errors[2]) /
                        std::log(static_cast<double>(kMeshSizes[2]) /
                                 static_cast<double>(kMeshSizes[1]));

  std::cout << "observed orders: " << order1 << ", " << order2 << "\n";

  dgsem::test::require(order1 > 4.7,
                       "Advection sine accuracy regression: coarse-to-medium order dropped below 4.7.");
  dgsem::test::require(order2 > 4.8,
                       "Advection sine accuracy regression: medium-to-fine order dropped below 4.8.");
  dgsem::test::require(errors.back() < 1.0e-6,
                       "Advection sine accuracy regression: fine-grid error exceeded 1e-6.");

  return 0;
}
