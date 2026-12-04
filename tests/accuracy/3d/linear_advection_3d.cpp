#include "tests/common/3d/test_utils_3d.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kDegree = 3;
constexpr double kPi = 3.14159265358979323846;
constexpr double kLeft = -1.0;
constexpr double kRight = 1.0;
constexpr double kEndTime = 0.05;
constexpr double kCfl = 0.15;
const Eigen::Vector3d kVelocity(0.7, -0.4, 0.2);

struct CaseResult {
  double rmsL2Error = 0.0;
  double massChange = 0.0;
};

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time) {
  return initialCondition(x - kVelocity(0) * time,
                          y - kVelocity(1) * time,
                          z - kVelocity(2) * time);
}

double weightedIntegral(const dgsem::DGSpatialOperator3D& spatial,
                        const dgsem::Field3D& field) {
  double integral = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      integral += spatial.reference().weights()(node) *
                  spatial.mesh().jacobians()(node, element) *
                  field.var(0)(node, element);
    }
  }
  return integral;
}

CaseResult runCase(int numElementsX, int numElementsY, int numElementsZ) {
  const dgsem::OrthonormalLegendre3D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      kLeft, kRight, kLeft, kRight, kLeft, kRight, numElementsX,
      numElementsY, numElementsZ, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithCfl(initial, 0.0, kEndTime, kCfl);
  const dgsem::Field3D exact = spatial.sampleScalar(
      [](double x, double y, double z) {
        return exactSolution(x, y, z, kEndTime);
      });
  return {solver.variableL2Norm(numerical - exact, 0),
          weightedIntegral(spatial, numerical) -
              weightedIntegral(spatial, initial)};
}

void testAnisotropicClosedLoop() {
  const CaseResult result = runCase(2, 3, 4);
  std::cout << "3D anisotropic advection: K = 2 x 3 x 4, error = "
            << result.rmsL2Error << ", mass change = " << result.massChange
            << '\n';
  dgsem::test::require(std::isfinite(result.rmsL2Error),
                       "3D advection produced a non-finite L2 error.");
  dgsem::test::require(result.rmsL2Error < 3.0e-3,
                       "3D anisotropic advection error exceeded tolerance.");
  dgsem::test::require(std::abs(result.massChange) < 2.0e-12,
                       "3D periodic advection did not conserve mass.");
}

void testSpatialConvergence() {
  constexpr std::array<int, 3> meshSizes = {2, 4, 8};
  std::vector<double> errors;
  errors.reserve(meshSizes.size());
  for (int meshSize : meshSizes) {
    const CaseResult result = runCase(meshSize, meshSize, meshSize);
    errors.push_back(result.rmsL2Error);
    dgsem::test::require(std::abs(result.massChange) < 5.0e-12,
                         "3D convergence case did not conserve mass.");
    std::cout << "3D advection: K = " << meshSize << "^3, error = "
              << result.rmsL2Error << '\n';
  }

  dgsem::test::require(errors[0] > errors[1] && errors[1] > errors[2],
                       "3D advection errors are not strictly decreasing.");
  const double firstOrder = std::log(errors[0] / errors[1]) / std::log(2.0);
  const double secondOrder = std::log(errors[1] / errors[2]) / std::log(2.0);
  std::cout << "3D advection observed orders: " << firstOrder << ", "
            << secondOrder << '\n';
  dgsem::test::require(firstOrder > 2.8,
                       "3D advection coarse-grid order dropped below 2.8.");
  dgsem::test::require(secondOrder > 3.0,
                       "3D advection fine-grid order dropped below 3.0.");
  dgsem::test::require(errors.back() < 4.0e-5,
                       "3D advection fine-grid error exceeded tolerance.");
}

void testSanitizerSmoke() {
  const dgsem::OrthonormalLegendre3D reference(2);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      kLeft, kRight, kLeft, kRight, kLeft, kRight, 2, 3, 4, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  dgsem::Field3D state = spatial.sampleScalar(initialCondition);
  const dgsem::RK1Integrator3D integrator;
  integrator.stepHyperbolic(spatial, state, 0.0, 1.0e-4);
  dgsem::test::require(state.var(0).allFinite(),
                       "3D sanitizer smoke step produced invalid values.");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--sanitizer-smoke") {
    testSanitizerSmoke();
    return 0;
  }
  testAnisotropicClosedLoop();
  testSpatialConvergence();
  return 0;
}
