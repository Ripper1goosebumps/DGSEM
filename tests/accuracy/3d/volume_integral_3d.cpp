#include "tests/common/test_utils_3d.hpp"

#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/equations/euler_3d.hpp"
#include "dgsem/field_3d.hpp"
#include "dgsem/operators/volume_integral_3d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kTolerance = 2.0e-12;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

template <typename Function>
dgsem::Field3D sampleScalar(const dgsem::Mesh3D& mesh, Function&& function) {
  dgsem::Field3D field(1, mesh.numNodesPerElement(), mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      field.var(0)(node, element) =
          function(mesh.x()(node, element), mesh.y()(node, element),
                   mesh.z()(node, element));
    }
  }
  return field;
}

dgsem::Field3D constantEulerField(const dgsem::Mesh3D& mesh,
                                  const dgsem::EulerState3D& state) {
  dgsem::Field3D field(5, mesh.numNodesPerElement(), mesh.numElements());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    field.var(variable).setConstant(state(variable));
  }
  return field;
}

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum =
        std::max(maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

void requireVectorNear(const Eigen::VectorXd& value,
                       const Eigen::VectorXd& expected, double tolerance,
                       const char* message) {
  dgsem::test::require(value.size() == expected.size(), message);
  dgsem::test::requireNear((value - expected).norm(), 0.0, tolerance, message);
}

dgsem::EulerState3D rotateState(const Eigen::VectorXd& state,
                                const Eigen::Matrix3d& rotation) {
  dgsem::EulerState3D rotated = state;
  rotated.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex) =
      rotation * state.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex);
  return rotated;
}

void testStandardAndCentralVolumeIntegrals() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(4);
  const dgsem::CartesianHexMesh3D mesh(
      -0.4, 1.6, -1.0, 2.0, 0.2, 4.2, 2, 3, 4, reference);
  const Eigen::Vector3d velocity(0.8, -0.35, 0.6);
  const dgsem::LinearAdvectionEquation3D equation(velocity);
  const dgsem::Field3D state = sampleScalar(
      mesh, [](double x, double y, double z) {
        return 0.7 + x * x * x * x - 0.3 * y * y * y + 0.2 * z * z +
               0.5 * x * y;
      });

  const dgsem::StandardVolumeIntegral3D standard;
  const dgsem::FluxDifferencingVolumeIntegral3D central(
      std::make_shared<dgsem::CentralVolumeFlux3D>());
  require(standard.name() == "StandardVolumeIntegral3D",
          "StandardVolumeIntegral3D name mismatch.");
  require(central.name() ==
              "FluxDifferencingVolumeIntegral3D(CentralVolumeFlux3D)",
          "FluxDifferencingVolumeIntegral3D name mismatch.");

  const dgsem::Field3D standardRhs =
      standard.computeVolumeRHS(reference, mesh, equation, state);
  const dgsem::Field3D centralRhs =
      central.computeVolumeRHS(reference, mesh, equation, state);

  double standardError = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double z = mesh.z()(node, element);
      const double derivativeX = 4.0 * x * x * x + 0.5 * y;
      const double derivativeY = -0.9 * y * y + 0.5 * x;
      const double derivativeZ = 0.4 * z;
      const double exact = -(velocity.x() * derivativeX +
                             velocity.y() * derivativeY +
                             velocity.z() * derivativeZ);
      standardError =
          std::max(standardError,
                   std::abs(standardRhs.var(0)(node, element) - exact));
    }
  }
  requireNear(standardError, 0.0, 8.0e-11,
              "StandardVolumeIntegral3D polynomial derivative mismatch.");
  require(maxAbs(centralRhs - standardRhs) < 8.0e-11,
          "Central flux differencing must match the standard volume "
          "derivative on affine hexahedra.");
}

void testPeriodicConstantStates() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::StandardVolumeIntegral3D standard;
  const dgsem::FluxDifferencingVolumeIntegral3D central;
  const dgsem::LinearAdvectionEquation3D advection(
      Eigen::Vector3d(0.45, -0.2, 0.7));

  const dgsem::CartesianHexMesh3D xPeriodicMesh(
      0.0, 1.0, -0.5, 0.5, 0.2, 1.4, 2, 3, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, false, false});
  const dgsem::Field3D scalarState =
      sampleScalar(xPeriodicMesh, [](double, double, double) { return 1.25; });
  require(maxAbs(standard.computeVolumeRHS(reference, xPeriodicMesh, advection,
                                           scalarState)) < kTolerance,
          "Standard 3D volume integral must preserve a constant scalar on an "
          "x-periodic mesh.");
  require(maxAbs(central.computeVolumeRHS(reference, xPeriodicMesh, advection,
                                          scalarState)) < kTolerance,
          "Central 3D flux differencing must preserve a constant scalar on "
          "an x-periodic mesh.");

  const dgsem::CartesianHexMesh3D fullyPeriodicMesh(
      -1.0, 1.0, -0.8, 1.2, -0.6, 1.4, 2, 2, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::EulerEquation3D euler(1.4);
  const dgsem::EulerState3D freeStream =
      euler.primitiveToConservative(1.2, 0.35, -0.08, 0.17, 1.0);
  const dgsem::Field3D eulerState =
      constantEulerField(fullyPeriodicMesh, freeStream);
  const dgsem::FluxDifferencingVolumeIntegral3D ranocha(
      std::make_shared<dgsem::EulerRanochaFlux3D>());
  require(maxAbs(standard.computeVolumeRHS(reference, fullyPeriodicMesh, euler,
                                           eulerState)) < 4.0e-12,
          "Standard 3D volume integral must preserve an Euler free stream.");
  require(maxAbs(ranocha.computeVolumeRHS(reference, fullyPeriodicMesh, euler,
                                          eulerState)) < 4.0e-12,
          "Ranocha 3D flux differencing must preserve an Euler free stream.");
}

void testEulerRanochaFlux() {
  using dgsem::test::require;

  const dgsem::EulerEquation3D equation(1.4);
  const dgsem::EulerState3D left =
      equation.primitiveToConservative(0.9, -0.3, 0.7, 0.2, 1.1);
  const dgsem::EulerState3D right =
      equation.primitiveToConservative(1.4, 0.2, -0.1, -0.4, 0.8);
  const dgsem::EulerRanochaFlux3D flux;
  require(flux.name() == "EulerRanochaFlux3D",
          "EulerRanochaFlux3D name mismatch.");

  requireVectorNear(flux.fluxX(equation, left, left), equation.fluxX(left),
                    8.0e-13,
                    "Euler Ranocha x-flux must be consistent.");
  requireVectorNear(flux.fluxY(equation, left, left), equation.fluxY(left),
                    8.0e-13,
                    "Euler Ranocha y-flux must be consistent.");
  requireVectorNear(flux.fluxZ(equation, left, left), equation.fluxZ(left),
                    8.0e-13,
                    "Euler Ranocha z-flux must be consistent.");
  requireVectorNear(flux.fluxX(equation, left, right),
                    flux.fluxX(equation, right, left), 8.0e-13,
                    "Euler Ranocha x-flux must be symmetric.");
  requireVectorNear(flux.fluxY(equation, left, right),
                    flux.fluxY(equation, right, left), 8.0e-13,
                    "Euler Ranocha y-flux must be symmetric.");
  requireVectorNear(flux.fluxZ(equation, left, right),
                    flux.fluxZ(equation, right, left), 8.0e-13,
                    "Euler Ranocha z-flux must be symmetric.");

  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0,
              1.0, 0.0, 0.0,
              0.0, 1.0, 0.0;
  const dgsem::EulerState3D rotatedLeft = rotateState(left, rotation);
  const dgsem::EulerState3D rotatedRight = rotateState(right, rotation);
  requireVectorNear(flux.fluxX(equation, rotatedLeft, rotatedRight),
                    rotateState(flux.fluxZ(equation, left, right), rotation),
                    1.0e-12,
                    "Euler Ranocha flux must be rotationally covariant.");

  const dgsem::LinearAdvectionEquation3D advection(
      Eigen::Vector3d(1.0, 0.0, 0.0));
  Eigen::VectorXd scalar(1);
  scalar << 1.0;
  require(throws<std::logic_error>([&] {
            (void)flux.fluxX(advection, scalar, scalar);
          }),
          "EulerRanochaFlux3D should reject non-Euler equations.");
}

void testInputValidation() {
  using dgsem::test::require;

  require(throws<std::invalid_argument>([] {
            const dgsem::FluxDifferencingVolumeIntegral3D invalid(nullptr);
            (void)invalid;
          }),
          "FluxDifferencingVolumeIntegral3D should reject a null flux.");

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::CartesianHexMesh3D mesh(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  const dgsem::LinearAdvectionEquation3D equation(
      Eigen::Vector3d(1.0, 1.0, 1.0));
  const dgsem::StandardVolumeIntegral3D standard;
  const dgsem::Field3D wrongVariables(
      2, reference.numNodes(), mesh.numElements());
  require(throws<std::invalid_argument>([&] {
            (void)standard.computeVolumeRHS(reference, mesh, equation,
                                            wrongVariables);
          }),
          "VolumeIntegral3D should reject a field/equation shape mismatch.");

  const dgsem::OrthonormalLegendre3D wrongReference(3);
  const dgsem::Field3D validState =
      sampleScalar(mesh, [](double, double, double) { return 1.0; });
  require(throws<std::invalid_argument>([&] {
            (void)standard.computeVolumeRHS(wrongReference, mesh, equation,
                                            validState);
          }),
          "VolumeIntegral3D should reject a reference/mesh shape mismatch.");
}

}  // namespace

int main() {
  testStandardAndCentralVolumeIntegrals();
  testPeriodicConstantStates();
  testEulerRanochaFlux();
  testInputValidation();
  return 0;
}
