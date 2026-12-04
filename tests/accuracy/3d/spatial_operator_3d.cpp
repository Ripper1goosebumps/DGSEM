#include "tests/common/test_utils_3d.hpp"

#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/boundaries/euler_boundary_3d.hpp"
#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/equations/euler_3d.hpp"
#include "dgsem/fluxes/hyperbolic_numerical_flux_3d.hpp"
#include "dgsem/operators/spatial_operator_3d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>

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

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

Eigen::VectorXd weightedIntegral(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& field) {
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(field.numVars());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double weight =
          reference.weights()(node) * mesh.jacobians()(node, element);
      for (int variable = 0; variable < field.numVars(); ++variable) {
        integral(variable) +=
            weight * field.var(variable)(node, element);
      }
    }
  }
  return integral;
}

void testSamplingRhsNormAndCfl() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -1.5, 1.5, 0.0, 4.0, 2, 2, 4, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const Eigen::Vector3d velocity(0.7, -0.3, 0.5);
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(velocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);

  require(spatial.numVariables() == 1 && spatial.numElements() == 16,
          "DGSpatialOperator3D configuration accessors mismatch.");
  require(spatial.meshCache().boundaryFaces.empty(),
          "Fully periodic spatial operator should have no physical faces.");
  require(spatial.volumeIntegral().name() == "StandardVolumeIntegral3D" &&
              spatial.surfaceIntegral().name() ==
                  "HyperbolicSurfaceIntegral3D",
          "DGSpatialOperator3D integral accessors mismatch.");

  const dgsem::Field3D constant = spatial.sampleScalar(
      [](double, double, double) { return 2.5; });
  requireNear(spatial.variableL2Norm(constant, 0), 2.5, 2.0e-13,
              "Normalized 3D L2 norm of a constant is incorrect.");
  require(maxAbs(spatial.computeHyperbolicRHS(constant)) < 3.0e-12,
          "DGSpatialOperator3D must preserve a periodic constant state.");

  const dgsem::Field3D smooth = spatial.sampleScalar(
      [](double x, double y, double z) {
        return 0.5 + std::sin(kPi * (x + 1.0)) +
               0.2 * std::cos((2.0 * kPi / 3.0) * (y + 1.5)) -
               0.1 * std::sin(0.5 * kPi * z);
      });
  dgsem::Field3D expected = spatial.volumeIntegral().computeVolumeRHS(
      spatial.reference(), spatial.mesh(), spatial.equation(), smooth);
  spatial.surfaceIntegral().addSurfaceRHS(
      spatial.reference(), spatial.mesh(), spatial.meshCache(),
      spatial.equation(), spatial.numericalFlux(),
      spatial.hyperbolicBoundary(), smooth, expected, 0.375);
  const dgsem::Field3D actual =
      spatial.computeHyperbolicRHS(smooth, 0.375);
  require(maxAbs(actual - expected) < 2.0e-14,
          "DGSpatialOperator3D did not assemble volume and surface RHS "
          "consistently.");
  require(weightedIntegral(reference, *mesh, actual).norm() < 2.0e-12,
          "Periodic DGSpatialOperator3D RHS is not globally conservative.");

  constexpr double cfl = 0.27;
  const double expectedDt =
      cfl /
      (static_cast<double>(reference.numNodes1D()) *
       (std::abs(velocity.x()) / mesh->dx() +
        std::abs(velocity.y()) / mesh->dy() +
        std::abs(velocity.z()) / mesh->dz()));
  requireNear(spatial.estimateHyperbolicDt(constant, cfl), expectedDt,
              3.0e-15,
              "3D CFL estimate does not reduce to the Cartesian formula.");

  auto stationaryEquation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d::Zero());
  dgsem::DGSpatialOperator3D stationarySpatial(
      reference, mesh, stationaryEquation, flux, boundary);
  require(std::isinf(
              stationarySpatial.estimateHyperbolicDt(constant, cfl)),
          "Zero transport speed should produce an infinite CFL limit.");
}

void testEulerFreeStreamWithFluxDifferencing() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 2, 2, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto volume = std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
      std::make_shared<dgsem::EulerRanochaFlux3D>());
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary, volume);
  const dgsem::EulerState3D freeStream =
      equation->primitiveToConservative(1.1, 0.3, -0.12, 0.08, 0.95);
  const dgsem::Field3D state = spatial.sample(
      [&](double, double, double) { return freeStream; });
  require(maxAbs(spatial.computeHyperbolicRHS(state)) < 8.0e-12,
          "Flux-differencing DGSpatialOperator3D must preserve an Euler "
          "free stream.");
  require(throws<std::logic_error>([&] {
            (void)spatial.sampleScalar(
                [](double, double, double) { return 1.0; });
          }),
          "sampleScalar should reject a system of equations.");
}

void testSourceTermInterface() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 2.0, -1.0, 1.0, 0.0, 3.0, 2, 2, 3, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d::Zero());
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::SourceTermFunction3D sourceTerm =
      [](const dgsem::HyperbolicEquation3D& equation,
         const Eigen::VectorXd& state, const Eigen::Vector3d& coordinate,
         double time) {
        dgsem::test::require(equation.name() == "LinearAdvection3D",
                             "3D source callback equation mismatch.");
        Eigen::VectorXd source(1);
        source(0) = 2.0 * state(0) + coordinate.x() -
                    0.5 * coordinate.y() + 0.25 * coordinate.z() + time;
        return source;
      };
  dgsem::DGSpatialOperator3D spatial(
      reference, mesh, equation, flux, boundary,
      std::make_shared<dgsem::StandardVolumeIntegral3D>(), sourceTerm);
  const dgsem::Field3D state = spatial.sampleScalar(
      [](double, double, double) { return 1.25; });
  constexpr double time = 0.4;
  const dgsem::Field3D source = spatial.evaluateSourceTerm(state, time);
  const dgsem::Field3D rhs = spatial.computeHyperbolicRHS(state, time);
  require(spatial.hasSourceTerm(),
          "DGSpatialOperator3D should report its source term.");
  require(maxAbs(rhs - source) < 2.0e-13,
          "DGSpatialOperator3D must add the pointwise source exactly once.");
  const Eigen::VectorXd expectedIntegral =
      weightedIntegral(reference, *mesh, source);
  requireNear((spatial.localSourceIntegral(state, time) -
               expectedIntegral).norm(),
              0.0, 2.0e-13,
              "DGSpatialOperator3D local source integral mismatch.");

  dgsem::DGSpatialOperator3D homogeneous(
      reference, mesh, equation, flux, boundary);
  require(!homogeneous.hasSourceTerm() &&
              maxAbs(homogeneous.evaluateSourceTerm(state, time)) == 0.0,
          "DGSpatialOperator3D empty source must evaluate to zero.");
}

void testCharacteristicBoundaryFreeStream() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -0.5, 0.5, 0.0, 1.5, 2, 1, 2, reference);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto flux = std::make_shared<dgsem::HLLCFlux3D>();
  const dgsem::EulerPrimitiveState3D freeStream{
      1.1, 0.22, -0.07, 0.04, 0.95};
  auto farfield =
      std::make_shared<dgsem::CharacteristicFarfieldEulerBoundary3D>(
          freeStream);
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  for (const char* name : {"left", "right", "bottom", "top", "back",
                           "front"}) {
    boundary->registerBoundary(name, farfield);
  }
  const dgsem::DGSpatialOperator3D spatial(
      reference, mesh, equation, flux, boundary);
  const dgsem::EulerState3D conservative =
      equation->primitiveToConservative(
          freeStream.density, freeStream.velocityX, freeStream.velocityY,
          freeStream.velocityZ, freeStream.pressure);
  const dgsem::Field3D state = spatial.sample(
      [&](double, double, double) { return conservative; });
  require(maxAbs(spatial.computeHyperbolicRHS(state, 0.37)) < 1.0e-11,
          "Euler 3D characteristic farfield with HLLC must preserve a "
          "compatible free stream.");
}

void testInputValidation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d(1.0, 0.5, -0.25));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();

  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                reference, {}, equation, flux, boundary);
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a null mesh.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                reference, mesh, {}, flux, boundary);
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a null equation.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                reference, mesh, equation, {}, boundary);
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a null numerical flux.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                reference, mesh, equation, flux, {});
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a null boundary registry.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                reference, mesh, equation, flux, boundary, {});
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a null volume integral.");
  require(throws<std::invalid_argument>([&] {
            dgsem::DGSpatialOperator3D invalid(
                dgsem::OrthonormalLegendre3D(3), mesh, equation, flux,
                boundary);
            (void)invalid;
          }),
          "DGSpatialOperator3D should reject a mesh/reference mismatch.");

  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  require(throws<std::invalid_argument>([&] {
            (void)spatial.sample({});
          }),
          "DGSpatialOperator3D should reject an empty initializer.");
  require(throws<std::invalid_argument>([&] {
            (void)spatial.sample([](double, double, double) {
              return Eigen::VectorXd::Ones(2);
            });
          }),
          "DGSpatialOperator3D should reject an initializer size mismatch.");

  const dgsem::Field3D wrongShape(2, reference.numNodes(),
                                  mesh->numElements());
  require(throws<std::invalid_argument>([&] {
            (void)spatial.computeHyperbolicRHS(wrongShape);
          }),
          "DGSpatialOperator3D should reject a field shape mismatch.");
  const dgsem::Field3D state = spatial.sampleScalar(
      [](double, double, double) { return 1.0; });
  require(throws<std::invalid_argument>([&] {
            (void)spatial.estimateHyperbolicDt(state, 0.0);
          }),
          "DGSpatialOperator3D should reject non-positive CFL.");
  require(throws<std::invalid_argument>([&] {
            (void)spatial.computeHyperbolicRHS(
                state, std::numeric_limits<double>::infinity());
          }),
          "DGSpatialOperator3D should reject non-finite time.");
  require(throws<std::out_of_range>([&] {
            (void)spatial.variableL2Norm(state, 1);
          }),
          "DGSpatialOperator3D should reject an invalid norm variable.");
}

}  // namespace

int main() {
  testSamplingRhsNormAndCfl();
  testEulerFreeStreamWithFluxDifferencing();
  testSourceTermInterface();
  testCharacteristicBoundaryFreeStream();
  testInputValidation();
  return 0;
}
