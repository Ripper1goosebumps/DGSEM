#include "tests/common/test_utils_3d.hpp"

#include "dgsem3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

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

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp,
          zeta + 0.05 * warp};
}

dgsem::EulerState3D nodalState(const dgsem::Field3D& state, int node,
                               int element) {
  dgsem::EulerState3D result = dgsem::EulerState3D::Zero();
  for (int variable = 0; variable < result.size(); ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

dgsem::EulerState3D elementIntegral(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& state, int element) {
  dgsem::EulerState3D result = dgsem::EulerState3D::Zero();
  const Eigen::ArrayXd measure =
      spatial.reference().weights().array() *
      spatial.mesh().jacobians().col(element).array();
  for (int variable = 0; variable < result.size(); ++variable) {
    result(variable) =
        (measure * state.var(variable).col(element).array()).sum();
  }
  return result;
}

void fillElement(dgsem::Field3D& state, int element,
                 const dgsem::EulerState3D& value) {
  for (int variable = 0; variable < value.size(); ++variable) {
    state.var(variable).col(element).setConstant(value(variable));
  }
}

dgsem::DGSpatialOperator3D makeCartesianEulerSpatial(
    const dgsem::OrthonormalLegendre3D& reference,
    std::shared_ptr<dgsem::EulerEquation3D> equation) {
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1, 1, 1, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  return dgsem::DGSpatialOperator3D(reference, mesh, std::move(equation),
                                    flux, boundary);
}

dgsem::DGSpatialOperator3D makeCurvedEulerSpatial(
    const dgsem::OrthonormalLegendre3D& reference,
    std::shared_ptr<dgsem::EulerEquation3D> equation) {
  auto mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      1, 1, 1, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  return dgsem::DGSpatialOperator3D(reference, mesh, std::move(equation),
                                    flux, boundary);
}

void requireAdmissible(const dgsem::EulerEquation3D& equation,
                       const dgsem::Field3D& state, double densityFloor,
                       double pressureFloor) {
  using dgsem::test::require;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D value = nodalState(state, node, element);
      require(equation.density(value) >= densityFloor - 2.0e-14,
              "3D Euler positivity limiter did not enforce density.");
      require(equation.pressure(value) >= pressureFloor - 2.0e-14,
              "3D Euler positivity limiter did not enforce pressure.");
    }
  }
}

void testConstructionAndValidation() {
  using dgsem::test::require;

  require(throws<std::invalid_argument>([] {
            dgsem::EulerPositivityPreservingHook3D limiter(0.0, 1.0e-12);
          }),
          "3D positivity limiter should reject a zero density floor.");
  require(throws<std::invalid_argument>([] {
            dgsem::EulerPositivityPreservingHook3D limiter(
                1.0e-12, std::numeric_limits<double>::infinity());
          }),
          "3D positivity limiter should reject a non-finite pressure floor.");

  const dgsem::OrthonormalLegendre3D reference(2);
  auto scalarMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  auto scalarEquation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d(1.0, 0.0, 0.0));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::DGSpatialOperator3D scalarSpatial(
      reference, scalarMesh, scalarEquation, flux, boundary);
  dgsem::Field3D scalarState(
      1, scalarSpatial.numNodesPerElement(), scalarSpatial.numElements());
  scalarState.var(0).setOnes();
  const dgsem::EulerPositivityPreservingHook3D limiter;
  require(throws<std::logic_error>(
              [&] { limiter.apply(scalarSpatial, scalarState); }),
          "3D Euler positivity limiter should reject non-Euler equations.");

  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  const dgsem::DGSpatialOperator3D eulerSpatial =
      makeCartesianEulerSpatial(reference, equation);
  dgsem::Field3D invalidMean(
      5, eulerSpatial.numNodesPerElement(), eulerSpatial.numElements());
  const dgsem::EulerState3D stateBelowFloor(
      0.05, 0.0, 0.0, 0.0, 2.5);
  fillElement(invalidMean, 0, stateBelowFloor);
  const dgsem::EulerPositivityPreservingHook3D highFloor(0.1, 0.1);
  require(throws<std::runtime_error>(
              [&] { highFloor.apply(eulerSpatial, invalidMean); }),
          "A conservative limiter must reject an inadmissible cell mean.");

  dgsem::SequentialHyperbolicStageHook3D sequence;
  require(throws<std::invalid_argument>(
              [&] { sequence.append(nullptr); }),
          "Sequential 3D stage hooks should reject null entries.");
}

void testConstantStateIsUnchanged() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  const dgsem::DGSpatialOperator3D spatial =
      makeCurvedEulerSpatial(reference, equation);
  require(spatial.mesh().jacobians().maxCoeff() -
              spatial.mesh().jacobians().minCoeff() >
              1.0e-4,
          "Limiter test mesh should have a non-constant Jacobian.");

  const dgsem::EulerState3D constant =
      equation->primitiveToConservative(1.2, 0.3, -0.2, 0.1, 0.9);
  dgsem::Field3D state(
      5, spatial.numNodesPerElement(), spatial.numElements());
  fillElement(state, 0, constant);
  const dgsem::Field3D original = state;

  const dgsem::EulerPositivityPreservingHook3D limiter(0.1, 0.1);
  require(limiter.name() == "EulerPositivity",
          "3D Euler positivity limiter name mismatch.");
  limiter.apply(spatial, state);
  for (int variable = 0; variable < state.numVars(); ++variable) {
    require((state.var(variable) - original.var(variable))
                    .cwiseAbs()
                    .maxCoeff() == 0.0,
            "An admissible constant state should not be modified.");
  }
}

void testDensityLimitingAndConservation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  const dgsem::DGSpatialOperator3D spatial =
      makeCartesianEulerSpatial(reference, equation);
  dgsem::Field3D state(
      5, spatial.numNodesPerElement(), spatial.numElements());
  fillElement(state, 0,
              equation->primitiveToConservative(1.0, 0.0, 0.0, 0.0,
                                                1.0));
  const dgsem::EulerState3D negativeDensity(
      -0.5, 0.0, 0.0, 0.0, 2.5);
  for (int variable = 0; variable < negativeDensity.size(); ++variable) {
    state.var(variable)(0, 0) = negativeDensity(variable);
  }
  const dgsem::EulerState3D integralBefore = elementIntegral(spatial, state, 0);

  constexpr double densityFloor = 0.1;
  constexpr double pressureFloor = 0.1;
  dgsem::EulerPositivityPreservingHook3D limiter(densityFloor,
                                                 pressureFloor);
  limiter.apply(spatial, state);

  requireAdmissible(*equation, state, densityFloor, pressureFloor);
  const auto statistics = limiter.lastStatistics();
  require(statistics.stageApplications == 1 &&
              statistics.limitedElements == 1 &&
              statistics.densityLimitedElements == 1 &&
              statistics.failedElements == 0 &&
              statistics.minimumDensityBefore < densityFloor &&
              statistics.minimumDensityAfter >= densityFloor - 2.0e-14,
          "Density limiter statistics did not record the stage action.");
  const dgsem::EulerState3D integralAfter = elementIntegral(spatial, state, 0);
  require((integralAfter - integralBefore).cwiseAbs().maxCoeff() < 2.0e-14,
          "Density limiting should preserve every conservative integral.");
}

void testPressureLimitingOnCurvedMeshAndConservation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  const dgsem::DGSpatialOperator3D spatial =
      makeCurvedEulerSpatial(reference, equation);
  dgsem::Field3D state(
      5, spatial.numNodesPerElement(), spatial.numElements());
  fillElement(state, 0,
              equation->primitiveToConservative(1.0, 0.0, 0.0, 0.0,
                                                1.0));

  const int badNode = reference.volumeNodeIndex(1, 1, 1);
  const dgsem::EulerState3D negativePressure(
      1.0, 4.0, -2.0, 1.0, 1.0);
  for (int variable = 0; variable < negativePressure.size(); ++variable) {
    state.var(variable)(badNode, 0) = negativePressure(variable);
  }
  const dgsem::EulerState3D integralBefore = elementIntegral(spatial, state, 0);

  constexpr double densityFloor = 0.1;
  constexpr double pressureFloor = 0.2;
  dgsem::EulerPositivityPreservingHook3D limiter(densityFloor,
                                                 pressureFloor);
  limiter.apply(spatial, state);

  requireAdmissible(*equation, state, densityFloor, pressureFloor);
  const auto statistics = limiter.cumulativeStatistics();
  require(statistics.stageApplications == 1 &&
              statistics.limitedElements == 1 &&
              statistics.pressureLimitedElements == 1 &&
              statistics.failedElements == 0 &&
              statistics.minimumPressureBefore < pressureFloor &&
              statistics.minimumPressureAfter >= pressureFloor - 2.0e-14,
          "Pressure limiter statistics did not record the stage action.");
  limiter.resetStatistics();
  require(limiter.cumulativeStatistics().stageApplications == 0,
          "Positivity statistics reset failed.");
  const dgsem::EulerState3D integralAfter = elementIntegral(spatial, state, 0);
  require((integralAfter - integralBefore).cwiseAbs().maxCoeff() < 8.0e-14,
          "Pressure limiting on a curved mesh should preserve physical "
          "conservative integrals.");
}

void testTransactionalTimeStepRetry() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::SourceTermFunction3D energySink =
      [](const dgsem::HyperbolicEquation3D&, const Eigen::VectorXd&,
         const Eigen::Vector3d&, double) {
        Eigen::VectorXd source = Eigen::VectorXd::Zero(5);
        source(dgsem::EulerEquation3D::kEnergyIndex) = -100.0;
        return source;
      };
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
      boundary, std::make_shared<dgsem::StandardVolumeIntegral3D>(),
      energySink);
  dgsem::Field3D state = spatial.sample(
      [&equation](double, double, double) {
        return equation->primitiveToConservative(
            1.0, 0.0, 0.0, 0.0, 1.0);
      });
  auto positivity =
      std::make_shared<dgsem::EulerPositivityPreservingHook3D>(0.1, 0.1);
  dgsem::DGSolver3D solver(
      spatial, std::make_shared<dgsem::RK1Integrator3D>(), positivity);
  const dgsem::HyperbolicStepResult3D result =
      solver.advanceOneStepHyperbolicWithRetry(
          state, 0.0, 0.03,
          dgsem::HyperbolicStepRetryOptions3D{4, 0.5, 1.0e-12});
  require(result.rejectedAttempts == 1 &&
              std::abs(result.acceptedTimeStep - 0.015) < 1.0e-15,
          "3D positivity retry did not reduce and accept the time step.");
  requireAdmissible(*equation, state, 0.1, 0.1);
  require(positivity->cumulativeStatistics().failedElements > 0,
          "Rejected 3D positivity attempts were not reported.");
}

}  // namespace

int main() {
  testConstructionAndValidation();
  testConstantStateIsUnchanged();
  testDensityLimitingAndConservation();
  testPressureLimitingOnCurvedMeshAndConservation();
  testTransactionalTimeStepRetry();
  return 0;
}
