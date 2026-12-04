#include "tests/common/test_utils_3d.hpp"

#include "dgsem/boundaries/euler_boundary_3d.hpp"
#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/equations/euler_3d.hpp"
#include "dgsem/fluxes/hyperbolic_numerical_flux_3d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double kTolerance = 3.0e-13;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

dgsem::HyperbolicFaceGeometry3D makeFaceGeometry(
    std::string name, const Eigen::Vector3d& normal) {
  dgsem::HyperbolicFaceGeometry3D geometry;
  geometry.boundaryName = std::move(name);
  geometry.element = 2;
  geometry.localFace = dgsem::OrthonormalLegendre3D::kTopFace;
  geometry.localNode = 7;
  geometry.coordinate = Eigen::Vector3d(0.25, 0.5, 0.75);
  geometry.outwardNormal = normal;
  geometry.surfaceJacobian = 0.125;
  return geometry;
}

void requireVectorNear(const Eigen::VectorXd& value,
                       const Eigen::VectorXd& expected, double tolerance,
                       const char* message) {
  dgsem::test::require(value.size() == expected.size(), message);
  dgsem::test::requireNear((value - expected).norm(), 0.0, tolerance, message);
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::EulerEquation3D equation(1.4);
  const dgsem::EulerState3D interior =
      equation.primitiveToConservative(1.2, 2.0, -0.5, 0.75, 1.0);

  const dgsem::SupersonicInflowEulerBoundary3D inflow(
      {1.1, -1.8, 0.2, -0.3, 0.9});
  inflow.validateForEquation(equation);
  const dgsem::EulerState3D inflowState = inflow.exteriorState(
      equation, makeFaceGeometry("inflow", Eigen::Vector3d(-1.0, 0.0, 0.0)),
      interior);
  const dgsem::EulerState3D inflowPrimitive =
      equation.conservativeToPrimitive(inflowState);
  const dgsem::EulerState3D expectedInflowPrimitive =
      (dgsem::EulerState3D() << 1.1, -1.8, 0.2, -0.3, 0.9).finished();
  requireVectorNear(inflowPrimitive, expectedInflowPrimitive, kTolerance,
                    "Euler 3D supersonic inflow state mismatch.");

  const dgsem::SupersonicOutflowEulerBoundary3D outflow;
  outflow.validateForEquation(equation);
  requireVectorNear(
      outflow.exteriorState(
          equation,
          makeFaceGeometry("outflow", Eigen::Vector3d(1.0, 0.0, 0.0)),
          interior),
      interior, 0.0,
      "Euler 3D supersonic outflow should copy the interior state.");

  const dgsem::EulerPrimitiveState3D subsonicPrimitive{
      1.2, 0.25, -0.08, 0.04, 1.0};
  const dgsem::EulerState3D subsonicState =
      equation.primitiveToConservative(
          subsonicPrimitive.density, subsonicPrimitive.velocityX,
          subsonicPrimitive.velocityY, subsonicPrimitive.velocityZ,
          subsonicPrimitive.pressure);
  const auto inletGeometry =
      makeFaceGeometry("inlet", Eigen::Vector3d(-2.0, 0.0, 0.0));
  const auto outletGeometry =
      makeFaceGeometry("outlet", Eigen::Vector3d(3.0, 0.0, 0.0));

  const dgsem::SubsonicInflowEulerBoundary3D subsonicInflow(
      subsonicPrimitive);
  requireVectorNear(
      subsonicInflow.exteriorState(equation, inletGeometry,
                                    subsonicState),
      subsonicState, 6.0e-13,
      "Euler 3D subsonic inflow must reproduce a compatible state.");

  const dgsem::SubsonicOutflowEulerBoundary3D subsonicOutflow(
      subsonicPrimitive.pressure);
  requireVectorNear(
      subsonicOutflow.exteriorState(equation, outletGeometry,
                                     subsonicState),
      subsonicState, 6.0e-13,
      "Euler 3D static-pressure outlet must reproduce a compatible state.");
  requireNear(subsonicOutflow.staticPressure(), subsonicPrimitive.pressure,
              0.0, "Euler 3D static-pressure outlet accessor mismatch.");

  const dgsem::CharacteristicFarfieldEulerBoundary3D farfield(
      subsonicPrimitive);
  requireVectorNear(
      farfield.exteriorState(equation, inletGeometry, subsonicState),
      subsonicState, 8.0e-13,
      "Euler 3D characteristic farfield must reproduce its reference "
      "state.");

  const Eigen::Vector3d totalDirection(1.0, 0.2, -0.1);
  const Eigen::Vector3d unitTotalDirection = totalDirection.normalized();
  constexpr double gasConstant = 1.0;
  constexpr double staticDensity = 1.1;
  constexpr double staticPressure = 0.95;
  constexpr double speed = 0.3;
  const Eigen::Vector3d totalVelocity = speed * unitTotalDirection;
  const dgsem::EulerState3D totalInterior =
      equation.primitiveToConservative(
          staticDensity, totalVelocity.x(), totalVelocity.y(),
          totalVelocity.z(), staticPressure);
  const double staticTemperature =
      staticPressure / (staticDensity * gasConstant);
  const double cp = equation.gamma() * gasConstant /
                    (equation.gamma() - 1.0);
  const double totalTemperature =
      staticTemperature + speed * speed / (2.0 * cp);
  const double totalPressure = staticPressure * std::pow(
      totalTemperature / staticTemperature,
      equation.gamma() / (equation.gamma() - 1.0));
  const dgsem::TotalConditionInflowEulerBoundary3D totalInflow(
      totalPressure, totalTemperature, totalDirection, gasConstant);
  requireVectorNear(
      totalInflow.exteriorState(equation, inletGeometry, totalInterior),
      totalInterior, 2.0e-12,
      "Euler 3D total-condition inlet must reproduce compatible total "
      "conditions.");

  const dgsem::SlipWallEulerBoundary3D slipWall;
  slipWall.validateForEquation(equation);
  const Eigen::Vector3d scaledNormal(2.0, -1.0, 2.0);
  const Eigen::Vector3d unitNormal = scaledNormal.normalized();
  const dgsem::EulerState3D wallState = slipWall.exteriorState(
      equation, makeFaceGeometry("wall", scaledNormal), interior);
  const Eigen::Vector3d interiorMomentum =
      interior.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex);
  const Eigen::Vector3d expectedWallMomentum =
      interiorMomentum - 2.0 * interiorMomentum.dot(unitNormal) * unitNormal;
  const Eigen::Vector3d wallMomentum =
      wallState.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex);
  requireNear(wallState(dgsem::EulerEquation3D::kDensityIndex),
              interior(dgsem::EulerEquation3D::kDensityIndex), 0.0,
              "Euler 3D slip wall must preserve density.");
  requireNear(wallState(dgsem::EulerEquation3D::kEnergyIndex),
              interior(dgsem::EulerEquation3D::kEnergyIndex), 0.0,
              "Euler 3D slip wall must preserve total energy.");
  requireVectorNear(wallMomentum, expectedWallMomentum, kTolerance,
                    "Euler 3D slip wall momentum reflection mismatch.");
  requireNear(wallMomentum.dot(unitNormal),
              -interiorMomentum.dot(unitNormal), kTolerance,
              "Euler 3D slip wall must reverse normal momentum.");
  requireNear(equation.pressure(wallState), equation.pressure(interior),
              kTolerance, "Euler 3D slip wall must preserve pressure.");

  const dgsem::ReflectingWallEulerBoundary3D reflectingWall;
  requireVectorNear(
      reflectingWall.exteriorState(
          equation, makeFaceGeometry("wall", scaledNormal), interior),
      wallState, kTolerance,
      "Euler 3D reflecting wall should match the slip-wall reflection.");
  require(throws<std::invalid_argument>([&] {
            (void)slipWall.exteriorState(
                equation,
                makeFaceGeometry("wall", Eigen::Vector3d::Zero()), interior);
          }),
          "Euler 3D slip wall should reject a zero normal.");

  const dgsem::LinearAdvectionEquation3D advection(
      Eigen::Vector3d(1.0, 0.0, 0.0));
  require(throws<std::invalid_argument>([&] {
            slipWall.validateForEquation(advection);
          }),
          "Euler 3D slip wall should reject non-Euler equations.");

  auto sharedWall = std::make_shared<dgsem::SlipWallEulerBoundary3D>();
  auto sharedInflow = std::make_shared<dgsem::SupersonicInflowEulerBoundary3D>(
      dgsem::EulerPrimitiveState3D{0.8, 1.4, -0.2, 0.1, 0.7});
  auto sharedOutflow =
      std::make_shared<dgsem::SupersonicOutflowEulerBoundary3D>();
  dgsem::HyperbolicBoundaryRegistry3D registry{
      {"inflow", sharedInflow},
      {"outflow", sharedOutflow},
      {"wall_y", sharedWall},
      {"wall_z", sharedWall},
  };
  registry.validateForEquation(equation);
  require(registry.name() == "BoundaryRegistry3D" &&
              registry.hasBoundaryName("inflow") &&
              registry.hasBoundaryName("wall_z") &&
              !registry.hasBoundaryName("missing"),
          "HyperbolicBoundaryRegistry3D name lookup mismatch.");

  const dgsem::HyperbolicFaceGeometry3D registryWallGeometry =
      makeFaceGeometry("wall_z", Eigen::Vector3d(0.0, 0.0, 1.0));
  const dgsem::EulerState3D registryWallState =
      registry.exteriorState(equation, registryWallGeometry, interior);
  const Eigen::Vector3d registryWallVelocity =
      equation.velocity(registryWallState);
  requireNear(registryWallVelocity.x(), 2.0, kTolerance,
              "Boundary registry wall should preserve x velocity.");
  requireNear(registryWallVelocity.y(), -0.5, kTolerance,
              "Boundary registry wall should preserve y velocity.");
  requireNear(registryWallVelocity.z(), -0.75, kTolerance,
              "Boundary registry wall should reflect z velocity.");

  const dgsem::RusanovFlux3D rusanov;
  requireVectorNear(
      registry.numericalFlux(equation, rusanov, registryWallGeometry,
                             interior, 0.3),
      rusanov.evaluate(equation, interior, registryWallState,
                       registryWallGeometry.outwardNormal),
      kTolerance,
      "HyperbolicBoundaryRegistry3D numerical-flux dispatch mismatch.");

  require(throws<std::invalid_argument>([&] {
            registry.registerBoundary("wall_z", sharedWall);
          }),
          "HyperbolicBoundaryRegistry3D should reject duplicate names.");
  require(throws<std::invalid_argument>([&] {
            registry.registerBoundary("", sharedWall);
          }),
          "HyperbolicBoundaryRegistry3D should reject empty names.");
  require(throws<std::invalid_argument>([&] {
            registry.registerBoundary(
                "null", std::shared_ptr<dgsem::HyperbolicBoundaryCondition3D>());
          }),
          "HyperbolicBoundaryRegistry3D should reject null boundaries.");
  require(throws<std::invalid_argument>([&] {
            (void)registry.boundaryForName("missing");
          }),
          "HyperbolicBoundaryRegistry3D should reject unknown names.");
  require(throws<std::invalid_argument>([&] {
            (void)registry.exteriorState(
                equation, makeFaceGeometry("", Eigen::Vector3d::UnitX()),
                interior);
          }),
          "HyperbolicBoundaryRegistry3D should reject unnamed faces.");
  require(throws<std::invalid_argument>([] {
            const dgsem::SupersonicInflowEulerBoundary3D invalid(
                {0.0, 0.0, 0.0, 0.0, 1.0});
            (void)invalid;
          }),
          "Euler 3D inflow should reject non-positive density.");
  require(throws<std::invalid_argument>([] {
            const dgsem::SubsonicOutflowEulerBoundary3D invalid(0.0);
            (void)invalid;
          }),
          "Euler 3D static-pressure outlet should reject zero pressure.");
  require(throws<std::invalid_argument>([&] {
            (void)totalInflow.exteriorState(
                equation, outletGeometry, totalInterior);
          }),
          "Euler 3D total-condition inlet should reject an outward flow "
          "direction.");

  return 0;
}
