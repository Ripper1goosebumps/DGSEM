#include "tests/common/test_utils_2d.hpp"

#include "dgsem/boundaries/2d/euler_boundary_2d.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <utility>

namespace {

dgsem::HyperbolicFaceGeometry2D makeFaceGeometry(std::string name,
                                                 const Eigen::Vector2d& normal) {
  dgsem::HyperbolicFaceGeometry2D geometry;
  geometry.boundaryName = std::move(name);
  geometry.outwardNormal = normal;
  return geometry;
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;
  constexpr double pi = 3.14159265358979323846;

  constexpr double gamma = 1.4;
  const dgsem::EulerEquation2D equation(gamma);

  const dgsem::SupersonicInflowEulerBoundary2D supersonicInflow(
      {1.1, 2.0, 0.1, 1.0});
  supersonicInflow.validateForEquation(equation);

  const Eigen::Vector4d leftState = supersonicInflow.exteriorState(
      equation, makeFaceGeometry("inflow", Eigen::Vector2d(-1.0, 0.0)),
      Eigen::Vector4d::Zero());
  const Eigen::Vector4d leftPrimitive = equation.conservativeToPrimitive(leftState);
  requireNear(leftPrimitive(0), 1.1, 1.0e-14,
              "SupersonicInflowEulerBoundary2D left density mismatch.");
  requireNear(leftPrimitive(1), 2.0, 1.0e-14,
              "SupersonicInflowEulerBoundary2D left velocity-x mismatch.");
  requireNear(leftPrimitive(2), 0.1, 1.0e-14,
              "SupersonicInflowEulerBoundary2D left velocity-y mismatch.");
  requireNear(leftPrimitive(3), 1.0, 1.0e-14,
              "SupersonicInflowEulerBoundary2D left pressure mismatch.");

  const dgsem::SupersonicInflowEulerBoundary2D supersonicTopInflow(
      {1.4, 0.3, -0.6, 1.1});
  const Eigen::Vector4d topState = supersonicTopInflow.exteriorState(
      equation, makeFaceGeometry("top_inflow", Eigen::Vector2d(0.0, 1.0)),
      Eigen::Vector4d::Zero());
  const Eigen::Vector4d topPrimitive = equation.conservativeToPrimitive(topState);
  requireNear(topPrimitive(0), 1.4, 1.0e-14,
              "SupersonicInflowEulerBoundary2D top density mismatch.");
  requireNear(topPrimitive(1), 0.3, 1.0e-14,
              "SupersonicInflowEulerBoundary2D top velocity-x mismatch.");
  requireNear(topPrimitive(2), -0.6, 1.0e-14,
              "SupersonicInflowEulerBoundary2D top velocity-y mismatch.");
  requireNear(topPrimitive(3), 1.1, 1.0e-14,
              "SupersonicInflowEulerBoundary2D top pressure mismatch.");

  const dgsem::EulerPrimitiveState2D supersonicFreestream{
      1.0, 2.4, 0.1, 1.0};
  const dgsem::SupersonicFreestreamEulerBoundary2D
      supersonicFarfield(supersonicFreestream);
  supersonicFarfield.validateForEquation(equation);
  const Eigen::Vector4d supersonicFreestreamState =
      equation.primitiveToConservative(
          supersonicFreestream.density,
          supersonicFreestream.velocityX,
          supersonicFreestream.velocityY,
          supersonicFreestream.pressure);
  const Eigen::Vector4d perturbedSupersonicInterior =
      equation.primitiveToConservative(0.83, 1.7, -0.2, 0.74);
  const Eigen::Vector4d circularInflowState =
      supersonicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_inflow",
                           Eigen::Vector2d(-1.0, 0.0)),
          perturbedSupersonicInterior);
  requireNear(
      (circularInflowState - supersonicFreestreamState).norm(),
      0.0, 1.0e-14,
      "SupersonicFreestreamEulerBoundary2D should impose the complete "
      "freestream state at incoming O-grid nodes.");
  const Eigen::Vector4d circularOutflowState =
      supersonicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_outflow",
                           Eigen::Vector2d(1.0, 0.0)),
          perturbedSupersonicInterior);
  requireNear(
      (circularOutflowState - perturbedSupersonicInterior).norm(),
      0.0, 1.0e-14,
      "SupersonicFreestreamEulerBoundary2D should extrapolate the "
      "interior state at outgoing O-grid nodes.");
  const Eigen::Vector4d circularTopInflowState =
      supersonicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_top",
                           Eigen::Vector2d(0.0, -1.0)),
          supersonicFreestreamState);
  requireNear(
      (circularTopInflowState - supersonicFreestreamState).norm(),
      0.0, 1.0e-14,
      "SupersonicFreestreamEulerBoundary2D should preserve uniform flow "
      "on a locally subsonic portion of a supersonic O-grid farfield.");
  const Eigen::Vector4d circularTopCharacteristicState =
      supersonicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_top_perturbed",
                           Eigen::Vector2d(0.0, -1.0)),
          perturbedSupersonicInterior);
  require(equation.density(circularTopCharacteristicState) > 0.0 &&
              equation.pressure(circularTopCharacteristicState) > 0.0,
          "SupersonicFreestreamEulerBoundary2D should produce an "
          "admissible locally subsonic characteristic state.");

  const Eigen::Vector4d interiorWallState =
      equation.primitiveToConservative(1.2, 2.0, -0.5, 1.0);
  const dgsem::SlipWallEulerBoundary2D slipWall;
  const Eigen::Vector4d reflectedTopState = slipWall.exteriorState(
      equation, makeFaceGeometry("top", Eigen::Vector2d(0.0, 1.0)),
      interiorWallState);
  const Eigen::Vector4d reflectedTopPrimitive =
      equation.conservativeToPrimitive(reflectedTopState);
  requireNear(reflectedTopPrimitive(0), 1.2, 1.0e-14,
              "SlipWallEulerBoundary2D should preserve density.");
  requireNear(reflectedTopPrimitive(1), 2.0, 1.0e-14,
              "SlipWallEulerBoundary2D should preserve tangential velocity.");
  requireNear(reflectedTopPrimitive(2), 0.5, 1.0e-14,
              "SlipWallEulerBoundary2D should reflect normal velocity.");
  requireNear(reflectedTopPrimitive(3), 1.0, 1.0e-14,
              "SlipWallEulerBoundary2D should preserve pressure.");

  const dgsem::ReflectingWallEulerBoundary2D reflectingWall;
  const Eigen::Vector4d reflectedLeftState = reflectingWall.exteriorState(
      equation, makeFaceGeometry("left", Eigen::Vector2d(-1.0, 0.0)),
      interiorWallState);
  const Eigen::Vector4d reflectedLeftPrimitive =
      equation.conservativeToPrimitive(reflectedLeftState);
  requireNear(reflectedLeftPrimitive(1), -2.0, 1.0e-14,
              "ReflectingWallEulerBoundary2D should flip x velocity on left wall.");
  requireNear(reflectedLeftPrimitive(2), -0.5, 1.0e-14,
              "ReflectingWallEulerBoundary2D should preserve tangential y velocity.");

  const Eigen::Vector4d interiorSubsonicState =
      equation.primitiveToConservative(1.2, 0.5, 0.2, 1.0);
  const dgsem::SubsonicInflowEulerBoundary2D subsonicInflow(
      {0.9, 1.0, 0.25, 0.8});
  const Eigen::Vector4d subsonicLeftState = subsonicInflow.exteriorState(
      equation, makeFaceGeometry("left", Eigen::Vector2d(-1.0, 0.0)),
      interiorSubsonicState);
  const Eigen::Vector4d subsonicLeftPrimitive =
      equation.conservativeToPrimitive(subsonicLeftState);
  const double interiorSoundSpeed = equation.soundSpeed(interiorSubsonicState);
  const double outgoingAcousticInvariant = -0.5 + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundarySoundSpeed =
      0.5 * (gamma - 1.0) * (outgoingAcousticInvariant - (-1.0));
  const double expectedLeftPressure =
      0.9 * boundarySoundSpeed * boundarySoundSpeed / gamma;
  requireNear(subsonicLeftPrimitive(0), 0.9, 1.0e-14,
              "SubsonicInflowEulerBoundary2D should use prescribed density.");
  requireNear(subsonicLeftPrimitive(1), 1.0, 1.0e-14,
              "SubsonicInflowEulerBoundary2D should use prescribed velocity-x.");
  requireNear(subsonicLeftPrimitive(2), 0.25, 1.0e-14,
              "SubsonicInflowEulerBoundary2D should use prescribed velocity-y.");
  requireNear(subsonicLeftPrimitive(3), expectedLeftPressure, 1.0e-12,
              "SubsonicInflowEulerBoundary2D pressure mismatch.");

  const dgsem::SubsonicOutflowEulerBoundary2D subsonicOutflow(0.8);
  const Eigen::Vector4d subsonicTopState = subsonicOutflow.exteriorState(
      equation, makeFaceGeometry("top", Eigen::Vector2d(0.0, 1.0)),
      interiorSubsonicState);
  const Eigen::Vector4d subsonicTopPrimitive =
      equation.conservativeToPrimitive(subsonicTopState);
  requireNear(subsonicTopPrimitive(3), 0.8, 1.0e-14,
              "SubsonicOutflowEulerBoundary2D should enforce prescribed pressure.");
  requireNear(subsonicTopPrimitive(1), 0.5, 1.0e-12,
              "SubsonicOutflowEulerBoundary2D should preserve tangential velocity.");
  require(subsonicTopPrimitive(0) > 0.0,
          "SubsonicOutflowEulerBoundary2D should keep density positive.");

  const dgsem::EulerPrimitiveState2D freestream{1.4, 0.38, 0.0, 1.0};
  const dgsem::SubsonicCharacteristicFarfieldEulerBoundary2D
      characteristicFarfield(freestream);
  characteristicFarfield.validateForEquation(equation);
  const Eigen::Vector4d freestreamState = equation.primitiveToConservative(
      freestream.density, freestream.velocityX, freestream.velocityY,
      freestream.pressure);
  for (const Eigen::Vector2d& normal :
       {Eigen::Vector2d(-1.0, 0.0), Eigen::Vector2d(1.0, 0.0),
        Eigen::Vector2d(0.0, 1.0), Eigen::Vector2d(-0.6, 0.8)}) {
    const Eigen::Vector4d exterior = characteristicFarfield.exteriorState(
        equation, makeFaceGeometry("farfield", normal), freestreamState);
    requireNear(
        (exterior - freestreamState).norm(), 0.0, 1.0e-12,
        "SubsonicCharacteristicFarfieldEulerBoundary2D should preserve the "
        "freestream for every boundary-normal orientation.");
  }

  const Eigen::Vector4d perturbedFarfieldInterior =
      equation.primitiveToConservative(1.25, 0.25, 0.07, 0.92);
  const Eigen::Vector4d characteristicInflowState =
      characteristicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_inflow", Eigen::Vector2d(-1.0, 0.0)),
          perturbedFarfieldInterior);
  const Eigen::Vector4d characteristicInflowPrimitive =
      equation.conservativeToPrimitive(characteristicInflowState);
  const double freestreamEntropy =
      freestream.pressure / std::pow(freestream.density, gamma);
  const double characteristicInflowEntropy =
      characteristicInflowPrimitive(3) /
      std::pow(characteristicInflowPrimitive(0), gamma);
  requireNear(
      characteristicInflowEntropy, freestreamEntropy, 1.0e-12,
      "SubsonicCharacteristicFarfieldEulerBoundary2D inflow should impose "
      "freestream entropy.");
  requireNear(
      characteristicInflowPrimitive(2), freestream.velocityY, 1.0e-12,
      "SubsonicCharacteristicFarfieldEulerBoundary2D inflow should impose "
      "freestream tangential velocity.");

  const Eigen::Vector4d characteristicOutflowState =
      characteristicFarfield.exteriorState(
          equation,
          makeFaceGeometry("farfield_outflow", Eigen::Vector2d(1.0, 0.0)),
          perturbedFarfieldInterior);
  const Eigen::Vector4d characteristicOutflowPrimitive =
      equation.conservativeToPrimitive(characteristicOutflowState);
  const double interiorEntropy =
      0.92 / std::pow(1.25, gamma);
  const double characteristicOutflowEntropy =
      characteristicOutflowPrimitive(3) /
      std::pow(characteristicOutflowPrimitive(0), gamma);
  requireNear(
      characteristicOutflowEntropy, interiorEntropy, 1.0e-12,
      "SubsonicCharacteristicFarfieldEulerBoundary2D outflow should preserve "
      "interior entropy.");
  requireNear(
      characteristicOutflowPrimitive(2), 0.07, 1.0e-12,
      "SubsonicCharacteristicFarfieldEulerBoundary2D outflow should preserve "
      "interior tangential velocity.");

  auto leftBoundary = std::make_shared<dgsem::SupersonicInflowEulerBoundary2D>(
      dgsem::EulerPrimitiveState2D{2.0, 0.0, 0.0, 1.0});
  auto rightBoundary = std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>();
  auto bottomBoundary = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto topBoundary = std::make_shared<dgsem::SubsonicOutflowEulerBoundary2D>(0.9);
  dgsem::HyperbolicBoundaryRegistry2D namedBoundary;
  namedBoundary.registerBoundary("inflow", leftBoundary)
      .registerBoundary("outflow", rightBoundary)
      .registerBoundary("wall", bottomBoundary)
      .registerBoundary("pressure_outflow", topBoundary);
  namedBoundary.validateForEquation(equation);

  const Eigen::Vector4d taggedLeftState = namedBoundary.exteriorState(
      equation, makeFaceGeometry("inflow", Eigen::Vector2d(-1.0, 0.0)),
      interiorSubsonicState);
  const Eigen::Vector4d taggedLeftPrimitive =
      equation.conservativeToPrimitive(taggedLeftState);
  requireNear(taggedLeftPrimitive(0), 2.0, 1.0e-14,
              "HyperbolicBoundaryRegistry2D should dispatch named inflow boundary.");

  const Eigen::Vector4d taggedBottomState = namedBoundary.exteriorState(
      equation, makeFaceGeometry("wall", Eigen::Vector2d(0.0, -1.0)),
      interiorSubsonicState);
  const Eigen::Vector4d taggedBottomPrimitive =
      equation.conservativeToPrimitive(taggedBottomState);
  requireNear(taggedBottomPrimitive(1), 0.5, 1.0e-14,
              "HyperbolicBoundaryRegistry2D should preserve tangential x velocity on bottom wall.");
  requireNear(taggedBottomPrimitive(2), -0.2, 1.0e-14,
              "HyperbolicBoundaryRegistry2D should dispatch wall reflection by name.");

  dgsem::HyperbolicBoundaryRegistry2D boundaryRegistry;
  boundaryRegistry.registerBoundary(
      "slip_wall", std::make_shared<dgsem::SlipWallEulerBoundary2D>());
  boundaryRegistry.registerBoundary(
      "farfield", std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>());
  boundaryRegistry.validateForEquation(equation);
  require(boundaryRegistry.hasBoundaryName("slip_wall") &&
              boundaryRegistry.hasBoundaryName("farfield"),
          "HyperbolicBoundaryRegistry2D should store boundary names.");

  const Eigen::Vector4d registryWallState = boundaryRegistry.exteriorState(
      equation, makeFaceGeometry("slip_wall", Eigen::Vector2d(0.0, 1.0)),
      interiorWallState);
  const Eigen::Vector4d registryWallPrimitive =
      equation.conservativeToPrimitive(registryWallState);
  requireNear(registryWallPrimitive(2), 0.5, 1.0e-14,
              "HyperbolicBoundaryRegistry2D should dispatch named boundaries.");

  dgsem::HyperbolicFaceGeometry2D namedFallbackGeometry =
      makeFaceGeometry("farfield", Eigen::Vector2d(1.0, 0.0));
  const Eigen::Vector4d registryOutflowState = boundaryRegistry.exteriorState(
      equation, namedFallbackGeometry, interiorSubsonicState);
  requireNear((registryOutflowState - interiorSubsonicState).norm(), 0.0, 1.0e-14,
              "HyperbolicBoundaryRegistry2D should dispatch by boundary name.");

  const dgsem::DoubleMachReflectionBoundary2D doubleMachBoundary(
      {1.4, 0.0, 0.0, 1.0},
      {8.0, 8.25 * std::cos(pi / 6.0), -8.25 * std::sin(pi / 6.0), 116.5},
      1.0 / 6.0, pi / 3.0, 10.0);
  doubleMachBoundary.validateForEquation(equation);

  dgsem::HyperbolicFaceGeometry2D fixedTopGeometry =
      makeFaceGeometry("top", Eigen::Vector2d(0.0, 1.0));
  fixedTopGeometry.coordinate = Eigen::Vector2d(1.0, 1.0);
  const Eigen::Vector4d dmrTopPreState = doubleMachBoundary.exteriorState(
      equation, fixedTopGeometry, interiorSubsonicState, 0.0);
  const Eigen::Vector4d dmrTopPrePrimitive =
      equation.conservativeToPrimitive(dmrTopPreState);
  requireNear(dmrTopPrePrimitive(0), 1.4, 1.0e-12,
              "DoubleMachReflectionBoundary2D should return pre-shock state ahead of the top shock.");

  dgsem::HyperbolicFaceGeometry2D movingTopGeometry =
      makeFaceGeometry("top", Eigen::Vector2d(0.0, 1.0));
  movingTopGeometry.coordinate = Eigen::Vector2d(1.0, 1.0);
  const Eigen::Vector4d dmrTopPostState = doubleMachBoundary.exteriorState(
      equation, movingTopGeometry, interiorSubsonicState, 0.1);
  const Eigen::Vector4d dmrTopPostPrimitive =
      equation.conservativeToPrimitive(dmrTopPostState);
  requireNear(dmrTopPostPrimitive(0), 8.0, 1.0e-12,
              "DoubleMachReflectionBoundary2D should move the top shock with time.");

  dgsem::HyperbolicFaceGeometry2D bottomShockGeometry =
      makeFaceGeometry("bottom", Eigen::Vector2d(0.0, -1.0));
  bottomShockGeometry.coordinate = Eigen::Vector2d(0.1, 0.0);
  const Eigen::Vector4d dmrBottomPostState = doubleMachBoundary.exteriorState(
      equation, bottomShockGeometry, interiorWallState, 0.0);
  const Eigen::Vector4d dmrBottomPostPrimitive =
      equation.conservativeToPrimitive(dmrBottomPostState);
  requireNear(dmrBottomPostPrimitive(0), 8.0, 1.0e-12,
              "DoubleMachReflectionBoundary2D should use post-shock state left of the fixed shock foot split.");

  dgsem::HyperbolicFaceGeometry2D bottomWallGeometry =
      makeFaceGeometry("bottom", Eigen::Vector2d(0.0, -1.0));
  bottomWallGeometry.coordinate = Eigen::Vector2d(0.3, 0.0);
  const Eigen::Vector4d dmrBottomWallState = doubleMachBoundary.exteriorState(
      equation, bottomWallGeometry, interiorWallState, 0.0);
  const Eigen::Vector4d dmrBottomWallPrimitive =
      equation.conservativeToPrimitive(dmrBottomWallState);
  requireNear(dmrBottomWallPrimitive(1), 2.0, 1.0e-14,
              "DoubleMachReflectionBoundary2D wall part should preserve tangential x velocity.");
  requireNear(dmrBottomWallPrimitive(2), 0.5, 1.0e-14,
              "DoubleMachReflectionBoundary2D wall part should reflect y velocity.");

  const Eigen::Vector4d dmrBottomWallLaterState = doubleMachBoundary.exteriorState(
      equation, bottomWallGeometry, interiorWallState, 0.1);
  const Eigen::Vector4d dmrBottomWallLaterPrimitive =
      equation.conservativeToPrimitive(dmrBottomWallLaterState);
  requireNear(dmrBottomWallLaterPrimitive(1), 2.0, 1.0e-14,
              "DoubleMachReflectionBoundary2D bottom wall split should stay fixed in time.");
  requireNear(dmrBottomWallLaterPrimitive(2), 0.5, 1.0e-14,
              "DoubleMachReflectionBoundary2D bottom wall reflection should not switch to inflow later.");

  dgsem::HyperbolicFaceGeometry2D rightGeometry =
      makeFaceGeometry("right", Eigen::Vector2d(1.0, 0.0));
  rightGeometry.coordinate = Eigen::Vector2d(4.0, 0.6);
  const Eigen::Vector4d dmrRightState = doubleMachBoundary.exteriorState(
      equation, rightGeometry, interiorSubsonicState, 0.05);
  const Eigen::Vector4d dmrRightPrimitive =
      equation.conservativeToPrimitive(dmrRightState);
  const Eigen::Vector4d interiorSubsonicPrimitive =
      equation.conservativeToPrimitive(interiorSubsonicState);
  requireNear(dmrRightPrimitive(0), interiorSubsonicPrimitive(0), 1.0e-14,
              "DoubleMachReflectionBoundary2D right boundary should default to outflow.");

  return 0;
}
