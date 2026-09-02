#include "dgsem/boundaries/2d/euler_boundary_2d.hpp"

#include "dgsem/equations/2d/euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

constexpr double kPi = 3.14159265358979323846;

const EulerEquation2D& requireEulerEquation(const HyperbolicEquation2D& equation,
                                            const char* context) {
  const auto* eulerEquation = dynamic_cast<const EulerEquation2D*>(&equation);
  if (!eulerEquation) {
    throw std::invalid_argument(std::string(context) + ": requires EulerEquation2D.");
  }
  return *eulerEquation;
}

void validatePrimitiveState(const EulerPrimitiveState2D& state, const char* context) {
  if (state.density <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": density must be positive.");
  }
  if (state.pressure <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": pressure must be positive.");
  }
}

Eigen::Vector2d unitNormal(const HyperbolicFaceGeometry2D& faceGeometry,
                           const char* context) {
  const double normalNorm = faceGeometry.outwardNormal.norm();
  if (normalNorm <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": outward normal must be non-zero.");
  }
  return faceGeometry.outwardNormal / normalNorm;
}

Eigen::Vector2d tangentFromNormal(const Eigen::Vector2d& normal) {
  return Eigen::Vector2d(-normal(1), normal(0));
}

Eigen::Vector2d reflectNormalVelocity(const Eigen::Vector2d& velocity,
                                      const Eigen::Vector2d& normal) {
  return velocity - 2.0 * velocity.dot(normal) * normal;
}

void validateNonNullBoundary(const std::shared_ptr<HyperbolicBoundaryCondition2D>& boundary,
                             const char* context) {
  if (!boundary) {
    throw std::invalid_argument(std::string(context) + ": boundary pointer must be non-null.");
  }
}

}  // namespace

SupersonicInflowEulerBoundary2D::SupersonicInflowEulerBoundary2D(
    EulerPrimitiveState2D state)
    : state_(state) {
  validatePrimitiveState(state_, "SupersonicInflowEulerBoundary2D");
}

void SupersonicInflowEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicInflowEulerBoundary2D");
}

Eigen::VectorXd SupersonicInflowEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)interiorState;
  (void)time;
  const auto& eulerEquation =
      requireEulerEquation(equation, "SupersonicInflowEulerBoundary2D::exteriorState");
  (void)faceGeometry;
  return eulerEquation.primitiveToConservative(state_.density, state_.velocityX,
                                               state_.velocityY, state_.pressure);
}

void SupersonicOutflowEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicOutflowEulerBoundary2D");
}

Eigen::VectorXd SupersonicOutflowEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)requireEulerEquation(equation, "SupersonicOutflowEulerBoundary2D::exteriorState");
  (void)faceGeometry;
  (void)time;
  return interiorState;
}

SupersonicFreestreamEulerBoundary2D::
    SupersonicFreestreamEulerBoundary2D(
        EulerPrimitiveState2D freestream)
    : freestream_(freestream) {
  validatePrimitiveState(
      freestream_, "SupersonicFreestreamEulerBoundary2D");
}

void SupersonicFreestreamEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  const auto& eulerEquation = requireEulerEquation(
      equation, "SupersonicFreestreamEulerBoundary2D");
  const Eigen::Vector2d velocity(
      freestream_.velocityX, freestream_.velocityY);
  const double soundSpeed = std::sqrt(
      eulerEquation.gamma() * freestream_.pressure /
      freestream_.density);
  if (!std::isfinite(soundSpeed) || !(soundSpeed > 0.0) ||
      !(velocity.norm() > soundSpeed)) {
    throw std::invalid_argument(
        "SupersonicFreestreamEulerBoundary2D requires a supersonic "
        "freestream state.");
  }
}

Eigen::VectorXd SupersonicFreestreamEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation = requireEulerEquation(
      equation,
      "SupersonicFreestreamEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal = unitNormal(
      faceGeometry,
      "SupersonicFreestreamEulerBoundary2D::exteriorState");
  const Eigen::Vector2d freestreamVelocity(
      freestream_.velocityX, freestream_.velocityY);
  const double gamma = eulerEquation.gamma();
  const double freestreamSoundSpeed = std::sqrt(
      gamma * freestream_.pressure / freestream_.density);
  const double freestreamNormalVelocity =
      freestreamVelocity.dot(normal);
  if (freestreamNormalVelocity <= -freestreamSoundSpeed) {
    return eulerEquation.primitiveToConservative(
        freestream_.density, freestream_.velocityX,
        freestream_.velocityY, freestream_.pressure);
  }

  const Eigen::Vector2d interiorVelocity =
      eulerEquation.velocity(interiorState);
  const double interiorDensity = eulerEquation.density(interiorState);
  const double interiorPressure = eulerEquation.pressure(interiorState);
  const double interiorSoundSpeed =
      eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity =
      interiorVelocity.dot(normal);
  if (interiorNormalVelocity >= interiorSoundSpeed) {
    return interiorState;
  }

  const Eigen::Vector2d tangent = tangentFromNormal(normal);
  const double outgoingAcousticInvariant =
      interiorNormalVelocity +
      2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double incomingAcousticInvariant =
      freestreamNormalVelocity -
      2.0 * freestreamSoundSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      0.5 * (outgoingAcousticInvariant +
             incomingAcousticInvariant);
  const double boundarySoundSpeed =
      0.25 * (gamma - 1.0) *
      (outgoingAcousticInvariant - incomingAcousticInvariant);
  if (!std::isfinite(boundarySoundSpeed) ||
      !(boundarySoundSpeed > 0.0)) {
    throw std::runtime_error(
        "SupersonicFreestreamEulerBoundary2D produced an invalid "
        "locally subsonic boundary sound speed.");
  }

  const bool inflow = freestreamNormalVelocity < 0.0;
  const double freestreamEntropy =
      freestream_.pressure /
      std::pow(freestream_.density, gamma);
  const double interiorEntropy =
      interiorPressure / std::pow(interiorDensity, gamma);
  const double boundaryEntropy =
      inflow ? freestreamEntropy : interiorEntropy;
  const double boundaryTangentialVelocity =
      inflow ? freestreamVelocity.dot(tangent)
             : interiorVelocity.dot(tangent);
  const double boundaryDensity = std::pow(
      boundarySoundSpeed * boundarySoundSpeed /
          (gamma * boundaryEntropy),
      1.0 / (gamma - 1.0));
  const double boundaryPressure =
      boundaryEntropy * std::pow(boundaryDensity, gamma);
  if (!std::isfinite(boundaryDensity) ||
      !(boundaryDensity > 0.0) ||
      !std::isfinite(boundaryPressure) ||
      !(boundaryPressure > 0.0)) {
    throw std::runtime_error(
        "SupersonicFreestreamEulerBoundary2D produced a non-physical "
        "locally subsonic boundary state.");
  }
  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal +
      boundaryTangentialVelocity * tangent;
  return eulerEquation.primitiveToConservative(
      boundaryDensity, boundaryVelocity(0), boundaryVelocity(1),
      boundaryPressure);
}

SubsonicInflowEulerBoundary2D::SubsonicInflowEulerBoundary2D(
    EulerPrimitiveState2D state)
    : state_(state) {
  validatePrimitiveState(state_, "SubsonicInflowEulerBoundary2D");
}

void SubsonicInflowEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicInflowEulerBoundary2D");
}

Eigen::VectorXd SubsonicInflowEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation =
      requireEulerEquation(equation, "SubsonicInflowEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "SubsonicInflowEulerBoundary2D::exteriorState");
  const double gamma = eulerEquation.gamma();
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity =
      eulerEquation.normalVelocity(interiorState, normal);
  const Eigen::Vector2d prescribedVelocity(state_.velocityX, state_.velocityY);
  const double prescribedNormalVelocity = prescribedVelocity.dot(normal);

  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundarySoundSpeed =
      0.5 * (gamma - 1.0) * (outgoingAcousticInvariant - prescribedNormalVelocity);

  double pressure = state_.pressure;
  if (std::isfinite(boundarySoundSpeed) && boundarySoundSpeed > 0.0) {
    pressure = state_.density * boundarySoundSpeed * boundarySoundSpeed / gamma;
  }

  return eulerEquation.primitiveToConservative(
      state_.density, state_.velocityX, state_.velocityY, pressure);
}

SubsonicOutflowEulerBoundary2D::SubsonicOutflowEulerBoundary2D(double pressure)
    : pressure_(pressure) {
  if (pressure_ <= 0.0) {
    throw std::invalid_argument(
        "SubsonicOutflowEulerBoundary2D: prescribed pressure must be positive.");
  }
}

void SubsonicOutflowEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicOutflowEulerBoundary2D");
}

Eigen::VectorXd SubsonicOutflowEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation =
      requireEulerEquation(equation, "SubsonicOutflowEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "SubsonicOutflowEulerBoundary2D::exteriorState");
  const Eigen::Vector2d tangent = tangentFromNormal(normal);
  const double gamma = eulerEquation.gamma();
  const double interiorDensity = eulerEquation.density(interiorState);
  const Eigen::Vector2d interiorVelocity = eulerEquation.velocity(interiorState);
  const double interiorPressure = eulerEquation.pressure(interiorState);
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity = interiorVelocity.dot(normal);
  const double interiorTangentialVelocity = interiorVelocity.dot(tangent);

  const double entropy = interiorPressure / std::pow(interiorDensity, gamma);
  double density = interiorDensity;
  if (std::isfinite(entropy) && entropy > 0.0) {
    const double characteristicDensity = std::pow(pressure_ / entropy, 1.0 / gamma);
    if (std::isfinite(characteristicDensity) && characteristicDensity > 0.0) {
      density = characteristicDensity;
    }
  }

  const double boundarySoundSpeed = std::sqrt(gamma * pressure_ / density);
  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      outgoingAcousticInvariant - 2.0 * boundarySoundSpeed / (gamma - 1.0);
  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal + interiorTangentialVelocity * tangent;

  return eulerEquation.primitiveToConservative(density, boundaryVelocity(0),
                                               boundaryVelocity(1), pressure_);
}

SubsonicCharacteristicFarfieldEulerBoundary2D::
    SubsonicCharacteristicFarfieldEulerBoundary2D(
        EulerPrimitiveState2D freestream)
    : freestream_(freestream) {
  validatePrimitiveState(
      freestream_, "SubsonicCharacteristicFarfieldEulerBoundary2D");
}

void SubsonicCharacteristicFarfieldEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  const auto& eulerEquation = requireEulerEquation(
      equation, "SubsonicCharacteristicFarfieldEulerBoundary2D");
  const Eigen::Vector2d freestreamVelocity(freestream_.velocityX,
                                           freestream_.velocityY);
  const double freestreamSoundSpeed =
      std::sqrt(eulerEquation.gamma() * freestream_.pressure /
                freestream_.density);
  if (!std::isfinite(freestreamSoundSpeed) || freestreamSoundSpeed <= 0.0 ||
      freestreamVelocity.norm() >= freestreamSoundSpeed) {
    throw std::invalid_argument(
        "SubsonicCharacteristicFarfieldEulerBoundary2D requires a "
        "subsonic freestream state.");
  }
}

Eigen::VectorXd
SubsonicCharacteristicFarfieldEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation = requireEulerEquation(
      equation,
      "SubsonicCharacteristicFarfieldEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal = unitNormal(
      faceGeometry,
      "SubsonicCharacteristicFarfieldEulerBoundary2D::exteriorState");
  const Eigen::Vector2d tangent = tangentFromNormal(normal);
  const double gamma = eulerEquation.gamma();

  const Eigen::Vector2d freestreamVelocity(freestream_.velocityX,
                                           freestream_.velocityY);
  const Eigen::Vector2d interiorVelocity =
      eulerEquation.velocity(interiorState);
  const double interiorDensity = eulerEquation.density(interiorState);
  const double interiorPressure = eulerEquation.pressure(interiorState);
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double freestreamSoundSpeed =
      std::sqrt(gamma * freestream_.pressure / freestream_.density);

  const double freestreamNormalVelocity = freestreamVelocity.dot(normal);
  const double interiorNormalVelocity = interiorVelocity.dot(normal);
  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double incomingAcousticInvariant =
      freestreamNormalVelocity -
      2.0 * freestreamSoundSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      0.5 * (outgoingAcousticInvariant + incomingAcousticInvariant);
  const double boundarySoundSpeed =
      0.25 * (gamma - 1.0) *
      (outgoingAcousticInvariant - incomingAcousticInvariant);
  if (!std::isfinite(boundarySoundSpeed) || boundarySoundSpeed <= 0.0) {
    throw std::runtime_error(
        "SubsonicCharacteristicFarfieldEulerBoundary2D produced an invalid "
        "boundary sound speed.");
  }

  const bool inflow = freestreamNormalVelocity < 0.0;
  const double freestreamEntropy =
      freestream_.pressure / std::pow(freestream_.density, gamma);
  const double interiorEntropy =
      interiorPressure / std::pow(interiorDensity, gamma);
  const double boundaryEntropy =
      inflow ? freestreamEntropy : interiorEntropy;
  const double boundaryTangentialVelocity =
      inflow ? freestreamVelocity.dot(tangent)
             : interiorVelocity.dot(tangent);
  if (!std::isfinite(boundaryEntropy) || boundaryEntropy <= 0.0) {
    throw std::runtime_error(
        "SubsonicCharacteristicFarfieldEulerBoundary2D produced an invalid "
        "boundary entropy.");
  }

  const double boundaryDensity = std::pow(
      boundarySoundSpeed * boundarySoundSpeed /
          (gamma * boundaryEntropy),
      1.0 / (gamma - 1.0));
  const double boundaryPressure =
      boundaryEntropy * std::pow(boundaryDensity, gamma);
  if (!std::isfinite(boundaryDensity) || boundaryDensity <= 0.0 ||
      !std::isfinite(boundaryPressure) || boundaryPressure <= 0.0) {
    throw std::runtime_error(
        "SubsonicCharacteristicFarfieldEulerBoundary2D produced a "
        "non-physical boundary state.");
  }

  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal +
      boundaryTangentialVelocity * tangent;
  return eulerEquation.primitiveToConservative(
      boundaryDensity, boundaryVelocity(0), boundaryVelocity(1),
      boundaryPressure);
}

void SlipWallEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "SlipWallEulerBoundary2D");
}

Eigen::VectorXd SlipWallEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation =
      requireEulerEquation(equation, "SlipWallEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "SlipWallEulerBoundary2D::exteriorState");
  const double density = eulerEquation.density(interiorState);
  const Eigen::Vector2d velocity = eulerEquation.velocity(interiorState);
  const double pressure = eulerEquation.pressure(interiorState);
  const Eigen::Vector2d reflectedVelocity = reflectNormalVelocity(velocity, normal);

  return eulerEquation.primitiveToConservative(density, reflectedVelocity(0),
                                               reflectedVelocity(1), pressure);
}

void ReflectingWallEulerBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEulerEquation(equation, "ReflectingWallEulerBoundary2D");
}

Eigen::VectorXd ReflectingWallEulerBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  SlipWallEulerBoundary2D slipWall;
  return slipWall.exteriorState(equation, faceGeometry, interiorState, time);
}

DoubleMachReflectionBoundary2D::DoubleMachReflectionBoundary2D(
    EulerPrimitiveState2D preShockState, EulerPrimitiveState2D postShockState,
    double initialShockFootX, double shockAngleRadians, double shockMachNumber,
    std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary,
    std::shared_ptr<HyperbolicBoundaryCondition2D> wallBoundary)
    : preShockState_(preShockState),
      postShockState_(postShockState),
      initialShockFootX_(initialShockFootX),
      shockAngleRadians_(shockAngleRadians),
      shockMachNumber_(shockMachNumber),
      rightBoundary_(std::move(rightBoundary)),
      wallBoundary_(std::move(wallBoundary)) {
  validatePrimitiveState(preShockState_, "DoubleMachReflectionBoundary2D(pre-shock)");
  validatePrimitiveState(postShockState_, "DoubleMachReflectionBoundary2D(post-shock)");
  if (!std::isfinite(initialShockFootX_)) {
    throw std::invalid_argument(
        "DoubleMachReflectionBoundary2D: initial shock foot x must be finite.");
  }
  if (!std::isfinite(shockAngleRadians_) || shockAngleRadians_ <= 0.0 ||
      shockAngleRadians_ >= kPi) {
    throw std::invalid_argument(
        "DoubleMachReflectionBoundary2D: shock angle must lie in (0, pi).");
  }
  if (std::abs(std::sin(shockAngleRadians_)) < 1.0e-12 ||
      std::abs(std::tan(shockAngleRadians_)) < 1.0e-12) {
    throw std::invalid_argument(
        "DoubleMachReflectionBoundary2D: shock angle is too close to a degenerate value.");
  }
  if (!std::isfinite(shockMachNumber_) || shockMachNumber_ <= 0.0) {
    throw std::invalid_argument(
        "DoubleMachReflectionBoundary2D: shock Mach number must be positive.");
  }
  validateNonNullBoundary(rightBoundary_, "DoubleMachReflectionBoundary2D(right)");
  validateNonNullBoundary(wallBoundary_, "DoubleMachReflectionBoundary2D(wall)");
}

double DoubleMachReflectionBoundary2D::preShockSoundSpeed(
    const EulerEquation2D& equation) const {
  return std::sqrt(equation.gamma() * preShockState_.pressure / preShockState_.density);
}

double DoubleMachReflectionBoundary2D::shockPositionX(double y,
                                                      const EulerEquation2D& equation,
                                                      double time) const {
  const double normalShockSpeed = shockMachNumber_ * preShockSoundSpeed(equation);
  return initialShockFootX_ + y / std::tan(shockAngleRadians_) +
         normalShockSpeed * time / std::sin(shockAngleRadians_);
}

bool DoubleMachReflectionBoundary2D::isPostShockRegion(
    double x, double y, const EulerEquation2D& equation, double time) const {
  return x <= shockPositionX(y, equation, time);
}

bool DoubleMachReflectionBoundary2D::isBottomInflowRegion(double x) const {
  return x <= initialShockFootX_;
}

void DoubleMachReflectionBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "DoubleMachReflectionBoundary2D");
  (void)eulerEquation;
  rightBoundary_->validateForEquation(equation);
  wallBoundary_->validateForEquation(equation);
}

Eigen::VectorXd DoubleMachReflectionBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "DoubleMachReflectionBoundary2D::exteriorState");
  const double x = faceGeometry.coordinate(0);
  const double y = faceGeometry.coordinate(1);

  if (faceGeometry.boundaryName == "left" || faceGeometry.boundaryName == "top") {
    const EulerPrimitiveState2D& state =
        isPostShockRegion(x, y, eulerEquation, time) ? postShockState_ : preShockState_;
    return eulerEquation.primitiveToConservative(state.density, state.velocityX,
                                                 state.velocityY, state.pressure);
  }

  if (faceGeometry.boundaryName == "bottom") {
    if (isBottomInflowRegion(x)) {
      return eulerEquation.primitiveToConservative(
          postShockState_.density, postShockState_.velocityX,
          postShockState_.velocityY, postShockState_.pressure);
    }
    return wallBoundary_->exteriorState(equation, faceGeometry, interiorState, time);
  }

  if (faceGeometry.boundaryName == "right") {
    return rightBoundary_->exteriorState(equation, faceGeometry, interiorState, time);
  }

  throw std::invalid_argument(
      "DoubleMachReflectionBoundary2D requires boundary name left/right/bottom/top.");
}

}  // namespace dgsem
