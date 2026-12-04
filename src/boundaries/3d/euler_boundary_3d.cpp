#include "dgsem/boundaries/3d/euler_boundary_3d.hpp"

#include "dgsem/equations/3d/euler_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

const EulerEquation3D& requireEulerEquation(
    const HyperbolicEquation3D& equation, const char* context) {
  const auto* eulerEquation = dynamic_cast<const EulerEquation3D*>(&equation);
  if (eulerEquation == nullptr) {
    throw std::invalid_argument(std::string(context) +
                                ": requires EulerEquation3D.");
  }
  return *eulerEquation;
}

void validatePrimitiveState(const EulerPrimitiveState3D& state,
                            const char* context) {
  if (!std::isfinite(state.density) || state.density <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                ": density must be finite and positive.");
  }
  if (!std::isfinite(state.pressure) || state.pressure <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                ": pressure must be finite and positive.");
  }
  if (!std::isfinite(state.velocityX) || !std::isfinite(state.velocityY) ||
      !std::isfinite(state.velocityZ)) {
    throw std::invalid_argument(std::string(context) +
                                ": velocities must be finite.");
  }
}

Eigen::Vector3d unitNormal(const HyperbolicFaceGeometry3D& faceGeometry,
                           const char* context) {
  if (!faceGeometry.outwardNormal.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": outward normal must be finite.");
  }
  const double normalNorm = faceGeometry.outwardNormal.norm();
  if (normalNorm <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                ": outward normal must be non-zero.");
  }
  return faceGeometry.outwardNormal / normalNorm;
}

Eigen::Vector3d primitiveVelocity(const EulerPrimitiveState3D& state) {
  return {state.velocityX, state.velocityY, state.velocityZ};
}

Eigen::VectorXd conservativeState(const EulerEquation3D& equation,
                                  double density,
                                  const Eigen::Vector3d& velocity,
                                  double pressure) {
  return equation.primitiveToConservative(
      density, velocity.x(), velocity.y(), velocity.z(), pressure);
}

}  // namespace

SupersonicInflowEulerBoundary3D::SupersonicInflowEulerBoundary3D(
    EulerPrimitiveState3D state)
    : state_(state) {
  validatePrimitiveState(state_, "SupersonicInflowEulerBoundary3D");
}

void SupersonicInflowEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicInflowEulerBoundary3D");
}

Eigen::VectorXd SupersonicInflowEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)faceGeometry;
  (void)interiorState;
  (void)time;
  const auto& eulerEquation = requireEulerEquation(
      equation, "SupersonicInflowEulerBoundary3D::exteriorState");
  return eulerEquation.primitiveToConservative(
      state_.density, state_.velocityX, state_.velocityY, state_.velocityZ,
      state_.pressure);
}

void SupersonicOutflowEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicOutflowEulerBoundary3D");
}

Eigen::VectorXd SupersonicOutflowEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)requireEulerEquation(
      equation, "SupersonicOutflowEulerBoundary3D::exteriorState");
  (void)faceGeometry;
  (void)time;
  return interiorState;
}

SubsonicInflowEulerBoundary3D::SubsonicInflowEulerBoundary3D(
    EulerPrimitiveState3D state)
    : state_(state) {
  validatePrimitiveState(state_, "SubsonicInflowEulerBoundary3D");
}

void SubsonicInflowEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicInflowEulerBoundary3D");
}

Eigen::VectorXd SubsonicInflowEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& euler = requireEulerEquation(
      equation, "SubsonicInflowEulerBoundary3D::exteriorState");
  const Eigen::Vector3d normal = unitNormal(
      faceGeometry, "SubsonicInflowEulerBoundary3D::exteriorState");
  const double gamma = euler.gamma();
  const double outgoingInvariant =
      euler.normalVelocity(interiorState, normal) +
      2.0 * euler.soundSpeed(interiorState) / (gamma - 1.0);
  const Eigen::Vector3d velocity = primitiveVelocity(state_);
  const double boundarySoundSpeed =
      0.5 * (gamma - 1.0) *
      (outgoingInvariant - velocity.dot(normal));
  double pressure = state_.pressure;
  if (std::isfinite(boundarySoundSpeed) && boundarySoundSpeed > 0.0) {
    pressure =
        state_.density * boundarySoundSpeed * boundarySoundSpeed / gamma;
  }
  return conservativeState(euler, state_.density, velocity, pressure);
}

SubsonicOutflowEulerBoundary3D::SubsonicOutflowEulerBoundary3D(
    double staticPressure)
    : staticPressure_(staticPressure) {
  if (!std::isfinite(staticPressure_) || !(staticPressure_ > 0.0)) {
    throw std::invalid_argument(
        "SubsonicOutflowEulerBoundary3D requires positive finite static "
        "pressure.");
  }
}

void SubsonicOutflowEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicOutflowEulerBoundary3D");
}

Eigen::VectorXd SubsonicOutflowEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& euler = requireEulerEquation(
      equation, "SubsonicOutflowEulerBoundary3D::exteriorState");
  const Eigen::Vector3d normal = unitNormal(
      faceGeometry, "SubsonicOutflowEulerBoundary3D::exteriorState");
  const double gamma = euler.gamma();
  const double densityInterior = euler.density(interiorState);
  const double pressureInterior = euler.pressure(interiorState);
  const Eigen::Vector3d velocityInterior = euler.velocity(interiorState);
  const double entropy =
      pressureInterior / std::pow(densityInterior, gamma);
  const double density =
      std::pow(staticPressure_ / entropy, 1.0 / gamma);
  const double soundSpeed =
      std::sqrt(gamma * staticPressure_ / density);
  const double outgoingInvariant =
      velocityInterior.dot(normal) +
      2.0 * euler.soundSpeed(interiorState) / (gamma - 1.0);
  const double normalVelocity =
      outgoingInvariant - 2.0 * soundSpeed / (gamma - 1.0);
  const Eigen::Vector3d tangentialVelocity =
      velocityInterior - velocityInterior.dot(normal) * normal;
  return conservativeState(
      euler, density, tangentialVelocity + normalVelocity * normal,
      staticPressure_);
}

CharacteristicFarfieldEulerBoundary3D::
    CharacteristicFarfieldEulerBoundary3D(EulerPrimitiveState3D farfield)
    : farfield_(farfield) {
  validatePrimitiveState(farfield_,
                         "CharacteristicFarfieldEulerBoundary3D");
}

void CharacteristicFarfieldEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation,
                             "CharacteristicFarfieldEulerBoundary3D");
}

Eigen::VectorXd CharacteristicFarfieldEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& euler = requireEulerEquation(
      equation, "CharacteristicFarfieldEulerBoundary3D::exteriorState");
  const Eigen::Vector3d normal = unitNormal(
      faceGeometry,
      "CharacteristicFarfieldEulerBoundary3D::exteriorState");
  const Eigen::Vector3d farfieldVelocity = primitiveVelocity(farfield_);
  const double gamma = euler.gamma();
  const double farfieldSoundSpeed = std::sqrt(
      gamma * farfield_.pressure / farfield_.density);
  const double farfieldNormalVelocity = farfieldVelocity.dot(normal);
  if (farfieldNormalVelocity <= -farfieldSoundSpeed) {
    return conservativeState(euler, farfield_.density, farfieldVelocity,
                             farfield_.pressure);
  }
  const Eigen::Vector3d interiorVelocity = euler.velocity(interiorState);
  const double interiorSoundSpeed = euler.soundSpeed(interiorState);
  const double interiorNormalVelocity = interiorVelocity.dot(normal);
  if (interiorNormalVelocity >= interiorSoundSpeed) {
    return interiorState;
  }
  const double outgoingInvariant =
      interiorNormalVelocity +
      2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double incomingInvariant =
      farfieldNormalVelocity -
      2.0 * farfieldSoundSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      0.5 * (outgoingInvariant + incomingInvariant);
  const double boundarySoundSpeed =
      0.25 * (gamma - 1.0) *
      (outgoingInvariant - incomingInvariant);
  if (!std::isfinite(boundarySoundSpeed) || !(boundarySoundSpeed > 0.0)) {
    throw std::runtime_error(
        "CharacteristicFarfieldEulerBoundary3D produced a non-positive "
        "sound speed.");
  }
  const bool inflow = farfieldNormalVelocity < 0.0;
  const double interiorDensity = euler.density(interiorState);
  const double boundaryEntropy =
      inflow
          ? farfield_.pressure / std::pow(farfield_.density, gamma)
          : euler.pressure(interiorState) /
                std::pow(interiorDensity, gamma);
  const Eigen::Vector3d selectedVelocity =
      inflow ? farfieldVelocity : interiorVelocity;
  const Eigen::Vector3d tangentialVelocity =
      selectedVelocity - selectedVelocity.dot(normal) * normal;
  const double density = std::pow(
      boundarySoundSpeed * boundarySoundSpeed /
          (gamma * boundaryEntropy),
      1.0 / (gamma - 1.0));
  const double pressure = boundaryEntropy * std::pow(density, gamma);
  if (!std::isfinite(density) || !(density > 0.0) ||
      !std::isfinite(pressure) || !(pressure > 0.0)) {
    throw std::runtime_error(
        "CharacteristicFarfieldEulerBoundary3D produced a non-physical "
        "state.");
  }
  return conservativeState(
      euler, density,
      tangentialVelocity + boundaryNormalVelocity * normal, pressure);
}

TotalConditionInflowEulerBoundary3D::
    TotalConditionInflowEulerBoundary3D(
        double totalPressure, double totalTemperature,
        Eigen::Vector3d velocityDirection, double gasConstant)
    : totalPressure_(totalPressure),
      totalTemperature_(totalTemperature),
      velocityDirection_(std::move(velocityDirection)),
      gasConstant_(gasConstant) {
  if (!std::isfinite(totalPressure_) || !(totalPressure_ > 0.0) ||
      !std::isfinite(totalTemperature_) || !(totalTemperature_ > 0.0) ||
      !std::isfinite(gasConstant_) || !(gasConstant_ > 0.0) ||
      !velocityDirection_.allFinite() ||
      !(velocityDirection_.norm() > 0.0)) {
    throw std::invalid_argument(
        "TotalConditionInflowEulerBoundary3D requires positive finite total "
        "conditions, gas constant, and a non-zero finite direction.");
  }
  velocityDirection_.normalize();
}

void TotalConditionInflowEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation,
                             "TotalConditionInflowEulerBoundary3D");
}

Eigen::VectorXd TotalConditionInflowEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& euler = requireEulerEquation(
      equation, "TotalConditionInflowEulerBoundary3D::exteriorState");
  const Eigen::Vector3d normal = unitNormal(
      faceGeometry,
      "TotalConditionInflowEulerBoundary3D::exteriorState");
  const double directionNormal = velocityDirection_.dot(normal);
  if (!(directionNormal < 0.0)) {
    throw std::invalid_argument(
        "TotalConditionInflowEulerBoundary3D velocity direction must point "
        "into the domain.");
  }
  const double gamma = euler.gamma();
  const double outgoingInvariant =
      euler.normalVelocity(interiorState, normal) +
      2.0 * euler.soundSpeed(interiorState) / (gamma - 1.0);
  const double stagnationSoundSpeedSquared =
      gamma * gasConstant_ * totalTemperature_;
  const double maximumSpeed =
      std::sqrt(2.0 * stagnationSoundSpeedSquared / (gamma - 1.0)) *
      (1.0 - 1.0e-12);
  const auto residual = [&](double speed) {
    const double soundSpeedSquared =
        stagnationSoundSpeedSquared -
        0.5 * (gamma - 1.0) * speed * speed;
    return directionNormal * speed +
           2.0 * std::sqrt(std::max(0.0, soundSpeedSquared)) /
               (gamma - 1.0) -
           outgoingInvariant;
  };
  double lower = 0.0;
  double upper = maximumSpeed;
  double lowerResidual = residual(lower);
  const double upperResidual = residual(upper);
  if (!std::isfinite(lowerResidual) || !std::isfinite(upperResidual) ||
      lowerResidual * upperResidual > 0.0) {
    throw std::runtime_error(
        "TotalConditionInflowEulerBoundary3D could not match the outgoing "
        "characteristic to the prescribed total conditions.");
  }
  for (int iteration = 0; iteration < 80; ++iteration) {
    const double midpoint = 0.5 * (lower + upper);
    const double midpointResidual = residual(midpoint);
    if (lowerResidual * midpointResidual <= 0.0) {
      upper = midpoint;
    } else {
      lower = midpoint;
      lowerResidual = midpointResidual;
    }
  }
  const double speed = 0.5 * (lower + upper);
  const double heatCapacityPressure =
      gamma * gasConstant_ / (gamma - 1.0);
  const double temperature =
      totalTemperature_ - speed * speed /
                              (2.0 * heatCapacityPressure);
  const double pressure = totalPressure_ * std::pow(
      temperature / totalTemperature_, gamma / (gamma - 1.0));
  const double density = pressure / (gasConstant_ * temperature);
  return conservativeState(euler, density, speed * velocityDirection_,
                           pressure);
}

void SlipWallEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "SlipWallEulerBoundary3D");
}

Eigen::VectorXd SlipWallEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& eulerEquation = requireEulerEquation(
      equation, "SlipWallEulerBoundary3D::exteriorState");
  const Eigen::Vector3d normal =
      unitNormal(faceGeometry, "SlipWallEulerBoundary3D::exteriorState");
  (void)eulerEquation.pressure(interiorState);

  const Eigen::Vector3d momentum(
      eulerEquation.momentumX(interiorState),
      eulerEquation.momentumY(interiorState),
      eulerEquation.momentumZ(interiorState));
  const Eigen::Vector3d reflectedMomentum =
      momentum - 2.0 * momentum.dot(normal) * normal;
  EulerState3D exterior = interiorState;
  exterior(EulerEquation3D::kMomentumXIndex) = reflectedMomentum.x();
  exterior(EulerEquation3D::kMomentumYIndex) = reflectedMomentum.y();
  exterior(EulerEquation3D::kMomentumZIndex) = reflectedMomentum.z();
  return exterior;
}

void ReflectingWallEulerBoundary3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  (void)requireEulerEquation(equation, "ReflectingWallEulerBoundary3D");
}

Eigen::VectorXd ReflectingWallEulerBoundary3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  SlipWallEulerBoundary3D slipWall;
  return slipWall.exteriorState(equation, faceGeometry, interiorState, time);
}

}  // namespace dgsem
