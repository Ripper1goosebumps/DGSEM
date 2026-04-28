#include "dgsem/boundaries/1d/euler_boundary_1d.hpp"

#include "dgsem/equations/1d/euler_1d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {

namespace {

const EulerEquation1D& requireEulerEquation(const HyperbolicEquation1D& equation,
                                            const char* context) {
  const auto* eulerEquation = dynamic_cast<const EulerEquation1D*>(&equation);
  if (!eulerEquation) {
    throw std::invalid_argument(std::string(context) + ": requires EulerEquation1D.");
  }
  return *eulerEquation;
}

void validatePrimitiveState(const EulerPrimitiveState1D& state, const char* context) {
  if (state.density <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": density must be positive.");
  }
  if (state.pressure <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": pressure must be positive.");
  }
}

double toNormalVelocity(const HyperbolicFaceGeometry1D& faceGeometry,
                        double physicalVelocity) {
  return faceGeometry.outwardNormal * physicalVelocity;
}

double toPhysicalVelocity(const HyperbolicFaceGeometry1D& faceGeometry,
                          double normalVelocity) {
  return faceGeometry.outwardNormal * normalVelocity;
}

}  // namespace

SupersonicInflowEulerBoundary1D::SupersonicInflowEulerBoundary1D(
    EulerPrimitiveState1D leftState, EulerPrimitiveState1D rightState)
    : leftState_(leftState), rightState_(rightState) {
  validatePrimitiveState(leftState_, "SupersonicInflowEulerBoundary1D(left)");
  validatePrimitiveState(rightState_, "SupersonicInflowEulerBoundary1D(right)");
}

void SupersonicInflowEulerBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicInflowEulerBoundary1D");
}

Eigen::VectorXd SupersonicInflowEulerBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  (void)interiorState;
  const auto& eulerEquation =
      requireEulerEquation(equation, "SupersonicInflowEulerBoundary1D::exteriorState");
  const auto& boundaryState =
      faceGeometry.side == HyperbolicBoundarySide1D::Left ? leftState_ : rightState_;
  return eulerEquation.primitiveToConservative(boundaryState.density, boundaryState.velocity,
                                               boundaryState.pressure);
}

void SupersonicOutflowEulerBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)requireEulerEquation(equation, "SupersonicOutflowEulerBoundary1D");
}

Eigen::VectorXd SupersonicOutflowEulerBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  (void)requireEulerEquation(equation, "SupersonicOutflowEulerBoundary1D::exteriorState");
  (void)faceGeometry;
  return interiorState;
}

SubsonicInflowEulerBoundary1D::SubsonicInflowEulerBoundary1D(double leftDensity,
                                                             double leftVelocity,
                                                             double rightDensity,
                                                             double rightVelocity)
    : leftDensity_(leftDensity),
      leftVelocity_(leftVelocity),
      rightDensity_(rightDensity),
      rightVelocity_(rightVelocity) {
  if (leftDensity_ <= 0.0 || rightDensity_ <= 0.0) {
    throw std::invalid_argument(
        "SubsonicInflowEulerBoundary1D: prescribed densities must be positive.");
  }
}

void SubsonicInflowEulerBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicInflowEulerBoundary1D");
}

Eigen::VectorXd SubsonicInflowEulerBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "SubsonicInflowEulerBoundary1D::exteriorState");
  const double density =
      faceGeometry.side == HyperbolicBoundarySide1D::Left ? leftDensity_ : rightDensity_;
  const double velocity =
      faceGeometry.side == HyperbolicBoundarySide1D::Left ? leftVelocity_ : rightVelocity_;
  const double gamma = eulerEquation.gamma();
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity =
      toNormalVelocity(faceGeometry, eulerEquation.velocity(interiorState));
  const double prescribedNormalVelocity =
      toNormalVelocity(faceGeometry, velocity);

  // For subsonic inflow, the outgoing acoustic characteristic is taken from the interior,
  // while density and velocity are prescribed from outside.
  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundarySoundSpeed =
      0.5 * (gamma - 1.0) * (outgoingAcousticInvariant - prescribedNormalVelocity);

  double pressure = eulerEquation.pressure(interiorState);
  if (std::isfinite(boundarySoundSpeed) && boundarySoundSpeed > 0.0) {
    pressure = density * boundarySoundSpeed * boundarySoundSpeed / gamma;
  }

  return eulerEquation.primitiveToConservative(density, velocity, pressure);
}

SubsonicOutflowEulerBoundary1D::SubsonicOutflowEulerBoundary1D(double leftPressure,
                                                               double rightPressure)
    : leftPressure_(leftPressure), rightPressure_(rightPressure) {
  if (leftPressure_ <= 0.0 || rightPressure_ <= 0.0) {
    throw std::invalid_argument(
        "SubsonicOutflowEulerBoundary1D: prescribed pressures must be positive.");
  }
}

void SubsonicOutflowEulerBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)requireEulerEquation(equation, "SubsonicOutflowEulerBoundary1D");
}

Eigen::VectorXd SubsonicOutflowEulerBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "SubsonicOutflowEulerBoundary1D::exteriorState");
  const double gamma = eulerEquation.gamma();
  const double interiorDensity = eulerEquation.density(interiorState);
  const double interiorVelocity = eulerEquation.velocity(interiorState);
  const double interiorPressure = eulerEquation.pressure(interiorState);
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity =
      toNormalVelocity(faceGeometry, interiorVelocity);
  const double pressure =
      faceGeometry.side == HyperbolicBoundarySide1D::Left ? leftPressure_ : rightPressure_;

  // For subsonic outflow, the incoming acoustic characteristic is set by the prescribed
  // pressure, while entropy and the outgoing acoustic characteristic come from the interior.
  const double entropy =
      interiorPressure / std::pow(interiorDensity, gamma);
  double density = interiorDensity;
  if (std::isfinite(entropy) && entropy > 0.0) {
    const double characteristicDensity = std::pow(pressure / entropy, 1.0 / gamma);
    if (std::isfinite(characteristicDensity) && characteristicDensity > 0.0) {
      density = characteristicDensity;
    }
  }

  const double boundarySoundSpeed = std::sqrt(gamma * pressure / density);
  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      outgoingAcousticInvariant - 2.0 * boundarySoundSpeed / (gamma - 1.0);

  const double velocity = std::isfinite(boundaryNormalVelocity)
                              ? toPhysicalVelocity(faceGeometry, boundaryNormalVelocity)
                              : interiorVelocity;
  return eulerEquation.primitiveToConservative(density, velocity, pressure);
}

void ReflectingWallEulerBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)requireEulerEquation(equation, "ReflectingWallEulerBoundary1D");
}

Eigen::VectorXd ReflectingWallEulerBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "ReflectingWallEulerBoundary1D::exteriorState");
  const double density = eulerEquation.density(interiorState);
  const double velocity = eulerEquation.velocity(interiorState);
  const double pressure = eulerEquation.pressure(interiorState);
  const double normalVelocity = faceGeometry.outwardNormal * velocity;
  const double reflectedVelocity =
      velocity - 2.0 * faceGeometry.outwardNormal * normalVelocity;

  return eulerEquation.primitiveToConservative(density, reflectedVelocity, pressure);
}

}  // namespace dgsem
