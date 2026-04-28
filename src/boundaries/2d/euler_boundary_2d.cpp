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

const EulerPrimitiveState2D& boundaryPrimitiveState(
    Mesh2D::BoundaryTag boundaryTag, const EulerPrimitiveState2D& leftState,
    const EulerPrimitiveState2D& rightState, const EulerPrimitiveState2D& bottomState,
    const EulerPrimitiveState2D& topState, const char* context) {
  switch (boundaryTag) {
    case Mesh2D::kLeftBoundary:
      return leftState;
    case Mesh2D::kRightBoundary:
      return rightState;
    case Mesh2D::kBottomBoundary:
      return bottomState;
    case Mesh2D::kTopBoundary:
      return topState;
    default:
      throw std::invalid_argument(std::string(context) +
                                  ": requires a physical boundary tag.");
  }
}

double boundaryPressure(Mesh2D::BoundaryTag boundaryTag, double leftPressure,
                        double rightPressure, double bottomPressure,
                        double topPressure, const char* context) {
  switch (boundaryTag) {
    case Mesh2D::kLeftBoundary:
      return leftPressure;
    case Mesh2D::kRightBoundary:
      return rightPressure;
    case Mesh2D::kBottomBoundary:
      return bottomPressure;
    case Mesh2D::kTopBoundary:
      return topPressure;
    default:
      throw std::invalid_argument(std::string(context) +
                                  ": requires a physical boundary tag.");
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
  if (boundary->isPeriodic()) {
    throw std::invalid_argument(std::string(context) +
                                ": periodic delegates are not supported here.");
  }
}

}  // namespace

SupersonicInflowEulerBoundary2D::SupersonicInflowEulerBoundary2D(
    EulerPrimitiveState2D leftState, EulerPrimitiveState2D rightState,
    EulerPrimitiveState2D bottomState, EulerPrimitiveState2D topState)
    : leftState_(leftState),
      rightState_(rightState),
      bottomState_(bottomState),
      topState_(topState) {
  validatePrimitiveState(leftState_, "SupersonicInflowEulerBoundary2D(left)");
  validatePrimitiveState(rightState_, "SupersonicInflowEulerBoundary2D(right)");
  validatePrimitiveState(bottomState_, "SupersonicInflowEulerBoundary2D(bottom)");
  validatePrimitiveState(topState_, "SupersonicInflowEulerBoundary2D(top)");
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
  const auto& state = boundaryPrimitiveState(
      faceGeometry.boundaryTag, leftState_, rightState_, bottomState_, topState_,
      "SupersonicInflowEulerBoundary2D::exteriorState");
  return eulerEquation.primitiveToConservative(state.density, state.velocityX,
                                               state.velocityY, state.pressure);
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

SubsonicInflowEulerBoundary2D::SubsonicInflowEulerBoundary2D(
    EulerPrimitiveState2D leftState, EulerPrimitiveState2D rightState,
    EulerPrimitiveState2D bottomState, EulerPrimitiveState2D topState)
    : leftState_(leftState),
      rightState_(rightState),
      bottomState_(bottomState),
      topState_(topState) {
  validatePrimitiveState(leftState_, "SubsonicInflowEulerBoundary2D(left)");
  validatePrimitiveState(rightState_, "SubsonicInflowEulerBoundary2D(right)");
  validatePrimitiveState(bottomState_, "SubsonicInflowEulerBoundary2D(bottom)");
  validatePrimitiveState(topState_, "SubsonicInflowEulerBoundary2D(top)");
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
  const auto& prescribedState = boundaryPrimitiveState(
      faceGeometry.boundaryTag, leftState_, rightState_, bottomState_, topState_,
      "SubsonicInflowEulerBoundary2D::exteriorState");
  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "SubsonicInflowEulerBoundary2D::exteriorState");
  const double gamma = eulerEquation.gamma();
  const double interiorSoundSpeed = eulerEquation.soundSpeed(interiorState);
  const double interiorNormalVelocity =
      eulerEquation.normalVelocity(interiorState, normal);
  const Eigen::Vector2d prescribedVelocity(prescribedState.velocityX,
                                           prescribedState.velocityY);
  const double prescribedNormalVelocity = prescribedVelocity.dot(normal);

  const double outgoingAcousticInvariant =
      interiorNormalVelocity + 2.0 * interiorSoundSpeed / (gamma - 1.0);
  const double boundarySoundSpeed =
      0.5 * (gamma - 1.0) * (outgoingAcousticInvariant - prescribedNormalVelocity);

  double pressure = prescribedState.pressure;
  if (std::isfinite(boundarySoundSpeed) && boundarySoundSpeed > 0.0) {
    pressure = prescribedState.density * boundarySoundSpeed * boundarySoundSpeed / gamma;
  }

  return eulerEquation.primitiveToConservative(
      prescribedState.density, prescribedState.velocityX, prescribedState.velocityY,
      pressure);
}

SubsonicOutflowEulerBoundary2D::SubsonicOutflowEulerBoundary2D(
    double leftPressure, double rightPressure, double bottomPressure,
    double topPressure)
    : leftPressure_(leftPressure),
      rightPressure_(rightPressure),
      bottomPressure_(bottomPressure),
      topPressure_(topPressure) {
  if (leftPressure_ <= 0.0 || rightPressure_ <= 0.0 || bottomPressure_ <= 0.0 ||
      topPressure_ <= 0.0) {
    throw std::invalid_argument(
        "SubsonicOutflowEulerBoundary2D: prescribed pressures must be positive.");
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
  const double pressure =
      boundaryPressure(faceGeometry.boundaryTag, leftPressure_, rightPressure_,
                       bottomPressure_, topPressure_,
                       "SubsonicOutflowEulerBoundary2D::exteriorState");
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
  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal + interiorTangentialVelocity * tangent;

  return eulerEquation.primitiveToConservative(density, boundaryVelocity(0),
                                               boundaryVelocity(1), pressure);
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

  switch (faceGeometry.boundaryTag) {
    case Mesh2D::kLeftBoundary:
    case Mesh2D::kTopBoundary: {
      const EulerPrimitiveState2D& state =
          isPostShockRegion(x, y, eulerEquation, time) ? postShockState_ : preShockState_;
      return eulerEquation.primitiveToConservative(state.density, state.velocityX,
                                                   state.velocityY, state.pressure);
    }
    case Mesh2D::kBottomBoundary:
      if (isBottomInflowRegion(x)) {
        return eulerEquation.primitiveToConservative(
            postShockState_.density, postShockState_.velocityX,
            postShockState_.velocityY, postShockState_.pressure);
      }
      return wallBoundary_->exteriorState(equation, faceGeometry, interiorState, time);
    case Mesh2D::kRightBoundary:
      return rightBoundary_->exteriorState(equation, faceGeometry, interiorState, time);
    default:
      throw std::invalid_argument(
          "DoubleMachReflectionBoundary2D requires a physical boundary tag.");
  }
}

}  // namespace dgsem
