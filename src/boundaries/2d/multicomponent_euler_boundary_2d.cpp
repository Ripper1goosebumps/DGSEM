#include "dgsem/boundaries/2d/multicomponent_euler_boundary_2d.hpp"

#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

const MulticomponentEulerEquation2D& requireMulticomponentEulerEquation(
    const HyperbolicEquation2D& equation, const char* context) {
  const auto* multicomponent =
      dynamic_cast<const MulticomponentEulerEquation2D*>(&equation);
  if (multicomponent == nullptr) {
    throw std::invalid_argument(std::string(context) +
                                ": requires MulticomponentEulerEquation2D.");
  }
  return *multicomponent;
}

Eigen::Vector2d unitNormal(
    const HyperbolicFaceGeometry2D& faceGeometry, const char* context) {
  const double norm = faceGeometry.outwardNormal.norm();
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    throw std::invalid_argument(std::string(context) +
                                ": outward normal must be finite and nonzero.");
  }
  return faceGeometry.outwardNormal / norm;
}

Eigen::Vector2d tangentFromNormal(const Eigen::Vector2d& normal) {
  return {-normal(1), normal(0)};
}

void validateState(const MulticomponentEulerEquation2D& equation,
                   const Eigen::VectorXd& state, const char* context) {
  if (state.size() != equation.numVars() || !state.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": state shape or values are invalid.");
  }
  const Eigen::VectorXd partialDensities =
      equation.partialDensities(state);
  if ((partialDensities.array() <= 0.0).any() ||
      !(equation.pressure(state) > 0.0) ||
      !(equation.soundSpeed(state) > 0.0)) {
    throw std::invalid_argument(std::string(context) +
                                ": state must be thermodynamically admissible.");
  }
}

double mixtureGamma(const MulticomponentEulerEquation2D& equation,
                    const Eigen::VectorXd& massFractions) {
  const double cv = massFractions.dot(equation.heatCapacitiesCv());
  const double cp = massFractions.dot(equation.heatCapacitiesCp());
  const double gamma = cp / cv;
  if (!(gamma > 1.0) || !std::isfinite(gamma)) {
    throw std::runtime_error(
        "Multicomponent characteristic boundary produced invalid mixture gamma.");
  }
  return gamma;
}

}  // namespace

MulticomponentCharacteristicFarfieldBoundary2D::
    MulticomponentCharacteristicFarfieldBoundary2D(
        Eigen::VectorXd referenceState)
    : referenceState_(std::move(referenceState)) {
  if (referenceState_.size() == 0 || !referenceState_.allFinite()) {
    throw std::invalid_argument(
        "MulticomponentCharacteristicFarfieldBoundary2D requires a finite, "
        "nonempty reference state.");
  }
}

void MulticomponentCharacteristicFarfieldBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  const auto& multicomponent = requireMulticomponentEulerEquation(
      equation, "MulticomponentCharacteristicFarfieldBoundary2D");
  validateState(multicomponent, referenceState_,
                "MulticomponentCharacteristicFarfieldBoundary2D(reference)");
  if (!(multicomponent.velocity(referenceState_).norm() <
        multicomponent.soundSpeed(referenceState_))) {
    throw std::invalid_argument(
        "MulticomponentCharacteristicFarfieldBoundary2D requires a "
        "subsonic reference state.");
  }
}

Eigen::VectorXd
MulticomponentCharacteristicFarfieldBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& multicomponent = requireMulticomponentEulerEquation(
      equation,
      "MulticomponentCharacteristicFarfieldBoundary2D::exteriorState");
  validateForEquation(equation);
  validateState(
      multicomponent, interiorState,
      "MulticomponentCharacteristicFarfieldBoundary2D(interior)");

  const Eigen::Vector2d normal = unitNormal(
      faceGeometry,
      "MulticomponentCharacteristicFarfieldBoundary2D::exteriorState");
  const Eigen::Vector2d tangent = tangentFromNormal(normal);
  const Eigen::Vector2d interiorVelocity =
      multicomponent.velocity(interiorState);
  const Eigen::Vector2d referenceVelocity =
      multicomponent.velocity(referenceState_);
  const double interiorNormalVelocity = interiorVelocity.dot(normal);
  const double referenceNormalVelocity = referenceVelocity.dot(normal);
  const double interiorSoundSpeed =
      multicomponent.soundSpeed(interiorState);

  if (interiorNormalVelocity >= interiorSoundSpeed) {
    return interiorState;
  }
  if (interiorNormalVelocity <= -interiorSoundSpeed) {
    return referenceState_;
  }

  const double interiorDensity = multicomponent.density(interiorState);
  const double referenceDensity = multicomponent.density(referenceState_);
  const double interiorPressure = multicomponent.pressure(interiorState);
  const double referencePressure = multicomponent.pressure(referenceState_);
  const bool backflow = interiorNormalVelocity < 0.0;

  const Eigen::VectorXd interiorMassFractions =
      multicomponent.partialDensities(interiorState) / interiorDensity;
  const Eigen::VectorXd referenceMassFractions =
      multicomponent.partialDensities(referenceState_) / referenceDensity;
  const Eigen::VectorXd boundaryMassFractions =
      backflow ? referenceMassFractions : interiorMassFractions;
  const double gamma = mixtureGamma(multicomponent, boundaryMassFractions);

  // A single locally frozen mixture gamma is used to define both acoustic
  // invariants. This is exact when the boundary composition is uniform, as it
  // is for the air state at the shock-bubble outflow, and remains a robust
  // characteristic approximation if weak composition disturbances arrive.
  const double interiorAcousticSpeed =
      std::sqrt(gamma * interiorPressure / interiorDensity);
  const double referenceAcousticSpeed =
      std::sqrt(gamma * referencePressure / referenceDensity);
  const double outgoingInvariant =
      interiorNormalVelocity +
      2.0 * interiorAcousticSpeed / (gamma - 1.0);
  const double incomingInvariant =
      referenceNormalVelocity -
      2.0 * referenceAcousticSpeed / (gamma - 1.0);
  const double boundaryNormalVelocity =
      0.5 * (outgoingInvariant + incomingInvariant);
  const double boundarySoundSpeed =
      0.25 * (gamma - 1.0) *
      (outgoingInvariant - incomingInvariant);
  if (!(boundarySoundSpeed > 0.0) ||
      !std::isfinite(boundarySoundSpeed)) {
    throw std::runtime_error(
        "Multicomponent characteristic boundary produced invalid sound speed.");
  }

  const double entropySourceDensity =
      backflow ? referenceDensity : interiorDensity;
  const double entropySourcePressure =
      backflow ? referencePressure : interiorPressure;
  const double entropy = entropySourcePressure /
                         std::pow(entropySourceDensity, gamma);
  const double boundaryDensity = std::pow(
      boundarySoundSpeed * boundarySoundSpeed / (gamma * entropy),
      1.0 / (gamma - 1.0));
  const double boundaryPressure =
      entropy * std::pow(boundaryDensity, gamma);
  if (!(boundaryDensity > 0.0) || !std::isfinite(boundaryDensity) ||
      !(boundaryPressure > 0.0) || !std::isfinite(boundaryPressure)) {
    throw std::runtime_error(
        "Multicomponent characteristic boundary produced a nonphysical state.");
  }

  const double boundaryTangentialVelocity =
      (backflow ? referenceVelocity : interiorVelocity).dot(tangent);
  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal +
      boundaryTangentialVelocity * tangent;
  const Eigen::VectorXd boundaryPartialDensities =
      boundaryDensity * boundaryMassFractions;
  return multicomponent.primitiveToConservative(
      boundaryVelocity(0), boundaryVelocity(1), boundaryPressure,
      boundaryPartialDensities);
}

}  // namespace dgsem
