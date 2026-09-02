#include "dgsem/boundaries/2d/pressure_equilibrium_boundary_2d.hpp"

#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

using Equation = PressureEquilibriumMulticomponentEulerEquation2D;

const Equation& requireEquation(const HyperbolicEquation2D& equation,
                                const char* context) {
  const auto* pressureEquilibrium =
      dynamic_cast<const Equation*>(&equation);
  if (pressureEquilibrium == nullptr) {
    throw std::invalid_argument(
        std::string(context) +
        ": requires PressureEquilibriumMulticomponentEulerEquation2D.");
  }
  return *pressureEquilibrium;
}

void validateState(const Equation& equation,
                   const Eigen::VectorXd& state,
                   const char* context) {
  if (!equation.isAdmissible(
          state, 0.0, 1.0e-14, 1.0e-14, 1.0e-14)) {
    throw std::invalid_argument(
        std::string(context) + ": state is not admissible.");
  }
}

Eigen::Vector2d unitNormal(
    const HyperbolicFaceGeometry2D& faceGeometry,
    const char* context) {
  const double length = faceGeometry.outwardNormal.norm();
  if (!(length > 0.0) || !std::isfinite(length)) {
    throw std::invalid_argument(
        std::string(context) + ": outward normal is invalid.");
  }
  return faceGeometry.outwardNormal / length;
}

double gammaForMassFractions(const Equation& equation,
                             const Eigen::VectorXd& massFractions) {
  const double cv = massFractions.dot(equation.heatCapacitiesCv());
  const double cp = massFractions.dot(equation.heatCapacitiesCp());
  const double gamma = cp / cv;
  if (!(gamma > 1.0) || !std::isfinite(gamma)) {
    throw std::runtime_error(
        "Pressure-equilibrium boundary produced invalid gamma.");
  }
  return gamma;
}

}  // namespace

PressureEquilibriumFixedStateBoundary2D::
    PressureEquilibriumFixedStateBoundary2D(Eigen::VectorXd state)
    : state_(std::move(state)) {
  if (state_.size() == 0 || !state_.allFinite()) {
    throw std::invalid_argument(
        "Pressure-equilibrium fixed boundary requires a finite state.");
  }
}

void PressureEquilibriumFixedStateBoundary2D::validateForEquation(
    const HyperbolicEquation2D& genericEquation) const {
  const auto& equation = requireEquation(genericEquation, name().c_str());
  validateState(equation, state_, name().c_str());
}

Eigen::VectorXd PressureEquilibriumFixedStateBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)faceGeometry;
  (void)interiorState;
  (void)time;
  validateForEquation(equation);
  return state_;
}

void PressureEquilibriumSlipWallBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  (void)requireEquation(equation, name().c_str());
}

Eigen::VectorXd PressureEquilibriumSlipWallBoundary2D::exteriorState(
    const HyperbolicEquation2D& genericEquation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& equation = requireEquation(genericEquation, name().c_str());
  validateState(equation, interiorState, name().c_str());
  const Eigen::Vector2d normal = unitNormal(faceGeometry, name().c_str());
  const Eigen::Vector2d velocity = equation.velocity(interiorState);
  const Eigen::Vector2d reflected =
      velocity - 2.0 * velocity.dot(normal) * normal;
  return equation.primitiveToConservativeWithTheta(
      reflected(0), reflected(1), equation.pressure(interiorState),
      equation.partialDensities(interiorState),
      equation.theta(interiorState));
}

PressureEquilibriumCharacteristicFarfieldBoundary2D::
    PressureEquilibriumCharacteristicFarfieldBoundary2D(
        Eigen::VectorXd referenceState)
    : referenceState_(std::move(referenceState)) {
  if (referenceState_.size() == 0 || !referenceState_.allFinite()) {
    throw std::invalid_argument(
        "Pressure-equilibrium farfield requires a finite reference state.");
  }
}

void PressureEquilibriumCharacteristicFarfieldBoundary2D::
    validateForEquation(const HyperbolicEquation2D& genericEquation) const {
  const auto& equation = requireEquation(genericEquation, name().c_str());
  validateState(equation, referenceState_, name().c_str());
  if (!(equation.velocity(referenceState_).norm() <
        equation.soundSpeed(referenceState_))) {
    throw std::invalid_argument(
        "Pressure-equilibrium farfield reference state must be subsonic.");
  }
}

Eigen::VectorXd
PressureEquilibriumCharacteristicFarfieldBoundary2D::exteriorState(
    const HyperbolicEquation2D& genericEquation,
    const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)time;
  const auto& equation =
      requireEquation(genericEquation, name().c_str());
  validateForEquation(genericEquation);
  validateState(equation, interiorState, name().c_str());

  const Eigen::Vector2d normal = unitNormal(faceGeometry, name().c_str());
  const Eigen::Vector2d tangent(-normal(1), normal(0));
  const Eigen::Vector2d interiorVelocity = equation.velocity(interiorState);
  const Eigen::Vector2d referenceVelocity = equation.velocity(referenceState_);
  const double interiorNormalVelocity = interiorVelocity.dot(normal);
  const double referenceNormalVelocity = referenceVelocity.dot(normal);
  const double interiorSoundSpeed = equation.soundSpeed(interiorState);

  if (interiorNormalVelocity >= interiorSoundSpeed) {
    return interiorState;
  }
  if (interiorNormalVelocity <= -interiorSoundSpeed) {
    return referenceState_;
  }

  const bool backflow = interiorNormalVelocity < 0.0;
  const double interiorDensity = equation.density(interiorState);
  const double referenceDensity = equation.density(referenceState_);
  const double interiorPressure = equation.pressure(interiorState);
  const double referencePressure = equation.pressure(referenceState_);
  const Eigen::VectorXd interiorMassFractions =
      equation.partialDensities(interiorState) / interiorDensity;
  const Eigen::VectorXd referenceMassFractions =
      equation.partialDensities(referenceState_) / referenceDensity;
  const Eigen::VectorXd boundaryMassFractions =
      backflow ? referenceMassFractions : interiorMassFractions;
  const double gamma =
      gammaForMassFractions(equation, boundaryMassFractions);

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
        "Pressure-equilibrium farfield produced invalid sound speed.");
  }

  const double entropyDensity =
      backflow ? referenceDensity : interiorDensity;
  const double entropyPressure =
      backflow ? referencePressure : interiorPressure;
  const double entropy =
      entropyPressure / std::pow(entropyDensity, gamma);
  const double boundaryDensity = std::pow(
      boundarySoundSpeed * boundarySoundSpeed / (gamma * entropy),
      1.0 / (gamma - 1.0));
  const double boundaryPressure =
      entropy * std::pow(boundaryDensity, gamma);
  if (!(boundaryDensity > 0.0) || !std::isfinite(boundaryDensity) ||
      !(boundaryPressure > 0.0) || !std::isfinite(boundaryPressure)) {
    throw std::runtime_error(
        "Pressure-equilibrium farfield produced a nonphysical state.");
  }

  const double tangentialVelocity =
      (backflow ? referenceVelocity : interiorVelocity).dot(tangent);
  const Eigen::Vector2d boundaryVelocity =
      boundaryNormalVelocity * normal + tangentialVelocity * tangent;
  return equation.primitiveToConservative(
      boundaryVelocity(0), boundaryVelocity(1), boundaryPressure,
      boundaryDensity * boundaryMassFractions);
}

}  // namespace dgsem
