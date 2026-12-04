#include "dgsem/equations/3d/euler_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dgsem {

EulerEquation3D::EulerEquation3D(double gamma) : gamma_(gamma) {
  if (!std::isfinite(gamma_) || gamma_ <= 1.0) {
    throw std::invalid_argument(
        "EulerEquation3D: gamma must be finite and greater than 1.");
  }
}

void EulerEquation3D::validateStateSize(const Eigen::VectorXd& state,
                                        const char* context) const {
  if (state.size() != numVars()) {
    throw std::invalid_argument(std::string(context) +
                                ": state size mismatch.");
  }
}

EulerState3D EulerEquation3D::primitiveToConservative(
    double densityValue, double velocityXValue, double velocityYValue,
    double velocityZValue, double pressureValue) const {
  if (!std::isfinite(densityValue) || densityValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation3D::primitiveToConservative requires finite density > 0.");
  }
  if (!std::isfinite(pressureValue) || pressureValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation3D::primitiveToConservative requires finite pressure > 0.");
  }
  if (!std::isfinite(velocityXValue) || !std::isfinite(velocityYValue) ||
      !std::isfinite(velocityZValue)) {
    throw std::invalid_argument(
        "EulerEquation3D::primitiveToConservative requires finite velocities.");
  }

  const double velocitySquared = velocityXValue * velocityXValue +
                                 velocityYValue * velocityYValue +
                                 velocityZValue * velocityZValue;
  const double kineticEnergy = 0.5 * densityValue * velocitySquared;
  const double internalEnergy = pressureValue / (gamma_ - 1.0);

  EulerState3D state = EulerState3D::Zero();
  state(kDensityIndex) = densityValue;
  state(kMomentumXIndex) = densityValue * velocityXValue;
  state(kMomentumYIndex) = densityValue * velocityYValue;
  state(kMomentumZIndex) = densityValue * velocityZValue;
  state(kEnergyIndex) = internalEnergy + kineticEnergy;
  if (!state.allFinite()) {
    throw std::overflow_error(
        "EulerEquation3D::primitiveToConservative produced a non-finite state.");
  }
  return state;
}

EulerState3D EulerEquation3D::conservativeToPrimitive(
    const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::conservativeToPrimitive");

  EulerState3D primitive = EulerState3D::Zero();
  primitive(0) = density(state);
  primitive(1) = velocityX(state);
  primitive(2) = velocityY(state);
  primitive(3) = velocityZ(state);
  primitive(4) = pressure(state);
  return primitive;
}

double EulerEquation3D::density(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::density");
  const double densityValue = state(kDensityIndex);
  if (!std::isfinite(densityValue) || densityValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation3D::density requires finite density > 0.");
  }
  return densityValue;
}

double EulerEquation3D::momentumX(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::momentumX");
  const double value = state(kMomentumXIndex);
  if (!std::isfinite(value)) {
    throw std::invalid_argument("EulerEquation3D::momentumX must be finite.");
  }
  return value;
}

double EulerEquation3D::momentumY(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::momentumY");
  const double value = state(kMomentumYIndex);
  if (!std::isfinite(value)) {
    throw std::invalid_argument("EulerEquation3D::momentumY must be finite.");
  }
  return value;
}

double EulerEquation3D::momentumZ(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::momentumZ");
  const double value = state(kMomentumZIndex);
  if (!std::isfinite(value)) {
    throw std::invalid_argument("EulerEquation3D::momentumZ must be finite.");
  }
  return value;
}

double EulerEquation3D::totalEnergy(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation3D::totalEnergy");
  const double value = state(kEnergyIndex);
  if (!std::isfinite(value)) {
    throw std::invalid_argument("EulerEquation3D::totalEnergy must be finite.");
  }
  return value;
}

double EulerEquation3D::velocityX(const Eigen::VectorXd& state) const {
  return momentumX(state) / density(state);
}

double EulerEquation3D::velocityY(const Eigen::VectorXd& state) const {
  return momentumY(state) / density(state);
}

double EulerEquation3D::velocityZ(const Eigen::VectorXd& state) const {
  return momentumZ(state) / density(state);
}

Eigen::Vector3d EulerEquation3D::velocity(const Eigen::VectorXd& state) const {
  return {velocityX(state), velocityY(state), velocityZ(state)};
}

double EulerEquation3D::pressure(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const Eigen::Vector3d velocityValue = velocity(state);
  const double kineticEnergy = 0.5 * densityValue * velocityValue.squaredNorm();
  const double pressureValue =
      (gamma_ - 1.0) * (totalEnergy(state) - kineticEnergy);
  if (!std::isfinite(pressureValue) || pressureValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation3D::pressure requires finite pressure > 0.");
  }
  return pressureValue;
}

double EulerEquation3D::soundSpeed(const Eigen::VectorXd& state) const {
  return std::sqrt(gamma_ * pressure(state) / density(state));
}

double EulerEquation3D::totalEnthalpy(const Eigen::VectorXd& state) const {
  return (totalEnergy(state) + pressure(state)) / density(state);
}

double EulerEquation3D::normalVelocity(const Eigen::VectorXd& state,
                                       const Eigen::Vector3d& normal) const {
  if (!normal.allFinite()) {
    throw std::invalid_argument(
        "EulerEquation3D::normalVelocity requires a finite normal.");
  }
  return velocity(state).dot(normal);
}

Eigen::VectorXd EulerEquation3D::fluxX(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double velocityZValue = velocityZ(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  EulerState3D flux = EulerState3D::Zero();
  flux(kDensityIndex) = densityValue * velocityXValue;
  flux(kMomentumXIndex) =
      densityValue * velocityXValue * velocityXValue + pressureValue;
  flux(kMomentumYIndex) = densityValue * velocityXValue * velocityYValue;
  flux(kMomentumZIndex) = densityValue * velocityXValue * velocityZValue;
  flux(kEnergyIndex) = velocityXValue * (totalEnergyValue + pressureValue);
  return flux;
}

Eigen::VectorXd EulerEquation3D::fluxY(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double velocityZValue = velocityZ(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  EulerState3D flux = EulerState3D::Zero();
  flux(kDensityIndex) = densityValue * velocityYValue;
  flux(kMomentumXIndex) = densityValue * velocityXValue * velocityYValue;
  flux(kMomentumYIndex) =
      densityValue * velocityYValue * velocityYValue + pressureValue;
  flux(kMomentumZIndex) = densityValue * velocityYValue * velocityZValue;
  flux(kEnergyIndex) = velocityYValue * (totalEnergyValue + pressureValue);
  return flux;
}

Eigen::VectorXd EulerEquation3D::fluxZ(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double velocityZValue = velocityZ(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  EulerState3D flux = EulerState3D::Zero();
  flux(kDensityIndex) = densityValue * velocityZValue;
  flux(kMomentumXIndex) = densityValue * velocityXValue * velocityZValue;
  flux(kMomentumYIndex) = densityValue * velocityYValue * velocityZValue;
  flux(kMomentumZIndex) =
      densityValue * velocityZValue * velocityZValue + pressureValue;
  flux(kEnergyIndex) = velocityZValue * (totalEnergyValue + pressureValue);
  return flux;
}

double EulerEquation3D::maxWaveSpeed(const Eigen::VectorXd& minusState,
                                     const Eigen::VectorXd& plusState,
                                     const Eigen::Vector3d& normal) const {
  const auto [speedLeft, speedRight] =
      waveSpeedBounds(minusState, plusState, normal);
  return std::max(std::abs(speedLeft), std::abs(speedRight));
}

std::pair<double, double> EulerEquation3D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateStateSize(minusState, "EulerEquation3D::waveSpeedBounds(minus)");
  validateStateSize(plusState, "EulerEquation3D::waveSpeedBounds(plus)");
  if (!normal.allFinite()) {
    throw std::invalid_argument(
        "EulerEquation3D::waveSpeedBounds requires a finite normal.");
  }
  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return {0.0, 0.0};
  }

  const double minusNormalVelocity = normalVelocity(minusState, normal);
  const double plusNormalVelocity = normalVelocity(plusState, normal);
  const double minusSoundSpeed = soundSpeed(minusState);
  const double plusSoundSpeed = soundSpeed(plusState);
  const double speedLeft = std::min(
      minusNormalVelocity - normalLength * minusSoundSpeed,
      plusNormalVelocity - normalLength * plusSoundSpeed);
  const double speedRight = std::max(
      minusNormalVelocity + normalLength * minusSoundSpeed,
      plusNormalVelocity + normalLength * plusSoundSpeed);
  return {speedLeft, speedRight};
}

}  // namespace dgsem
