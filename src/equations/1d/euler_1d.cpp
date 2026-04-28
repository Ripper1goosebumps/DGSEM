#include "dgsem/equations/1d/euler_1d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {

EulerEquation1D::EulerEquation1D(double gamma) : gamma_(gamma) {
  if (gamma_ <= 1.0) {
    throw std::invalid_argument("EulerEquation1D: gamma must be greater than 1.");
  }
}

void EulerEquation1D::validateStateSize(const Eigen::VectorXd& state,
                                        const char* context) const {
  if (state.size() != numVars()) {
    throw std::invalid_argument(std::string(context) + ": state size mismatch.");
  }
}

Eigen::Vector3d EulerEquation1D::primitiveToConservative(double densityValue,
                                                         double velocityValue,
                                                         double pressureValue) const {
  if (densityValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation1D::primitiveToConservative requires density > 0.");
  }
  if (pressureValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation1D::primitiveToConservative requires pressure > 0.");
  }

  const double kineticEnergy = 0.5 * densityValue * velocityValue * velocityValue;
  const double internalEnergy = pressureValue / (gamma_ - 1.0);

  Eigen::Vector3d state = Eigen::Vector3d::Zero();
  state(kDensityIndex) = densityValue;
  state(kMomentumIndex) = densityValue * velocityValue;
  state(kEnergyIndex) = internalEnergy + kineticEnergy;
  return state;
}

Eigen::Vector3d EulerEquation1D::conservativeToPrimitive(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation1D::conservativeToPrimitive");

  const double densityValue = density(state);
  const double velocityValue = velocity(state);
  const double pressureValue = pressure(state);

  Eigen::Vector3d primitive = Eigen::Vector3d::Zero();
  primitive(0) = densityValue;
  primitive(1) = velocityValue;
  primitive(2) = pressureValue;
  return primitive;
}

double EulerEquation1D::density(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation1D::density");
  const double densityValue = state(kDensityIndex);
  if (densityValue <= 0.0) {
    throw std::invalid_argument("EulerEquation1D::density requires density > 0.");
  }
  return densityValue;
}

double EulerEquation1D::momentum(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation1D::momentum");
  return state(kMomentumIndex);
}

double EulerEquation1D::totalEnergy(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation1D::totalEnergy");
  return state(kEnergyIndex);
}

double EulerEquation1D::velocity(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  return momentum(state) / densityValue;
}

double EulerEquation1D::pressure(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityValue = velocity(state);
  const double totalEnergyValue = totalEnergy(state);
  const double pressureValue =
      (gamma_ - 1.0) * (totalEnergyValue - 0.5 * densityValue * velocityValue * velocityValue);
  if (pressureValue <= 0.0) {
    throw std::invalid_argument("EulerEquation1D::pressure requires pressure > 0.");
  }
  return pressureValue;
}

double EulerEquation1D::soundSpeed(const Eigen::VectorXd& state) const {
  return std::sqrt(gamma_ * pressure(state) / density(state));
}

double EulerEquation1D::totalEnthalpy(const Eigen::VectorXd& state) const {
  return (totalEnergy(state) + pressure(state)) / density(state);
}

Eigen::VectorXd EulerEquation1D::flux(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityValue = velocity(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  Eigen::Vector3d fluxValue = Eigen::Vector3d::Zero();
  fluxValue(kDensityIndex) = densityValue * velocityValue;
  fluxValue(kMomentumIndex) = densityValue * velocityValue * velocityValue + pressureValue;
  fluxValue(kEnergyIndex) = velocityValue * (totalEnergyValue + pressureValue);
  return fluxValue;
}

double EulerEquation1D::maxWaveSpeed(const Eigen::VectorXd& left,
                                     const Eigen::VectorXd& right) const {
  const double leftSpeed = std::abs(velocity(left)) + soundSpeed(left);
  const double rightSpeed = std::abs(velocity(right)) + soundSpeed(right);
  return std::max(leftSpeed, rightSpeed);
}

std::pair<double, double> EulerEquation1D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    double normal) const {
  const double minusNormalVelocity = normal * velocity(minusState);
  const double plusNormalVelocity = normal * velocity(plusState);
  const double minusSoundSpeed = soundSpeed(minusState);
  const double plusSoundSpeed = soundSpeed(plusState);

  const double sLeft = std::min(minusNormalVelocity - minusSoundSpeed,
                                plusNormalVelocity - plusSoundSpeed);
  const double sRight = std::max(minusNormalVelocity + minusSoundSpeed,
                                 plusNormalVelocity + plusSoundSpeed);
  return {sLeft, sRight};
}

}  // namespace dgsem
