#include "dgsem/equations/2d/euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {

EulerEquation2D::EulerEquation2D(double gamma) : gamma_(gamma) {
  if (gamma_ <= 1.0) {
    throw std::invalid_argument("EulerEquation2D: gamma must be greater than 1.");
  }
}

void EulerEquation2D::validateStateSize(const Eigen::VectorXd& state,
                                        const char* context) const {
  if (state.size() != numVars()) {
    throw std::invalid_argument(std::string(context) + ": state size mismatch.");
  }
}

Eigen::Vector4d EulerEquation2D::primitiveToConservative(
    double densityValue, double velocityXValue, double velocityYValue,
    double pressureValue) const {
  if (densityValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation2D::primitiveToConservative requires density > 0.");
  }
  if (pressureValue <= 0.0) {
    throw std::invalid_argument(
        "EulerEquation2D::primitiveToConservative requires pressure > 0.");
  }

  const double velocitySquared =
      velocityXValue * velocityXValue + velocityYValue * velocityYValue;
  const double kineticEnergy = 0.5 * densityValue * velocitySquared;
  const double internalEnergy = pressureValue / (gamma_ - 1.0);

  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  state(kDensityIndex) = densityValue;
  state(kMomentumXIndex) = densityValue * velocityXValue;
  state(kMomentumYIndex) = densityValue * velocityYValue;
  state(kEnergyIndex) = internalEnergy + kineticEnergy;
  return state;
}

Eigen::Vector4d EulerEquation2D::conservativeToPrimitive(
    const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation2D::conservativeToPrimitive");

  Eigen::Vector4d primitive = Eigen::Vector4d::Zero();
  primitive(0) = density(state);
  primitive(1) = velocityX(state);
  primitive(2) = velocityY(state);
  primitive(3) = pressure(state);
  return primitive;
}

double EulerEquation2D::density(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation2D::density");
  const double densityValue = state(kDensityIndex);
  if (densityValue <= 0.0) {
    throw std::invalid_argument("EulerEquation2D::density requires density > 0.");
  }
  return densityValue;
}

double EulerEquation2D::momentumX(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation2D::momentumX");
  return state(kMomentumXIndex);
}

double EulerEquation2D::momentumY(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation2D::momentumY");
  return state(kMomentumYIndex);
}

double EulerEquation2D::totalEnergy(const Eigen::VectorXd& state) const {
  validateStateSize(state, "EulerEquation2D::totalEnergy");
  return state(kEnergyIndex);
}

double EulerEquation2D::velocityX(const Eigen::VectorXd& state) const {
  return momentumX(state) / density(state);
}

double EulerEquation2D::velocityY(const Eigen::VectorXd& state) const {
  return momentumY(state) / density(state);
}

Eigen::Vector2d EulerEquation2D::velocity(const Eigen::VectorXd& state) const {
  return Eigen::Vector2d(velocityX(state), velocityY(state));
}

double EulerEquation2D::pressure(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double totalEnergyValue = totalEnergy(state);
  const double kineticEnergy =
      0.5 * densityValue *
      (velocityXValue * velocityXValue + velocityYValue * velocityYValue);
  const double pressureValue = (gamma_ - 1.0) * (totalEnergyValue - kineticEnergy);
  if (pressureValue <= 0.0) {
    throw std::invalid_argument("EulerEquation2D::pressure requires pressure > 0.");
  }
  return pressureValue;
}

double EulerEquation2D::soundSpeed(const Eigen::VectorXd& state) const {
  return std::sqrt(gamma_ * pressure(state) / density(state));
}

double EulerEquation2D::totalEnthalpy(const Eigen::VectorXd& state) const {
  return (totalEnergy(state) + pressure(state)) / density(state);
}

double EulerEquation2D::normalVelocity(const Eigen::VectorXd& state,
                                       const Eigen::Vector2d& normal) const {
  return velocity(state).dot(normal);
}

Eigen::VectorXd EulerEquation2D::fluxX(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  Eigen::Vector4d fluxValue = Eigen::Vector4d::Zero();
  fluxValue(kDensityIndex) = densityValue * velocityXValue;
  fluxValue(kMomentumXIndex) = densityValue * velocityXValue * velocityXValue + pressureValue;
  fluxValue(kMomentumYIndex) = densityValue * velocityXValue * velocityYValue;
  fluxValue(kEnergyIndex) = velocityXValue * (totalEnergyValue + pressureValue);
  return fluxValue;
}

Eigen::VectorXd EulerEquation2D::fluxY(const Eigen::VectorXd& state) const {
  const double densityValue = density(state);
  const double velocityXValue = velocityX(state);
  const double velocityYValue = velocityY(state);
  const double pressureValue = pressure(state);
  const double totalEnergyValue = totalEnergy(state);

  Eigen::Vector4d fluxValue = Eigen::Vector4d::Zero();
  fluxValue(kDensityIndex) = densityValue * velocityYValue;
  fluxValue(kMomentumXIndex) = densityValue * velocityXValue * velocityYValue;
  fluxValue(kMomentumYIndex) = densityValue * velocityYValue * velocityYValue + pressureValue;
  fluxValue(kEnergyIndex) = velocityYValue * (totalEnergyValue + pressureValue);
  return fluxValue;
}

double EulerEquation2D::maxWaveSpeed(const Eigen::VectorXd& minusState,
                                     const Eigen::VectorXd& plusState,
                                     const Eigen::Vector2d& normal) const {
  const auto [speedLeft, speedRight] = waveSpeedBounds(minusState, plusState, normal);
  return std::max(std::abs(speedLeft), std::abs(speedRight));
}

std::pair<double, double> EulerEquation2D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return {0.0, 0.0};
  }

  const double minusNormalVelocity = normalVelocity(minusState, normal);
  const double plusNormalVelocity = normalVelocity(plusState, normal);
  const double minusSoundSpeed = soundSpeed(minusState);
  const double plusSoundSpeed = soundSpeed(plusState);

  const double sLeft = std::min(minusNormalVelocity - normalLength * minusSoundSpeed,
                                plusNormalVelocity - normalLength * plusSoundSpeed);
  const double sRight = std::max(minusNormalVelocity + normalLength * minusSoundSpeed,
                                 plusNormalVelocity + normalLength * plusSoundSpeed);
  return {sLeft, sRight};
}

}  // namespace dgsem
