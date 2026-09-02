#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {

MulticomponentEulerEquation2D::MulticomponentEulerEquation2D(
    Eigen::VectorXd gammas, Eigen::VectorXd gasConstants)
    : gammas_(std::move(gammas)),
      gasConstants_(std::move(gasConstants)) {
  if (gammas_.size() < 1 || gammas_.size() != gasConstants_.size()) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires equally-sized nonempty "
        "gamma and gas-constant vectors.");
  }
  if (!gammas_.allFinite() || !gasConstants_.allFinite() ||
      (gammas_.array() <= 1.0).any() ||
      (gasConstants_.array() <= 0.0).any()) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires gamma_k > 1 and R_k > 0.");
  }
  cv_ = gasConstants_.array() / (gammas_.array() - 1.0);
  cp_ = cv_ + gasConstants_;
}

void MulticomponentEulerEquation2D::validateStateSize(
    const Eigen::VectorXd& state, const char* context) const {
  if (state.size() != numVars()) {
    throw std::invalid_argument(std::string(context) +
                                ": state size mismatch.");
  }
  if (!state.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": state contains a non-finite value.");
  }
}

void MulticomponentEulerEquation2D::validatePartialDensities(
    const Eigen::VectorXd& values, const char* context) const {
  if (values.size() != numComponents() || !values.allFinite() ||
      (values.array() <= 0.0).any()) {
    throw std::invalid_argument(std::string(context) +
                                ": all partial densities must be positive "
                                "and finite.");
  }
}

int MulticomponentEulerEquation2D::partialDensityIndex(
    int component) const {
  if (component < 0 || component >= numComponents()) {
    throw std::out_of_range(
        "MulticomponentEulerEquation2D component index is out of range.");
  }
  return kFirstPartialDensityIndex + component;
}

Eigen::VectorXd MulticomponentEulerEquation2D::primitiveToConservative(
    double velocityXValue, double velocityYValue, double pressureValue,
    const Eigen::VectorXd& partialDensityValues) const {
  validatePartialDensities(
      partialDensityValues,
      "MulticomponentEulerEquation2D::primitiveToConservative");
  if (!(pressureValue > 0.0) || !std::isfinite(pressureValue) ||
      !std::isfinite(velocityXValue) || !std::isfinite(velocityYValue)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D::primitiveToConservative requires "
        "finite velocities and pressure > 0.");
  }

  const double rho = partialDensityValues.sum();
  const double rhoR = partialDensityValues.dot(gasConstants_);
  const double rhoCv = partialDensityValues.dot(cv_);
  const double temperatureValue = pressureValue / rhoR;
  const double internalEnergy = temperatureValue * rhoCv;
  const double kineticEnergy =
      0.5 * rho *
      (velocityXValue * velocityXValue + velocityYValue * velocityYValue);

  Eigen::VectorXd state(numVars());
  state(kMomentumXIndex) = rho * velocityXValue;
  state(kMomentumYIndex) = rho * velocityYValue;
  state(kEnergyIndex) = internalEnergy + kineticEnergy;
  state.tail(numComponents()) = partialDensityValues;
  return state;
}

Eigen::VectorXd MulticomponentEulerEquation2D::conservativeToPrimitive(
    const Eigen::VectorXd& state) const {
  Eigen::VectorXd primitive(numVars());
  primitive(0) = velocityX(state);
  primitive(1) = velocityY(state);
  primitive(2) = pressure(state);
  primitive.tail(numComponents()) = partialDensities(state);
  return primitive;
}

double MulticomponentEulerEquation2D::partialDensity(
    const Eigen::VectorXd& state, int component) const {
  validateStateSize(state, "MulticomponentEulerEquation2D::partialDensity");
  return state(partialDensityIndex(component));
}

Eigen::VectorXd MulticomponentEulerEquation2D::partialDensities(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "MulticomponentEulerEquation2D::partialDensities");
  return state.tail(numComponents());
}

double MulticomponentEulerEquation2D::density(
    const Eigen::VectorXd& state) const {
  const Eigen::VectorXd values = partialDensities(state);
  const double rho = values.sum();
  if (!(rho > 0.0) || !std::isfinite(rho)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D::density requires total density > 0.");
  }
  return rho;
}

double MulticomponentEulerEquation2D::momentumX(
    const Eigen::VectorXd& state) const {
  validateStateSize(state, "MulticomponentEulerEquation2D::momentumX");
  return state(kMomentumXIndex);
}

double MulticomponentEulerEquation2D::momentumY(
    const Eigen::VectorXd& state) const {
  validateStateSize(state, "MulticomponentEulerEquation2D::momentumY");
  return state(kMomentumYIndex);
}

double MulticomponentEulerEquation2D::totalEnergy(
    const Eigen::VectorXd& state) const {
  validateStateSize(state, "MulticomponentEulerEquation2D::totalEnergy");
  return state(kEnergyIndex);
}

double MulticomponentEulerEquation2D::velocityX(
    const Eigen::VectorXd& state) const {
  return momentumX(state) / density(state);
}

double MulticomponentEulerEquation2D::velocityY(
    const Eigen::VectorXd& state) const {
  return momentumY(state) / density(state);
}

Eigen::Vector2d MulticomponentEulerEquation2D::velocity(
    const Eigen::VectorXd& state) const {
  return {velocityX(state), velocityY(state)};
}

double MulticomponentEulerEquation2D::internalEnergyDensity(
    const Eigen::VectorXd& state) const {
  const double rho = density(state);
  const double kineticEnergy =
      0.5 * (momentumX(state) * momentumX(state) +
             momentumY(state) * momentumY(state)) /
      rho;
  const double internal = totalEnergy(state) - kineticEnergy;
  if (!(internal > 0.0) || !std::isfinite(internal)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires positive internal energy.");
  }
  return internal;
}

double MulticomponentEulerEquation2D::temperature(
    const Eigen::VectorXd& state) const {
  const Eigen::VectorXd values = partialDensities(state);
  const double rhoCv = values.dot(cv_);
  if (!(rhoCv > 0.0) || !std::isfinite(rhoCv)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires positive mixture rho*cv.");
  }
  const double value = internalEnergyDensity(state) / rhoCv;
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires positive temperature.");
  }
  return value;
}

double MulticomponentEulerEquation2D::pressure(
    const Eigen::VectorXd& state) const {
  const double rhoR = partialDensities(state).dot(gasConstants_);
  const double value = temperature(state) * rhoR;
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires positive pressure.");
  }
  return value;
}

double MulticomponentEulerEquation2D::totalGamma(
    const Eigen::VectorXd& state) const {
  const Eigen::VectorXd values = partialDensities(state);
  const double rhoCv = values.dot(cv_);
  const double rhoCp = values.dot(cp_);
  const double value = rhoCp / rhoCv;
  if (!(value > 1.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "MulticomponentEulerEquation2D requires mixture gamma > 1.");
  }
  return value;
}

double MulticomponentEulerEquation2D::soundSpeed(
    const Eigen::VectorXd& state) const {
  return std::sqrt(totalGamma(state) * pressure(state) / density(state));
}

double MulticomponentEulerEquation2D::normalVelocity(
    const Eigen::VectorXd& state, const Eigen::Vector2d& normal) const {
  return velocity(state).dot(normal);
}

Eigen::VectorXd MulticomponentEulerEquation2D::fluxX(
    const Eigen::VectorXd& state) const {
  const double u = velocityX(state);
  const double v = velocityY(state);
  const double p = pressure(state);
  Eigen::VectorXd flux(numVars());
  flux(kMomentumXIndex) = momentumX(state) * u + p;
  flux(kMomentumYIndex) = momentumY(state) * u;
  flux(kEnergyIndex) = (totalEnergy(state) + p) * u;
  for (int component = 0; component < numComponents(); ++component) {
    flux(partialDensityIndex(component)) =
        partialDensity(state, component) * u;
  }
  return flux;
}

Eigen::VectorXd MulticomponentEulerEquation2D::fluxY(
    const Eigen::VectorXd& state) const {
  const double u = velocityX(state);
  const double v = velocityY(state);
  const double p = pressure(state);
  Eigen::VectorXd flux(numVars());
  flux(kMomentumXIndex) = momentumX(state) * v;
  flux(kMomentumYIndex) = momentumY(state) * v + p;
  flux(kEnergyIndex) = (totalEnergy(state) + p) * v;
  for (int component = 0; component < numComponents(); ++component) {
    flux(partialDensityIndex(component)) =
        partialDensity(state, component) * v;
  }
  return flux;
}

std::pair<double, double> MulticomponentEulerEquation2D::waveSpeedBounds(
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
  return {
      std::min(minusNormalVelocity - normalLength * minusSoundSpeed,
               plusNormalVelocity - normalLength * plusSoundSpeed),
      std::max(minusNormalVelocity + normalLength * minusSoundSpeed,
               plusNormalVelocity + normalLength * plusSoundSpeed)};
}

double MulticomponentEulerEquation2D::maxWaveSpeed(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const auto bounds = waveSpeedBounds(minusState, plusState, normal);
  return std::max(std::abs(bounds.first), std::abs(bounds.second));
}

bool MulticomponentEulerEquation2D::isAdmissible(
    const Eigen::VectorXd& state, double partialDensityFloor,
    double pressureFloor) const noexcept {
  if (!(partialDensityFloor > 0.0) || !(pressureFloor > 0.0) ||
      !std::isfinite(partialDensityFloor) ||
      !std::isfinite(pressureFloor) || state.size() != numVars() ||
      !state.allFinite()) {
    return false;
  }
  for (int component = 0; component < numComponents(); ++component) {
    if (state(kFirstPartialDensityIndex + component) <
        partialDensityFloor) {
      return false;
    }
  }
  try {
    return pressure(state) >= pressureFloor;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

}  // namespace dgsem
