#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace dgsem {

PressureEquilibriumMulticomponentEulerEquation2D::
    PressureEquilibriumMulticomponentEulerEquation2D(
        Eigen::VectorXd gammas, Eigen::VectorXd gasConstants,
        PressureEquilibriumThetaInterfaceSpeed2D thetaInterfaceSpeed)
    : gammas_(std::move(gammas)),
      gasConstants_(std::move(gasConstants)),
      thetaInterfaceSpeed_(thetaInterfaceSpeed) {
  if (gammas_.size() < 1 || gammas_.size() != gasConstants_.size()) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires equally-sized "
        "nonempty gamma and gas-constant vectors.");
  }
  if (!gammas_.allFinite() || !gasConstants_.allFinite() ||
      (gammas_.array() <= 1.0).any() ||
      (gasConstants_.array() <= 0.0).any()) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires gamma_k > 1 "
        "and R_k > 0.");
  }
  cv_ = gasConstants_.array() / (gammas_.array() - 1.0);
  cp_ = cv_ + gasConstants_;
}

void PressureEquilibriumMulticomponentEulerEquation2D::validateStateSize(
    const Eigen::VectorXd& state, const char* context) const {
  if (state.size() != numVars()) {
    throw std::invalid_argument(std::string(context) +
                                ": state size mismatch.");
  }
  if (!state.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": state contains non-finite values.");
  }
}

void PressureEquilibriumMulticomponentEulerEquation2D::
    validatePartialDensities(const Eigen::VectorXd& values,
                             const char* context) const {
  if (values.size() != numComponents() || !values.allFinite() ||
      (values.array() < 0.0).any() || !(values.sum() > 0.0)) {
    throw std::invalid_argument(
        std::string(context) +
        ": partial densities must be finite and nonnegative, with a "
        "positive total density.");
  }
}

int PressureEquilibriumMulticomponentEulerEquation2D::partialDensityIndex(
    int component) const {
  if (component < 0 || component >= numComponents()) {
    throw std::out_of_range(
        "Pressure-equilibrium multicomponent component index is out of "
        "range.");
  }
  return kFirstPartialDensityIndex + component;
}

double PressureEquilibriumMulticomponentEulerEquation2D::thermodynamicTheta(
    const Eigen::VectorXd& partialDensityValues) const {
  validatePartialDensities(
      partialDensityValues,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "thermodynamicTheta");
  const double rhoR = partialDensityValues.dot(gasConstants_);
  const double rhoCv = partialDensityValues.dot(cv_);
  const double value = rhoCv / rhoR;
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::runtime_error(
        "Pressure-equilibrium multicomponent Euler produced invalid theta.");
  }
  return value;
}

Eigen::VectorXd
PressureEquilibriumMulticomponentEulerEquation2D::primitiveToConservative(
    double velocityXValue, double velocityYValue, double pressureValue,
    const Eigen::VectorXd& partialDensityValues) const {
  return primitiveToConservativeWithTheta(
      velocityXValue, velocityYValue, pressureValue,
      partialDensityValues, thermodynamicTheta(partialDensityValues));
}

Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation2D::
    primitiveToConservativeWithTheta(
        double velocityXValue, double velocityYValue,
        double pressureValue,
        const Eigen::VectorXd& partialDensityValues,
        double thetaValue) const {
  validatePartialDensities(
      partialDensityValues,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "primitiveToConservativeWithTheta");
  if (!std::isfinite(velocityXValue) ||
      !std::isfinite(velocityYValue) ||
      !(pressureValue > 0.0) || !std::isfinite(pressureValue) ||
      !(thetaValue > 0.0) || !std::isfinite(thetaValue)) {
    throw std::invalid_argument(
        "Pressure-equilibrium primitive conversion requires finite "
        "velocities, pressure > 0, and theta > 0.");
  }

  const double rho = partialDensityValues.sum();
  const double kineticEnergy =
      0.5 * rho *
      (velocityXValue * velocityXValue +
       velocityYValue * velocityYValue);
  Eigen::VectorXd state = Eigen::VectorXd::Zero(numVars());
  state(kMomentumXIndex) = rho * velocityXValue;
  state(kMomentumYIndex) = rho * velocityYValue;
  state(kEnergyIndex) = pressureValue * thetaValue + kineticEnergy;
  state.segment(kFirstPartialDensityIndex, numComponents()) =
      partialDensityValues;
  state(thetaIndex()) = thetaValue;
  return state;
}

Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation2D::
    conservativeToPrimitive(const Eigen::VectorXd& state) const {
  Eigen::VectorXd primitive(numVars());
  primitive(0) = velocityX(state);
  primitive(1) = velocityY(state);
  primitive(2) = pressure(state);
  primitive.segment(kFirstPartialDensityIndex, numComponents()) =
      partialDensities(state);
  primitive(thetaIndex()) = theta(state);
  return primitive;
}

double PressureEquilibriumMulticomponentEulerEquation2D::partialDensity(
    const Eigen::VectorXd& state, int component) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "partialDensity");
  return state(partialDensityIndex(component));
}

Eigen::VectorXd
PressureEquilibriumMulticomponentEulerEquation2D::partialDensities(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "partialDensities");
  return state.segment(kFirstPartialDensityIndex, numComponents());
}

double PressureEquilibriumMulticomponentEulerEquation2D::density(
    const Eigen::VectorXd& state) const {
  const double value = partialDensities(state).sum();
  if (!(value > 0.0) || !std::isfinite(value)) {
    std::ostringstream message;
    message << std::setprecision(17)
            << "Pressure-equilibrium multicomponent Euler requires rho > 0; "
            << "rho=" << value << "; U=[" << state.transpose() << "].";
    throw std::invalid_argument(message.str());
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::momentumX(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "momentumX");
  return state(kMomentumXIndex);
}

double PressureEquilibriumMulticomponentEulerEquation2D::momentumY(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "momentumY");
  return state(kMomentumYIndex);
}

double PressureEquilibriumMulticomponentEulerEquation2D::totalEnergy(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "totalEnergy");
  return state(kEnergyIndex);
}

double PressureEquilibriumMulticomponentEulerEquation2D::theta(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,
                    "PressureEquilibriumMulticomponentEulerEquation2D::"
                    "theta");
  const double value = state(thetaIndex());
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires theta > 0.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::velocityX(
    const Eigen::VectorXd& state) const {
  return momentumX(state) / density(state);
}

double PressureEquilibriumMulticomponentEulerEquation2D::velocityY(
    const Eigen::VectorXd& state) const {
  return momentumY(state) / density(state);
}

Eigen::Vector2d PressureEquilibriumMulticomponentEulerEquation2D::velocity(
    const Eigen::VectorXd& state) const {
  return {velocityX(state), velocityY(state)};
}

double PressureEquilibriumMulticomponentEulerEquation2D::
    internalEnergyDensity(const Eigen::VectorXd& state) const {
  const double rho = density(state);
  const double kineticEnergy =
      0.5 * (momentumX(state) * momentumX(state) +
             momentumY(state) * momentumY(state)) /
      rho;
  const double value = totalEnergy(state) - kineticEnergy;
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires positive "
        "internal energy.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::pressure(
    const Eigen::VectorXd& state) const {
  const double value = internalEnergyDensity(state) / theta(state);
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires p_theta > 0.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::temperature(
    const Eigen::VectorXd& state) const {
  const double rhoCv = partialDensities(state).dot(cv_);
  if (!(rhoCv > 0.0) || !std::isfinite(rhoCv)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires rho*cv > 0.");
  }
  const double value = internalEnergyDensity(state) / rhoCv;
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires T > 0.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::
    equationOfStatePressure(const Eigen::VectorXd& state) const {
  const double value =
      temperature(state) * partialDensities(state).dot(gasConstants_);
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler produced invalid EOS "
        "pressure.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::
    pressureClosureMismatch(const Eigen::VectorXd& state) const {
  return equationOfStatePressure(state) - pressure(state);
}

double PressureEquilibriumMulticomponentEulerEquation2D::mixtureGamma(
    const Eigen::VectorXd& state) const {
  const Eigen::VectorXd partial = partialDensities(state);
  const double rhoCv = partial.dot(cv_);
  const double rhoCp = partial.dot(cp_);
  const double value = rhoCp / rhoCv;
  if (!(value > 1.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        "Pressure-equilibrium multicomponent Euler requires gamma_mix > 1.");
  }
  return value;
}

double PressureEquilibriumMulticomponentEulerEquation2D::soundSpeed(
    const Eigen::VectorXd& state) const {
  return std::sqrt(mixtureGamma(state) * pressure(state) / density(state));
}

double PressureEquilibriumMulticomponentEulerEquation2D::normalVelocity(
    const Eigen::VectorXd& state, const Eigen::Vector2d& normal) const {
  return velocity(state).dot(normal);
}

Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation2D::fluxX(
    const Eigen::VectorXd& state) const {
  const double u = velocityX(state);
  const double p = pressure(state);
  Eigen::VectorXd flux = Eigen::VectorXd::Zero(numVars());
  flux(kMomentumXIndex) = momentumX(state) * u + p;
  flux(kMomentumYIndex) = momentumY(state) * u;
  flux(kEnergyIndex) = (totalEnergy(state) + p) * u;
  for (int component = 0; component < numComponents(); ++component) {
    flux(partialDensityIndex(component)) =
        partialDensity(state, component) * u;
  }
  return flux;
}

Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation2D::fluxY(
    const Eigen::VectorXd& state) const {
  const double v = velocityY(state);
  const double p = pressure(state);
  Eigen::VectorXd flux = Eigen::VectorXd::Zero(numVars());
  flux(kMomentumXIndex) = momentumX(state) * v;
  flux(kMomentumYIndex) = momentumY(state) * v + p;
  flux(kEnergyIndex) = (totalEnergy(state) + p) * v;
  for (int component = 0; component < numComponents(); ++component) {
    flux(partialDensityIndex(component)) =
        partialDensity(state, component) * v;
  }
  return flux;
}

std::pair<double, double>
PressureEquilibriumMulticomponentEulerEquation2D::waveSpeedBounds(
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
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

double PressureEquilibriumMulticomponentEulerEquation2D::maxWaveSpeed(
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const auto bounds = waveSpeedBounds(minusState, plusState, normal);
  return std::max(std::abs(bounds.first), std::abs(bounds.second));
}

bool PressureEquilibriumMulticomponentEulerEquation2D::
    tryHLLCContactWaveSpeed(
        const Eigen::VectorXd& minusState,
        const Eigen::VectorXd& plusState,
        const Eigen::Vector2d& normal,
        double& contactSpeed) const {
  validateStateSize(
      minusState,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "tryHLLCContactWaveSpeed(minus)");
  validateStateSize(
      plusState,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "tryHLLCContactWaveSpeed(plus)");
  const double normalLength = normal.norm();
  if (!(normalLength > 0.0) || !std::isfinite(normalLength)) {
    return false;
  }
  const Eigen::Vector2d unitNormal = normal / normalLength;
  const auto [speedLeft, speedRight] =
      waveSpeedBounds(minusState, plusState, unitNormal);
  const double rhoMinus = density(minusState);
  const double rhoPlus = density(plusState);
  const double velocityMinus = normalVelocity(minusState, unitNormal);
  const double velocityPlus = normalVelocity(plusState, unitNormal);
  const double denominator =
      rhoMinus * (speedLeft - velocityMinus) -
      rhoPlus * (speedRight - velocityPlus);
  constexpr double waveSpeedTolerance = 1.0e-12;
  if (!std::isfinite(denominator) ||
      std::abs(denominator) < waveSpeedTolerance) {
    return false;
  }
  contactSpeed =
      (pressure(plusState) - pressure(minusState) +
       rhoMinus * velocityMinus * (speedLeft - velocityMinus) -
       rhoPlus * velocityPlus * (speedRight - velocityPlus)) /
      denominator;
  return std::isfinite(contactSpeed);
}

Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation2D::
    nonconservativeInterfaceFluctuation(
        const Eigen::VectorXd& minusState,
        const Eigen::VectorXd& plusState,
        const Eigen::Vector2d& minusOutwardNormal) const {
  validateStateSize(
      minusState,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "nonconservativeInterfaceFluctuation(minus)");
  validateStateSize(
      plusState,
      "PressureEquilibriumMulticomponentEulerEquation2D::"
      "nonconservativeInterfaceFluctuation(plus)");
  const double normalLength = minusOutwardNormal.norm();
  Eigen::VectorXd fluctuation = Eigen::VectorXd::Zero(numVars());
  if (normalLength == 0.0) {
    return fluctuation;
  }
  const Eigen::Vector2d unitNormal = minusOutwardNormal / normalLength;
  double interfaceVelocity =
      0.5 * (velocity(minusState) + velocity(plusState)).dot(unitNormal);
  if (thetaInterfaceSpeed_ ==
      PressureEquilibriumThetaInterfaceSpeed2D::kHLLCContact) {
    double contactSpeed = 0.0;
    if (tryHLLCContactWaveSpeed(
            minusState, plusState, unitNormal, contactSpeed)) {
      interfaceVelocity = contactSpeed;
    }
  }
  double upwindTheta = 0.5 * (theta(minusState) + theta(plusState));
  if (interfaceVelocity > 0.0) {
    upwindTheta = theta(minusState);
  } else if (interfaceVelocity < 0.0) {
    upwindTheta = theta(plusState);
  }
  fluctuation(thetaIndex()) =
      normalLength * interfaceVelocity *
      (upwindTheta - theta(minusState));
  return fluctuation;
}

bool PressureEquilibriumMulticomponentEulerEquation2D::isAdmissible(
    const Eigen::VectorXd& state, double partialDensityFloor,
    double pressureFloor, double thetaFloor,
    double densityFloor) const noexcept {
  if (!std::isfinite(partialDensityFloor) ||
      !std::isfinite(pressureFloor) || !std::isfinite(thetaFloor) ||
      !std::isfinite(densityFloor) ||
      partialDensityFloor < 0.0 || pressureFloor <= 0.0 ||
      thetaFloor <= 0.0 || densityFloor < 0.0 ||
      state.size() != numVars() ||
      !state.allFinite()) {
    return false;
  }
  for (int component = 0; component < numComponents(); ++component) {
    if (state(partialDensityIndex(component)) < partialDensityFloor) {
      return false;
    }
  }
  const double totalDensity =
      state.segment(kFirstPartialDensityIndex, numComponents()).sum();
  if (!(totalDensity > 0.0) || totalDensity < densityFloor ||
      state(thetaIndex()) < thetaFloor) {
    return false;
  }
  try {
    return pressure(state) >= pressureFloor && temperature(state) > 0.0;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

}  // namespace dgsem
