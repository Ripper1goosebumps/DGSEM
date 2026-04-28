#include "dgsem/fluxes/1d/hyperbolic_numerical_flux_1d.hpp"

#include "dgsem/equations/1d/equation_1d.hpp"
#include "dgsem/equations/1d/euler_1d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {

namespace {

constexpr double kWaveSpeedTolerance = 1.0e-12;

Eigen::VectorXd hllFlux(const HyperbolicEquation1D& equation,
                        const Eigen::VectorXd& minusState,
                        const Eigen::VectorXd& plusState, double normal) {
  const Eigen::VectorXd fluxMinus = equation.normalFlux(minusState, normal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, normal);
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(minusState, plusState, normal);

  if (speedLeft >= 0.0) {
    return fluxMinus;
  }
  if (speedRight <= 0.0) {
    return fluxPlus;
  }
  if (std::abs(speedRight - speedLeft) < kWaveSpeedTolerance) {
    return 0.5 * (fluxMinus + fluxPlus);
  }

  return (speedRight * fluxMinus - speedLeft * fluxPlus +
          speedLeft * speedRight * (plusState - minusState)) /
         (speedRight - speedLeft);
}

bool isFiniteState(const Eigen::Vector3d& state) {
  return std::isfinite(state(EulerEquation1D::kDensityIndex)) &&
         std::isfinite(state(EulerEquation1D::kMomentumIndex)) &&
         std::isfinite(state(EulerEquation1D::kEnergyIndex));
}

bool isAdmissibleStarState(const EulerEquation1D& equation, const Eigen::Vector3d& state) {
  if (!isFiniteState(state)) {
    return false;
  }

  try {
    return equation.density(state) > 0.0 && equation.pressure(state) > 0.0;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

bool tryHllcStarState(const EulerEquation1D& equation, const Eigen::VectorXd& state,
                      double normal, double waveSpeed, double contactSpeed,
                      Eigen::Vector3d& stateStar) {
  const double density = equation.density(state);
  const double normalVelocity = normal * equation.velocity(state);
  const double pressure = equation.pressure(state);
  const double energy = equation.totalEnergy(state);

  if (!std::isfinite(waveSpeed) || !std::isfinite(contactSpeed) ||
      std::abs(waveSpeed - contactSpeed) < kWaveSpeedTolerance) {
    return false;
  }

  const double densityStar =
      density * (waveSpeed - normalVelocity) / (waveSpeed - contactSpeed);
  const double pressureStar =
      pressure + density * (waveSpeed - normalVelocity) * (contactSpeed - normalVelocity);
  const double energyStar =
      ((waveSpeed - normalVelocity) * energy - pressure * normalVelocity +
       pressureStar * contactSpeed) /
      (waveSpeed - contactSpeed);

  stateStar(EulerEquation1D::kDensityIndex) = densityStar;
  stateStar(EulerEquation1D::kMomentumIndex) = normal * densityStar * contactSpeed;
  stateStar(EulerEquation1D::kEnergyIndex) = energyStar;
  return isAdmissibleStarState(equation, stateStar);
}

}  // namespace

Eigen::VectorXd RusanovFlux1D::evaluate(const HyperbolicEquation1D& equation,
                                        const Eigen::VectorXd& minusState,
                                        const Eigen::VectorXd& plusState,
                                        double normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("RusanovFlux1D::evaluate: state size mismatch.");
  }

  const Eigen::VectorXd fluxMinus = equation.normalFlux(minusState, normal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, normal);
  const double alpha = equation.maxWaveSpeed(minusState, plusState, normal);

  return 0.5 * (fluxMinus + fluxPlus) - 0.5 * alpha * (plusState - minusState);
}

Eigen::VectorXd HLLFlux1D::evaluate(const HyperbolicEquation1D& equation,
                                    const Eigen::VectorXd& minusState,
                                    const Eigen::VectorXd& plusState,
                                    double normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("HLLFlux1D::evaluate: state size mismatch.");
  }

  return hllFlux(equation, minusState, plusState, normal);
}

Eigen::VectorXd HLLCFlux1D::evaluate(const HyperbolicEquation1D& equation,
                                     const Eigen::VectorXd& minusState,
                                     const Eigen::VectorXd& plusState,
                                     double normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("HLLCFlux1D::evaluate: state size mismatch.");
  }

  const auto* eulerEquation = dynamic_cast<const EulerEquation1D*>(&equation);
  if (!eulerEquation) {
    throw std::logic_error("HLLCFlux1D requires EulerEquation1D.");
  }

  const Eigen::VectorXd fluxMinus = equation.normalFlux(minusState, normal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, normal);
  const auto [speedLeft, speedRight] =
      eulerEquation->waveSpeedBounds(minusState, plusState, normal);

  if (speedLeft >= 0.0) {
    return fluxMinus;
  }
  if (speedRight <= 0.0) {
    return fluxPlus;
  }
  if (std::abs(speedRight - speedLeft) < kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  const double densityMinus = eulerEquation->density(minusState);
  const double densityPlus = eulerEquation->density(plusState);
  const double normalVelocityMinus = normal * eulerEquation->velocity(minusState);
  const double normalVelocityPlus = normal * eulerEquation->velocity(plusState);
  const double pressureMinus = eulerEquation->pressure(minusState);
  const double pressurePlus = eulerEquation->pressure(plusState);

  const double denominator =
      densityMinus * (speedLeft - normalVelocityMinus) -
      densityPlus * (speedRight - normalVelocityPlus);
  if (std::abs(denominator) < kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  const double contactSpeed =
      (pressurePlus - pressureMinus +
       densityMinus * normalVelocityMinus * (speedLeft - normalVelocityMinus) -
       densityPlus * normalVelocityPlus * (speedRight - normalVelocityPlus)) /
      denominator;

  if (contactSpeed >= 0.0) {
    Eigen::Vector3d starState = Eigen::Vector3d::Zero();
    // Degenerate or non-admissible star states are handled by safely falling back to HLL.
    if (!tryHllcStarState(*eulerEquation, minusState, normal, speedLeft, contactSpeed,
                          starState)) {
      return hllFlux(equation, minusState, plusState, normal);
    }
    return fluxMinus + speedLeft * (starState - minusState);
  }

  Eigen::Vector3d starState = Eigen::Vector3d::Zero();
  if (!tryHllcStarState(*eulerEquation, plusState, normal, speedRight, contactSpeed,
                        starState)) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  return fluxPlus + speedRight * (starState - plusState);
}

}  // namespace dgsem
