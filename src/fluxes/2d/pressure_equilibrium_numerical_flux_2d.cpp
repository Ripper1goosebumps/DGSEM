#include "dgsem/fluxes/2d/pressure_equilibrium_numerical_flux_2d.hpp"

#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

using Equation = PressureEquilibriumMulticomponentEulerEquation2D;
constexpr double kWaveSpeedTolerance = 1.0e-12;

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

bool tryStarState(const Equation& equation,
                  const Eigen::VectorXd& state,
                  const Eigen::Vector2d& unitNormal,
                  double waveSpeed, double contactSpeed,
                  Eigen::VectorXd& starState) {
  const double rho = equation.density(state);
  const Eigen::Vector2d velocity = equation.velocity(state);
  const double normalVelocity = velocity.dot(unitNormal);
  const Eigen::Vector2d tangent(-unitNormal(1), unitNormal(0));
  const double tangentialVelocity = velocity.dot(tangent);
  const double denominator = waveSpeed - contactSpeed;
  if (!std::isfinite(waveSpeed) || !std::isfinite(contactSpeed) ||
      std::abs(denominator) < kWaveSpeedTolerance) {
    return false;
  }

  const double scaling =
      (waveSpeed - normalVelocity) / denominator;
  const double starDensity = rho * scaling;
  const double starPressure =
      equation.pressure(state) +
      rho * (waveSpeed - normalVelocity) *
          (contactSpeed - normalVelocity);
  const Eigen::Vector2d starVelocity =
      contactSpeed * unitNormal + tangentialVelocity * tangent;
  const double starEnergy =
      ((waveSpeed - normalVelocity) * equation.totalEnergy(state) -
       equation.pressure(state) * normalVelocity +
       starPressure * contactSpeed) /
      denominator;

  starState = Eigen::VectorXd::Zero(equation.numVars());
  starState(Equation::kMomentumXIndex) =
      starDensity * starVelocity(0);
  starState(Equation::kMomentumYIndex) =
      starDensity * starVelocity(1);
  starState(Equation::kEnergyIndex) = starEnergy;
  for (int component = 0; component < equation.numComponents(); ++component) {
    starState(equation.partialDensityIndex(component)) =
        scaling * equation.partialDensity(state, component);
  }
  starState(equation.thetaIndex()) = equation.theta(state);
  return std::isfinite(starPressure) && starPressure > 0.0 &&
         equation.isAdmissible(
             starState, 0.0, 1.0e-14, 1.0e-14, 1.0e-14);
}

}  // namespace

Eigen::VectorXd PressureEquilibriumRusanovFlux2D::evaluate(
    const HyperbolicEquation2D& genericEquation,
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const auto& equation = requireEquation(
      genericEquation, "PressureEquilibriumRusanovFlux2D");
  if (minusState.size() != equation.numVars() ||
      plusState.size() != equation.numVars() ||
      !minusState.allFinite() || !plusState.allFinite() ||
      !normal.allFinite()) {
    throw std::invalid_argument(
        "PressureEquilibriumRusanovFlux2D received invalid states or "
        "normal.");
  }

  const Eigen::VectorXd minusFlux =
      equation.normalFlux(minusState, normal);
  const Eigen::VectorXd plusFlux =
      equation.normalFlux(plusState, normal);
  const auto [lambdaMinus, lambdaPlus] =
      equation.waveSpeedBounds(minusState, plusState, normal);
  const double lambda =
      std::max(std::abs(lambdaMinus), std::abs(lambdaPlus));
  Eigen::VectorXd flux =
      0.5 * (minusFlux + plusFlux) -
      0.5 * lambda * (plusState - minusState);
  flux(equation.thetaIndex()) = 0.0;
  return flux;
}

Eigen::VectorXd PressureEquilibriumHLLCFlux2D::evaluate(
    const HyperbolicEquation2D& genericEquation,
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const auto& equation = requireEquation(
      genericEquation, "PressureEquilibriumHLLCFlux2D");
  if (minusState.size() != equation.numVars() ||
      plusState.size() != equation.numVars() ||
      !minusState.allFinite() || !plusState.allFinite() ||
      !normal.allFinite()) {
    throw std::invalid_argument(
        "PressureEquilibriumHLLCFlux2D received invalid states or normal.");
  }
  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return Eigen::VectorXd::Zero(equation.numVars());
  }
  const Eigen::Vector2d unitNormal = normal / normalLength;
  const Eigen::VectorXd fluxMinus =
      equation.normalFlux(minusState, unitNormal);
  const Eigen::VectorXd fluxPlus =
      equation.normalFlux(plusState, unitNormal);
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(minusState, plusState, unitNormal);
  if (speedLeft >= 0.0) {
    return normalLength * fluxMinus;
  }
  if (speedRight <= 0.0) {
    return normalLength * fluxPlus;
  }

  double contactSpeed = 0.0;
  if (!equation.tryHLLCContactWaveSpeed(
          minusState, plusState, unitNormal, contactSpeed)) {
    return evaluateFallback(equation, minusState, plusState, normal);
  }

  Eigen::VectorXd starState;
  Eigen::VectorXd flux;
  if (contactSpeed >= 0.0) {
    if (!tryStarState(equation, minusState, unitNormal, speedLeft,
                      contactSpeed, starState)) {
      return evaluateFallback(equation, minusState, plusState, normal);
    }
    flux = fluxMinus + speedLeft * (starState - minusState);
  } else {
    if (!tryStarState(equation, plusState, unitNormal, speedRight,
                      contactSpeed, starState)) {
      return evaluateFallback(equation, minusState, plusState, normal);
    }
    flux = fluxPlus + speedRight * (starState - plusState);
  }
  flux(equation.thetaIndex()) = 0.0;
  return normalLength * flux;
}

Eigen::VectorXd PressureEquilibriumHLLCFlux2D::evaluateFallback(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  fallbackCount_.fetch_add(1, std::memory_order_relaxed);
  return PressureEquilibriumRusanovFlux2D().evaluate(
      equation, minusState, plusState, normal);
}

}  // namespace dgsem
