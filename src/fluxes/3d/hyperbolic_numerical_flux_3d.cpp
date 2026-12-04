#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"

#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/operators/3d/volume_integral_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

constexpr double kWaveSpeedTolerance = 1.0e-12;

void validateInputs(const HyperbolicEquation3D& equation,
                    const Eigen::VectorXd& minusState,
                    const Eigen::VectorXd& plusState,
                    const Eigen::Vector3d& normal, const char* context) {
  if (minusState.size() != equation.numVars() ||
      plusState.size() != equation.numVars()) {
    throw std::invalid_argument(std::string(context) +
                                ": state size mismatch.");
  }
  if (!normal.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": normal must be finite.");
  }
}

Eigen::VectorXd hllFlux(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& minusState,
                        const Eigen::VectorXd& plusState,
                        const Eigen::Vector3d& normal) {
  const Eigen::VectorXd fluxMinus =
      equation.normalFlux(minusState, normal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, normal);
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(minusState, plusState, normal);
  if (speedLeft >= 0.0) {
    return fluxMinus;
  }
  if (speedRight <= 0.0) {
    return fluxPlus;
  }
  if (!std::isfinite(speedLeft) || !std::isfinite(speedRight) ||
      std::abs(speedRight - speedLeft) < kWaveSpeedTolerance) {
    return 0.5 * (fluxMinus + fluxPlus);
  }
  return (speedRight * fluxMinus - speedLeft * fluxPlus +
          speedLeft * speedRight * (plusState - minusState)) /
         (speedRight - speedLeft);
}

bool isAdmissibleStarState(const EulerEquation3D& equation,
                           const EulerState3D& state) {
  if (!state.allFinite()) {
    return false;
  }
  try {
    return equation.density(state) > 0.0 && equation.pressure(state) > 0.0;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

bool tryHllcStarState(const EulerEquation3D& equation,
                      const Eigen::VectorXd& state,
                      const Eigen::Vector3d& unitNormal, double waveSpeed,
                      double contactSpeed, EulerState3D& stateStar) {
  const double density = equation.density(state);
  const Eigen::Vector3d velocity = equation.velocity(state);
  const double normalVelocity = velocity.dot(unitNormal);
  const double pressure = equation.pressure(state);
  const double energy = equation.totalEnergy(state);
  if (!std::isfinite(waveSpeed) || !std::isfinite(contactSpeed) ||
      std::abs(waveSpeed - contactSpeed) < kWaveSpeedTolerance) {
    return false;
  }
  const double densityStar =
      density * (waveSpeed - normalVelocity) /
      (waveSpeed - contactSpeed);
  const double pressureStar =
      pressure + density * (waveSpeed - normalVelocity) *
                     (contactSpeed - normalVelocity);
  const Eigen::Vector3d starVelocity =
      velocity + (contactSpeed - normalVelocity) * unitNormal;
  const double energyStar =
      ((waveSpeed - normalVelocity) * energy -
       pressure * normalVelocity + pressureStar * contactSpeed) /
      (waveSpeed - contactSpeed);
  stateStar(EulerEquation3D::kDensityIndex) = densityStar;
  stateStar.segment<3>(EulerEquation3D::kMomentumXIndex) =
      densityStar * starVelocity;
  stateStar(EulerEquation3D::kEnergyIndex) = energyStar;
  return isAdmissibleStarState(equation, stateStar);
}

}  // namespace

Eigen::VectorXd HyperbolicNumericalFlux3D::nonconservativeFluctuation(const HyperbolicEquation3D& eq,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  if(const auto* nc=dynamic_cast<const NonconservativeEquation3D*>(&eq))
    return nc->nonconservativeInterfaceFluctuation(left,right,normal);
  return Eigen::VectorXd::Zero(eq.numVars());
}

std::string RusanovFlux3D::name() const {
  if (waveSpeedEstimate_ == RusanovWaveSpeedEstimate3D::kEulerNaive) {
    return "RusanovEulerNaive";
  }
  return "Rusanov";
}

Eigen::VectorXd RusanovFlux3D::evaluate(
    const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateInputs(equation, minusState, plusState, normal,
                 "RusanovFlux3D::evaluate");

  const Eigen::VectorXd minusFlux = equation.normalFlux(minusState, normal);
  const Eigen::VectorXd plusFlux = equation.normalFlux(plusState, normal);
  double lambda = 0.0;
  if (waveSpeedEstimate_ == RusanovWaveSpeedEstimate3D::kEulerNaive) {
    const auto* euler = dynamic_cast<const EulerEquation3D*>(&equation);
    if (euler == nullptr) {
      throw std::invalid_argument(
          "Euler-naive Rusanov wave speed requires EulerEquation3D.");
    }
    const double normalLength = normal.norm();
    const double maximumNormalVelocity = std::max(
        std::abs(euler->normalVelocity(minusState, normal)),
        std::abs(euler->normalVelocity(plusState, normal)));
    const double maximumSoundSpeed = std::max(
        euler->soundSpeed(minusState), euler->soundSpeed(plusState));
    lambda = maximumNormalVelocity + normalLength * maximumSoundSpeed;
  } else {
    const auto [lambdaMinus, lambdaPlus] =
        equation.waveSpeedBounds(minusState, plusState, normal);
    lambda = std::max(std::abs(lambdaMinus), std::abs(lambdaPlus));
  }

  return 0.5 * (minusFlux + plusFlux) -
         0.5 * lambda * (plusState - minusState);
}

Eigen::VectorXd HLLFlux3D::evaluate(
    const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateInputs(equation, minusState, plusState, normal,
                 "HLLFlux3D::evaluate");
  return hllFlux(equation, minusState, plusState, normal);
}

Eigen::VectorXd HLLCFlux3D::evaluate(
    const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateInputs(equation, minusState, plusState, normal,
                 "HLLCFlux3D::evaluate");
  const auto* euler = dynamic_cast<const EulerEquation3D*>(&equation);
  if (euler == nullptr) {
    throw std::logic_error("HLLCFlux3D requires EulerEquation3D.");
  }
  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return Eigen::VectorXd::Zero(equation.numVars());
  }
  const Eigen::Vector3d unitNormal = normal / normalLength;
  const Eigen::VectorXd fluxMinus =
      equation.normalFlux(minusState, unitNormal);
  const Eigen::VectorXd fluxPlus =
      equation.normalFlux(plusState, unitNormal);
  const auto [speedLeft, speedRight] =
      euler->waveSpeedBounds(minusState, plusState, unitNormal);
  if (speedLeft >= 0.0) {
    return normalLength * fluxMinus;
  }
  if (speedRight <= 0.0) {
    return normalLength * fluxPlus;
  }
  if (!std::isfinite(speedLeft) || !std::isfinite(speedRight) ||
      std::abs(speedRight - speedLeft) < kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  const double densityMinus = euler->density(minusState);
  const double densityPlus = euler->density(plusState);
  const double velocityMinus =
      euler->normalVelocity(minusState, unitNormal);
  const double velocityPlus =
      euler->normalVelocity(plusState, unitNormal);
  const double pressureMinus = euler->pressure(minusState);
  const double pressurePlus = euler->pressure(plusState);
  const double denominator =
      densityMinus * (speedLeft - velocityMinus) -
      densityPlus * (speedRight - velocityPlus);
  if (!std::isfinite(denominator) ||
      std::abs(denominator) < kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  const double contactSpeed =
      (pressurePlus - pressureMinus +
       densityMinus * velocityMinus * (speedLeft - velocityMinus) -
       densityPlus * velocityPlus * (speedRight - velocityPlus)) /
      denominator;
  if (!std::isfinite(contactSpeed)) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  if (contactSpeed >= 0.0) {
    EulerState3D star = EulerState3D::Zero();
    if (!tryHllcStarState(*euler, minusState, unitNormal, speedLeft,
                          contactSpeed, star)) {
      return hllFlux(equation, minusState, plusState, normal);
    }
    return normalLength *
           (fluxMinus + speedLeft * (star - minusState));
  }
  EulerState3D star = EulerState3D::Zero();
  if (!tryHllcStarState(*euler, plusState, unitNormal, speedRight,
                        contactSpeed, star)) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  return normalLength * (fluxPlus + speedRight * (star - plusState));
}

Eigen::VectorXd EulerRanochaRusanovFlux3D::evaluate(
    const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateInputs(equation, minusState, plusState, normal,
                 "EulerRanochaRusanovFlux3D::evaluate");
  if (dynamic_cast<const EulerEquation3D*>(&equation) == nullptr) {
    throw std::logic_error(
        "EulerRanochaRusanovFlux3D requires EulerEquation3D.");
  }
  const EulerRanochaFlux3D centralFlux{};
  const Eigen::VectorXd central =
      normal.x() * centralFlux.fluxX(equation, minusState, plusState) +
      normal.y() * centralFlux.fluxY(equation, minusState, plusState) +
      normal.z() * centralFlux.fluxZ(equation, minusState, plusState);
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(minusState, plusState, normal);
  const double lambda =
      std::max(std::abs(speedLeft), std::abs(speedRight));
  return central - 0.5 * lambda * (plusState - minusState);
}

}  // namespace dgsem
