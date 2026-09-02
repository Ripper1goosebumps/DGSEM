#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"

#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

constexpr double kWaveSpeedTolerance = 1.0e-12;

Eigen::VectorXd hllFlux(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& minusState,
                        const Eigen::VectorXd& plusState,
                        const Eigen::Vector2d& normal) {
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

bool isFiniteState(const Eigen::Vector4d& state) {
  return std::isfinite(state(EulerEquation2D::kDensityIndex)) &&
         std::isfinite(state(EulerEquation2D::kMomentumXIndex)) &&
         std::isfinite(state(EulerEquation2D::kMomentumYIndex)) &&
         std::isfinite(state(EulerEquation2D::kEnergyIndex));
}

bool isAdmissibleStarState(const EulerEquation2D& equation, const Eigen::Vector4d& state) {
  if (!isFiniteState(state)) {
    return false;
  }

  try {
    return equation.density(state) > 0.0 && equation.pressure(state) > 0.0;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

bool tryHllcStarState(const EulerEquation2D& equation, const Eigen::VectorXd& state,
                      const Eigen::Vector2d& unitNormal, double waveSpeed,
                      double contactSpeed, Eigen::Vector4d& stateStar) {
  const double density = equation.density(state);
  const Eigen::Vector2d velocity = equation.velocity(state);
  const double normalVelocity = velocity.dot(unitNormal);
  const Eigen::Vector2d tangent(-unitNormal(1), unitNormal(0));
  const double tangentialVelocity = velocity.dot(tangent);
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
  const Eigen::Vector2d starVelocity =
      contactSpeed * unitNormal + tangentialVelocity * tangent;
  const double energyStar =
      ((waveSpeed - normalVelocity) * energy - pressure * normalVelocity +
       pressureStar * contactSpeed) /
      (waveSpeed - contactSpeed);

  stateStar(EulerEquation2D::kDensityIndex) = densityStar;
  stateStar(EulerEquation2D::kMomentumXIndex) = densityStar * starVelocity(0);
  stateStar(EulerEquation2D::kMomentumYIndex) = densityStar * starVelocity(1);
  stateStar(EulerEquation2D::kEnergyIndex) = energyStar;
  return isAdmissibleStarState(equation, stateStar);
}

}  // namespace

std::string RusanovFlux2D::name() const {
  if (waveSpeedEstimate_ ==
      RusanovWaveSpeedEstimate2D::kEulerNaive) {
    return "RusanovEulerNaive";
  }
  return "Rusanov";
}

Eigen::VectorXd RusanovFlux2D::evaluate(const HyperbolicEquation2D& equation,
                                        const Eigen::VectorXd& minusState,
                                        const Eigen::VectorXd& plusState,
                                        const Eigen::Vector2d& normal) const {
  const Eigen::VectorXd minusFlux = equation.normalFlux(minusState, normal);
  const Eigen::VectorXd plusFlux = equation.normalFlux(plusState, normal);
  double lambda = 0.0;
  if (waveSpeedEstimate_ ==
      RusanovWaveSpeedEstimate2D::kEulerNaive) {
    const auto* euler =
        dynamic_cast<const EulerEquation2D*>(&equation);
    if (euler == nullptr) {
      throw std::invalid_argument(
          "Euler-naive Rusanov wave speed requires EulerEquation2D.");
    }
    const double normalLength = normal.norm();
    const double maximumNormalVelocity = std::max(
        std::abs(euler->normalVelocity(minusState, normal)),
        std::abs(euler->normalVelocity(plusState, normal)));
    const double maximumSoundSpeed = std::max(
        euler->soundSpeed(minusState), euler->soundSpeed(plusState));
    lambda =
        maximumNormalVelocity + normalLength * maximumSoundSpeed;
  } else {
    const auto [lambdaMinus, lambdaPlus] =
        equation.waveSpeedBounds(minusState, plusState, normal);
    lambda = std::max(std::abs(lambdaMinus), std::abs(lambdaPlus));
  }

  return 0.5 * (minusFlux + plusFlux) -
         0.5 * lambda * (plusState - minusState);
}

Eigen::VectorXd HLLFlux2D::evaluate(const HyperbolicEquation2D& equation,
                                    const Eigen::VectorXd& minusState,
                                    const Eigen::VectorXd& plusState,
                                    const Eigen::Vector2d& normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("HLLFlux2D::evaluate: state size mismatch.");
  }

  return hllFlux(equation, minusState, plusState, normal);
}

Eigen::VectorXd HLLCFlux2D::evaluate(const HyperbolicEquation2D& equation,
                                     const Eigen::VectorXd& minusState,
                                     const Eigen::VectorXd& plusState,
                                     const Eigen::Vector2d& normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("HLLCFlux2D::evaluate: state size mismatch.");
  }

  const auto* eulerEquation = dynamic_cast<const EulerEquation2D*>(&equation);
  if (!eulerEquation) {
    throw std::logic_error("HLLCFlux2D requires EulerEquation2D.");
  }

  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return Eigen::VectorXd::Zero(equation.numVars());
  }

  const Eigen::Vector2d unitNormal = normal / normalLength;
  const Eigen::VectorXd fluxMinus = equation.normalFlux(minusState, unitNormal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, unitNormal);
  const auto [speedLeft, speedRight] =
      eulerEquation->waveSpeedBounds(minusState, plusState, unitNormal);

  if (speedLeft >= 0.0) {
    return normalLength * fluxMinus;
  }
  if (speedRight <= 0.0) {
    return normalLength * fluxPlus;
  }
  if (std::abs(speedRight - speedLeft) < kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  const double densityMinus = eulerEquation->density(minusState);
  const double densityPlus = eulerEquation->density(plusState);
  const double normalVelocityMinus = eulerEquation->normalVelocity(minusState, unitNormal);
  const double normalVelocityPlus = eulerEquation->normalVelocity(plusState, unitNormal);
  const double pressureMinus = eulerEquation->pressure(minusState);
  const double pressurePlus = eulerEquation->pressure(plusState);

  const double denominator =
      densityMinus * (speedLeft - normalVelocityMinus) -
      densityPlus * (speedRight - normalVelocityPlus);
  if (std::abs(denominator) < kWaveSpeedTolerance || !std::isfinite(denominator)) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  const double contactSpeed =
      (pressurePlus - pressureMinus +
       densityMinus * normalVelocityMinus * (speedLeft - normalVelocityMinus) -
       densityPlus * normalVelocityPlus * (speedRight - normalVelocityPlus)) /
      denominator;

  if (!std::isfinite(contactSpeed)) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  if (contactSpeed >= 0.0) {
    Eigen::Vector4d starState = Eigen::Vector4d::Zero();
    if (!tryHllcStarState(*eulerEquation, minusState, unitNormal, speedLeft, contactSpeed,
                          starState)) {
      return hllFlux(equation, minusState, plusState, normal);
    }
    return normalLength * (fluxMinus + speedLeft * (starState - minusState));
  }

  Eigen::Vector4d starState = Eigen::Vector4d::Zero();
  if (!tryHllcStarState(*eulerEquation, plusState, unitNormal, speedRight, contactSpeed,
                        starState)) {
    return hllFlux(equation, minusState, plusState, normal);
  }
  return normalLength * (fluxPlus + speedRight * (starState - plusState));
}

Eigen::VectorXd RoeFlux2D::evaluate(const HyperbolicEquation2D& equation,
                                    const Eigen::VectorXd& minusState,
                                    const Eigen::VectorXd& plusState,
                                    const Eigen::Vector2d& normal) const {
  if (minusState.size() != equation.numVars() || plusState.size() != equation.numVars()) {
    throw std::invalid_argument("RoeFlux2D::evaluate: state size mismatch.");
  }

  const auto* eulerEquation = dynamic_cast<const EulerEquation2D*>(&equation);
  if (!eulerEquation) {
    throw std::logic_error("RoeFlux2D requires EulerEquation2D.");
  }

  const double normalLength = normal.norm();
  if (normalLength == 0.0) {
    return Eigen::VectorXd::Zero(equation.numVars());
  }

  const Eigen::Vector2d unitNormal = normal / normalLength;
  const Eigen::Vector2d unitTangent(-unitNormal(1), unitNormal(0));

  const double densityMinus = eulerEquation->density(minusState);
  const double densityPlus = eulerEquation->density(plusState);
  const Eigen::Vector2d velocityMinus = eulerEquation->velocity(minusState);
  const Eigen::Vector2d velocityPlus = eulerEquation->velocity(plusState);
  const double pressureMinus = eulerEquation->pressure(minusState);
  const double pressurePlus = eulerEquation->pressure(plusState);
  const double enthalpyMinus = eulerEquation->totalEnthalpy(minusState);
  const double enthalpyPlus = eulerEquation->totalEnthalpy(plusState);

  const double densityWeightMinus = std::sqrt(densityMinus);
  const double densityWeightPlus = std::sqrt(densityPlus);
  const double densityWeightSum = densityWeightMinus + densityWeightPlus;
  const double roeDensity = densityWeightMinus * densityWeightPlus;
  const Eigen::Vector2d roeVelocity =
      (densityWeightMinus * velocityMinus + densityWeightPlus * velocityPlus) /
      densityWeightSum;
  const double roeEnthalpy =
      (densityWeightMinus * enthalpyMinus + densityWeightPlus * enthalpyPlus) /
      densityWeightSum;
  const double roeSpeedSquared = roeVelocity.squaredNorm();
  const double roeSoundSpeedSquared =
      (eulerEquation->gamma() - 1.0) * (roeEnthalpy - 0.5 * roeSpeedSquared);

  if (!std::isfinite(roeSoundSpeedSquared) ||
      roeSoundSpeedSquared <= kWaveSpeedTolerance) {
    return hllFlux(equation, minusState, plusState, normal);
  }

  const double roeSoundSpeed = std::sqrt(roeSoundSpeedSquared);
  const double roeNormalVelocity = roeVelocity.dot(unitNormal);
  const double roeTangentialVelocity = roeVelocity.dot(unitTangent);
  const double normalVelocityMinus = velocityMinus.dot(unitNormal);
  const double normalVelocityPlus = velocityPlus.dot(unitNormal);
  const double tangentialVelocityMinus = velocityMinus.dot(unitTangent);
  const double tangentialVelocityPlus = velocityPlus.dot(unitTangent);

  const double densityJump = densityPlus - densityMinus;
  const double normalVelocityJump = normalVelocityPlus - normalVelocityMinus;
  const double tangentialVelocityJump =
      tangentialVelocityPlus - tangentialVelocityMinus;
  const double pressureJump = pressurePlus - pressureMinus;

  const double acousticMinusStrength =
      (pressureJump - roeDensity * roeSoundSpeed * normalVelocityJump) /
      (2.0 * roeSoundSpeedSquared);
  const double contactStrength = densityJump - pressureJump / roeSoundSpeedSquared;
  const double shearStrength = roeDensity * tangentialVelocityJump;
  const double acousticPlusStrength =
      (pressureJump + roeDensity * roeSoundSpeed * normalVelocityJump) /
      (2.0 * roeSoundSpeedSquared);

  const double absoluteAcousticMinus =
      std::abs(roeNormalVelocity - roeSoundSpeed);
  const double absoluteContact = std::abs(roeNormalVelocity);
  const double absoluteAcousticPlus =
      std::abs(roeNormalVelocity + roeSoundSpeed);

  Eigen::Vector4d dissipationRotated = Eigen::Vector4d::Zero();
  dissipationRotated +=
      absoluteAcousticMinus * acousticMinusStrength *
      Eigen::Vector4d(1.0, roeNormalVelocity - roeSoundSpeed,
                      roeTangentialVelocity,
                      roeEnthalpy - roeNormalVelocity * roeSoundSpeed);
  dissipationRotated +=
      absoluteContact * contactStrength *
      Eigen::Vector4d(1.0, roeNormalVelocity, roeTangentialVelocity,
                      0.5 * roeSpeedSquared);
  dissipationRotated +=
      absoluteContact * shearStrength *
      Eigen::Vector4d(0.0, 0.0, 1.0, roeTangentialVelocity);
  dissipationRotated +=
      absoluteAcousticPlus * acousticPlusStrength *
      Eigen::Vector4d(1.0, roeNormalVelocity + roeSoundSpeed,
                      roeTangentialVelocity,
                      roeEnthalpy + roeNormalVelocity * roeSoundSpeed);

  Eigen::Vector4d dissipation = Eigen::Vector4d::Zero();
  dissipation(EulerEquation2D::kDensityIndex) = dissipationRotated(0);
  const Eigen::Vector2d momentumDissipation =
      dissipationRotated(1) * unitNormal + dissipationRotated(2) * unitTangent;
  dissipation(EulerEquation2D::kMomentumXIndex) = momentumDissipation(0);
  dissipation(EulerEquation2D::kMomentumYIndex) = momentumDissipation(1);
  dissipation(EulerEquation2D::kEnergyIndex) = dissipationRotated(3);

  const Eigen::VectorXd fluxMinus = equation.normalFlux(minusState, unitNormal);
  const Eigen::VectorXd fluxPlus = equation.normalFlux(plusState, unitNormal);
  return 0.5 * normalLength * (fluxMinus + fluxPlus - dissipation);
}

}  // namespace dgsem
