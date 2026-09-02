#include "tests/common/test_utils_2d.hpp"

#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"

#include <cmath>
#include <stdexcept>

namespace {

bool throwsInvalidArgumentForBadGamma() {
  try {
    const dgsem::EulerEquation2D equation(1.0);
    (void)equation;
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

long double stableLogarithmicMeanReference(long double left,
                                           long double right) {
  const long double f = (right - left) / (right + left);
  const long double f2 = f * f;
  const long double denominator =
      2.0L + f2 * (2.0L / 3.0L +
                   f2 * (2.0L / 5.0L + f2 * (2.0L / 7.0L)));
  return (left + right) / denominator;
}

long double stableInverseLogarithmicMeanReference(long double left,
                                                  long double right) {
  const long double f = (right - left) / (right + left);
  const long double f2 = f * f;
  const long double numerator =
      2.0L + f2 * (2.0L / 3.0L +
                   f2 * (2.0L / 5.0L + f2 * (2.0L / 7.0L)));
  return numerator / (left + right);
}

Eigen::Vector4d stableRanochaFluxXReference(
    const dgsem::EulerEquation2D& equation,
    const Eigen::VectorXd& leftState, const Eigen::VectorXd& rightState) {
  const long double densityLeft = equation.density(leftState);
  const long double densityRight = equation.density(rightState);
  const long double velocityXLeft = equation.velocityX(leftState);
  const long double velocityXRight = equation.velocityX(rightState);
  const long double velocityYLeft = equation.velocityY(leftState);
  const long double velocityYRight = equation.velocityY(rightState);
  const long double pressureLeft = equation.pressure(leftState);
  const long double pressureRight = equation.pressure(rightState);

  const long double densityMean =
      stableLogarithmicMeanReference(densityLeft, densityRight);
  const long double inverseRhoOverPressureMean =
      pressureLeft * pressureRight * stableInverseLogarithmicMeanReference(
                                         densityLeft * pressureRight,
                                         densityRight * pressureLeft);
  const long double velocityXMean =
      0.5L * (velocityXLeft + velocityXRight);
  const long double velocityYMean =
      0.5L * (velocityYLeft + velocityYRight);
  const long double pressureMean =
      0.5L * (pressureLeft + pressureRight);
  const long double velocityProductMean =
      0.5L * (velocityXLeft * velocityXRight +
              velocityYLeft * velocityYRight);
  const long double massFlux = densityMean * velocityXMean;

  Eigen::Vector4d flux;
  flux(dgsem::EulerEquation2D::kDensityIndex) =
      static_cast<double>(massFlux);
  flux(dgsem::EulerEquation2D::kMomentumXIndex) =
      static_cast<double>(massFlux * velocityXMean + pressureMean);
  flux(dgsem::EulerEquation2D::kMomentumYIndex) =
      static_cast<double>(massFlux * velocityYMean);
  flux(dgsem::EulerEquation2D::kEnergyIndex) = static_cast<double>(
      massFlux *
          (velocityProductMean +
           inverseRhoOverPressureMean / (equation.gamma() - 1.0)) +
      0.5L * (pressureLeft * velocityXRight +
              pressureRight * velocityXLeft));
  return flux;
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  constexpr double gamma = 1.4;
  const dgsem::EulerEquation2D equation(gamma);
  const Eigen::Vector4d state =
      equation.primitiveToConservative(1.2, 2.0, -0.5, 1.0);

  require(equation.numVars() == 4, "EulerEquation2D should have four variables.");
  require(equation.name() == "Euler2D", "EulerEquation2D name mismatch.");
  require(throwsInvalidArgumentForBadGamma(),
          "EulerEquation2D should reject gamma <= 1.");

  requireNear(state(dgsem::EulerEquation2D::kDensityIndex), 1.2, 1.0e-14,
              "EulerEquation2D density conversion mismatch.");
  requireNear(state(dgsem::EulerEquation2D::kMomentumXIndex), 2.4, 1.0e-14,
              "EulerEquation2D x-momentum conversion mismatch.");
  requireNear(state(dgsem::EulerEquation2D::kMomentumYIndex), -0.6, 1.0e-14,
              "EulerEquation2D y-momentum conversion mismatch.");
  requireNear(state(dgsem::EulerEquation2D::kEnergyIndex), 5.05, 1.0e-14,
              "EulerEquation2D total energy conversion mismatch.");

  const Eigen::Vector4d primitive = equation.conservativeToPrimitive(state);
  requireNear(primitive(0), 1.2, 1.0e-14, "EulerEquation2D primitive density mismatch.");
  requireNear(primitive(1), 2.0, 1.0e-14, "EulerEquation2D primitive velocity-x mismatch.");
  requireNear(primitive(2), -0.5, 1.0e-14, "EulerEquation2D primitive velocity-y mismatch.");
  requireNear(primitive(3), 1.0, 1.0e-14, "EulerEquation2D primitive pressure mismatch.");

  const Eigen::VectorXd fluxX = equation.fluxX(state);
  requireNear(fluxX(dgsem::EulerEquation2D::kDensityIndex), 2.4, 1.0e-14,
              "EulerEquation2D fluxX density component mismatch.");
  requireNear(fluxX(dgsem::EulerEquation2D::kMomentumXIndex), 5.8, 1.0e-14,
              "EulerEquation2D fluxX x-momentum component mismatch.");
  requireNear(fluxX(dgsem::EulerEquation2D::kMomentumYIndex), -1.2, 1.0e-14,
              "EulerEquation2D fluxX y-momentum component mismatch.");
  requireNear(fluxX(dgsem::EulerEquation2D::kEnergyIndex), 12.1, 1.0e-14,
              "EulerEquation2D fluxX energy component mismatch.");

  const Eigen::VectorXd fluxY = equation.fluxY(state);
  requireNear(fluxY(dgsem::EulerEquation2D::kDensityIndex), -0.6, 1.0e-14,
              "EulerEquation2D fluxY density component mismatch.");
  requireNear(fluxY(dgsem::EulerEquation2D::kMomentumXIndex), -1.2, 1.0e-14,
              "EulerEquation2D fluxY x-momentum component mismatch.");
  requireNear(fluxY(dgsem::EulerEquation2D::kMomentumYIndex), 1.3, 1.0e-14,
              "EulerEquation2D fluxY y-momentum component mismatch.");
  requireNear(fluxY(dgsem::EulerEquation2D::kEnergyIndex), -3.025, 1.0e-14,
              "EulerEquation2D fluxY energy component mismatch.");

  const dgsem::EulerRanochaFlux2D volumeFlux;
  const Eigen::VectorXd sameStateVolumeFluxX =
      volumeFlux.fluxX(equation, state, state);
  const Eigen::VectorXd sameStateVolumeFluxY =
      volumeFlux.fluxY(equation, state, state);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(sameStateVolumeFluxX(v), fluxX(v), 1.0e-13,
                "EulerRanochaFlux2D fluxX should be consistent.");
    requireNear(sameStateVolumeFluxY(v), fluxY(v), 1.0e-13,
                "EulerRanochaFlux2D fluxY should be consistent.");
  }

  const Eigen::Vector4d leftState =
      equation.primitiveToConservative(0.9, -0.3, 0.7, 1.1);
  const Eigen::Vector4d rightState =
      equation.primitiveToConservative(1.4, 0.2, -0.1, 0.8);
  const Eigen::VectorXd fluxXLeftRight =
      volumeFlux.fluxX(equation, leftState, rightState);
  const Eigen::VectorXd fluxXRightLeft =
      volumeFlux.fluxX(equation, rightState, leftState);
  const Eigen::VectorXd fluxYLeftRight =
      volumeFlux.fluxY(equation, leftState, rightState);
  const Eigen::VectorXd fluxYRightLeft =
      volumeFlux.fluxY(equation, rightState, leftState);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(fluxXLeftRight(v), fluxXRightLeft(v), 1.0e-13,
                "EulerRanochaFlux2D fluxX should be symmetric.");
    requireNear(fluxYLeftRight(v), fluxYRightLeft(v), 1.0e-13,
                "EulerRanochaFlux2D fluxY should be symmetric.");
  }

  // In smooth-flow tails the two thermodynamic states can be almost equal.
  // This case detects cancellation in log(y) - log(x), particularly in the
  // inverse logarithmic mean used by the Ranocha energy flux.
  const double nearDensityLeft = 0.987654321;
  const double nearDensityRight = nearDensityLeft * (1.0 + 1.0e-9);
  const double machParameter = 0.4;
  const double nearPressureLeft =
      std::pow(nearDensityLeft, gamma) /
      (gamma * machParameter * machParameter);
  const double nearPressureRight =
      std::pow(nearDensityRight, gamma) /
      (gamma * machParameter * machParameter);
  const Eigen::Vector4d nearLeftState = equation.primitiveToConservative(
      nearDensityLeft, 1.0, 1.0, nearPressureLeft);
  const Eigen::Vector4d nearRightState = equation.primitiveToConservative(
      nearDensityRight, 1.0, 1.0, nearPressureRight);
  const Eigen::VectorXd computedNearFlux =
      volumeFlux.fluxX(equation, nearLeftState, nearRightState);
  const Eigen::Vector4d expectedNearFlux = stableRanochaFluxXReference(
      equation, nearLeftState, nearRightState);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(computedNearFlux(v), expectedNearFlux(v), 5.0e-13,
                "EulerRanochaFlux2D must retain accuracy for nearly equal states.");
  }

  const Eigen::Vector2d unitNormal(0.6, 0.8);
  const Eigen::VectorXd normalFlux = equation.normalFlux(state, unitNormal);
  requireNear(normalFlux(dgsem::EulerEquation2D::kDensityIndex), 0.96, 1.0e-14,
              "EulerEquation2D normal flux density component mismatch.");
  requireNear(equation.normalVelocity(state, unitNormal), 0.8, 1.0e-14,
              "EulerEquation2D normal velocity mismatch.");

  const double soundSpeed = std::sqrt(gamma / 1.2);
  const auto [leftSpeed, rightSpeed] =
      equation.waveSpeedBounds(state, state, unitNormal);
  requireNear(leftSpeed, 0.8 - soundSpeed, 1.0e-14,
              "EulerEquation2D left wave speed mismatch.");
  requireNear(rightSpeed, 0.8 + soundSpeed, 1.0e-14,
              "EulerEquation2D right wave speed mismatch.");
  requireNear(equation.maxWaveSpeed(state, state, unitNormal),
              std::abs(0.8) + soundSpeed, 1.0e-14,
              "EulerEquation2D max wave speed mismatch.");

  const Eigen::Vector2d scaledNormal(2.0, 0.0);
  requireNear(equation.maxWaveSpeed(state, state, scaledNormal),
              std::abs(4.0) + 2.0 * soundSpeed, 1.0e-14,
              "EulerEquation2D wave speed should scale with normal length.");

  const dgsem::RusanovFlux2D naiveRusanov(
      dgsem::RusanovWaveSpeedEstimate2D::kEulerNaive);
  const Eigen::Vector4d fastState =
      equation.primitiveToConservative(1.0, 2.0, 0.0, 0.1);
  const Eigen::Vector4d highSoundSpeedState =
      equation.primitiveToConservative(1.0, 0.1, 0.0, 2.0);
  const Eigen::Vector2d xNormal = Eigen::Vector2d::UnitX();
  const double naiveLambda =
      2.0 + std::sqrt(gamma * 2.0);
  const Eigen::Vector4d expectedNaiveRusanov =
      0.5 * (equation.normalFlux(fastState, xNormal) +
             equation.normalFlux(highSoundSpeedState, xNormal)) -
      0.5 * naiveLambda * (highSoundSpeedState - fastState);
  const Eigen::VectorXd computedNaiveRusanov =
      naiveRusanov.evaluate(equation, fastState, highSoundSpeedState,
                            xNormal);
  require(naiveRusanov.name() == "RusanovEulerNaive",
          "Euler-naive Rusanov flux name mismatch.");
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(computedNaiveRusanov(v), expectedNaiveRusanov(v),
                1.0e-13,
                "Euler-naive Rusanov wave speed must match Trixi.");
  }

  const dgsem::HLLFlux2D hllFlux;
  const dgsem::HLLCFlux2D hllcFlux;
  const dgsem::RoeFlux2D roeFlux;
  const Eigen::VectorXd scaledNormalFlux = equation.normalFlux(state, scaledNormal);
  const Eigen::VectorXd hllSameStateFlux = hllFlux.evaluate(equation, state, state, scaledNormal);
  const Eigen::VectorXd hllcSameStateFlux =
      hllcFlux.evaluate(equation, state, state, scaledNormal);
  const Eigen::VectorXd roeSameStateFlux =
      roeFlux.evaluate(equation, state, state, scaledNormal);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(hllSameStateFlux(v), scaledNormalFlux(v), 1.0e-13,
                "HLLFlux2D should be consistent for identical states.");
    requireNear(hllcSameStateFlux(v), scaledNormalFlux(v), 1.0e-13,
                "HLLCFlux2D should be consistent for identical states.");
    requireNear(roeSameStateFlux(v), scaledNormalFlux(v), 1.0e-13,
                "RoeFlux2D should be consistent for identical states.");
  }

  const Eigen::Vector4d leftContactState =
      equation.primitiveToConservative(1.0, 0.4, 0.2, 1.0);
  const Eigen::Vector4d rightContactState =
      equation.primitiveToConservative(0.5, 0.4, -0.3, 1.0);
  const Eigen::VectorXd expectedContactFlux =
      equation.normalFlux(leftContactState, xNormal);
  const Eigen::VectorXd computedContactFlux =
      hllcFlux.evaluate(equation, leftContactState, rightContactState, xNormal);
  const Eigen::VectorXd computedRoeContactFlux =
      roeFlux.evaluate(equation, leftContactState, rightContactState, xNormal);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(computedContactFlux(v), expectedContactFlux(v), 1.0e-12,
                "HLLCFlux2D should preserve a right-moving contact discontinuity.");
    requireNear(computedRoeContactFlux(v), expectedContactFlux(v), 1.0e-12,
                "RoeFlux2D should preserve a right-moving contact discontinuity.");
  }

  const Eigen::Vector2d obliqueNormal(1.2, -0.5);
  const Eigen::VectorXd roeForwardFlux =
      roeFlux.evaluate(equation, leftState, rightState, obliqueNormal);
  const Eigen::VectorXd roeReverseFlux =
      roeFlux.evaluate(equation, rightState, leftState, -obliqueNormal);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(roeForwardFlux(v), -roeReverseFlux(v), 1.0e-12,
                "RoeFlux2D should be conservative under state and normal reversal.");
  }

  const Eigen::VectorXd roeZeroNormalFlux =
      roeFlux.evaluate(equation, leftState, rightState, Eigen::Vector2d::Zero());
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(roeZeroNormalFlux(v), 0.0, 1.0e-14,
                "RoeFlux2D should vanish for a zero normal.");
  }

  return 0;
}
