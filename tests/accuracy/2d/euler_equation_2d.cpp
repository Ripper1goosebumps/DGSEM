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

  const dgsem::HLLFlux2D hllFlux;
  const dgsem::HLLCFlux2D hllcFlux;
  const Eigen::VectorXd scaledNormalFlux = equation.normalFlux(state, scaledNormal);
  const Eigen::VectorXd hllSameStateFlux = hllFlux.evaluate(equation, state, state, scaledNormal);
  const Eigen::VectorXd hllcSameStateFlux =
      hllcFlux.evaluate(equation, state, state, scaledNormal);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(hllSameStateFlux(v), scaledNormalFlux(v), 1.0e-13,
                "HLLFlux2D should be consistent for identical states.");
    requireNear(hllcSameStateFlux(v), scaledNormalFlux(v), 1.0e-13,
                "HLLCFlux2D should be consistent for identical states.");
  }

  const Eigen::Vector4d leftContactState =
      equation.primitiveToConservative(1.0, 0.4, 0.2, 1.0);
  const Eigen::Vector4d rightContactState =
      equation.primitiveToConservative(0.5, 0.4, -0.3, 1.0);
  const Eigen::Vector2d xNormal = Eigen::Vector2d::UnitX();
  const Eigen::VectorXd expectedContactFlux =
      equation.normalFlux(leftContactState, xNormal);
  const Eigen::VectorXd computedContactFlux =
      hllcFlux.evaluate(equation, leftContactState, rightContactState, xNormal);
  for (int v = 0; v < equation.numVars(); ++v) {
    requireNear(computedContactFlux(v), expectedContactFlux(v), 1.0e-12,
                "HLLCFlux2D should preserve a right-moving contact discontinuity.");
  }

  return 0;
}
