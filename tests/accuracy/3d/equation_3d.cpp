#include "tests/common/test_utils_3d.hpp"

#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/equations/euler_3d.hpp"
#include "dgsem/fluxes/hyperbolic_numerical_flux_3d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kTolerance = 2.0e-13;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

dgsem::EulerState3D rotateState(const Eigen::VectorXd& state,
                                const Eigen::Matrix3d& rotation) {
  dgsem::EulerState3D rotated = state;
  rotated.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex) =
      rotation * state.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex);
  return rotated;
}

dgsem::EulerState3D rotateNormalFlux(const Eigen::VectorXd& flux,
                                     const Eigen::Matrix3d& rotation) {
  dgsem::EulerState3D rotated = flux;
  rotated.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex) =
      rotation * flux.segment<3>(dgsem::EulerEquation3D::kMomentumXIndex);
  return rotated;
}

void requireVectorNear(const Eigen::VectorXd& value,
                       const Eigen::VectorXd& expected, double tolerance,
                       const char* message) {
  dgsem::test::require(value.size() == expected.size(), message);
  dgsem::test::requireNear((value - expected).norm(), 0.0, tolerance, message);
}

void testLinearAdvection() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const Eigen::Vector3d velocity(1.5, -2.0, 0.75);
  const dgsem::LinearAdvectionEquation3D equation(velocity);
  Eigen::VectorXd state(1);
  state << 2.0;

  require(equation.numVars() == 1 && equation.name() == "LinearAdvection3D",
          "LinearAdvectionEquation3D metadata mismatch.");
  requireVectorNear(equation.velocity(), velocity, 0.0,
                    "LinearAdvectionEquation3D velocity mismatch.");
  requireNear(equation.fluxX(state)(0), 3.0, 0.0,
              "Linear-advection x-flux mismatch.");
  requireNear(equation.fluxY(state)(0), -4.0, 0.0,
              "Linear-advection y-flux mismatch.");
  requireNear(equation.fluxZ(state)(0), 1.5, 0.0,
              "Linear-advection z-flux mismatch.");

  const Eigen::Vector3d normal(2.0, -0.5, 1.0);
  const double normalSpeed = velocity.dot(normal);
  requireNear(equation.normalFlux(state, normal)(0),
              normalSpeed * state(0), kTolerance,
              "Linear-advection normal flux mismatch.");
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(state, state, normal);
  requireNear(speedLeft, normalSpeed, kTolerance,
              "Linear-advection left speed mismatch.");
  requireNear(speedRight, normalSpeed, kTolerance,
              "Linear-advection right speed mismatch.");
  requireNear(equation.maxWaveSpeed(state, state, normal),
              std::abs(normalSpeed), kTolerance,
              "Linear-advection maximum speed mismatch.");

  Eigen::VectorXd plusState(1);
  plusState << -0.5;
  const dgsem::RusanovFlux3D rusanov;
  const double lambda = std::abs(normalSpeed);
  const double expectedFlux =
      0.5 * normalSpeed * (state(0) + plusState(0)) -
      0.5 * lambda * (plusState(0) - state(0));
  requireNear(rusanov.evaluate(equation, state, plusState, normal)(0),
              expectedFlux, kTolerance,
              "Linear-advection Rusanov flux mismatch.");
  require(throws<std::invalid_argument>([&] {
            const dgsem::RusanovFlux3D naive(
                dgsem::RusanovWaveSpeedEstimate3D::kEulerNaive);
            (void)naive.evaluate(equation, state, plusState, normal);
          }),
          "Euler-naive Rusanov speed must reject non-Euler equations.");
  require(throws<std::invalid_argument>([] {
            const dgsem::LinearAdvectionEquation3D invalid(
                {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0});
            (void)invalid;
          }),
          "LinearAdvectionEquation3D should reject non-finite velocity.");
}

void testEulerEquationAndFlux() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  constexpr double gamma = 1.4;
  const dgsem::EulerEquation3D equation(gamma);
  const dgsem::EulerState3D state =
      equation.primitiveToConservative(1.2, 2.0, -0.5, 0.75, 1.0);

  require(equation.numVars() == 5 && equation.name() == "Euler3D",
          "EulerEquation3D metadata mismatch.");
  requireNear(state(dgsem::EulerEquation3D::kDensityIndex), 1.2,
              kTolerance, "Euler 3D density conversion mismatch.");
  requireNear(state(dgsem::EulerEquation3D::kMomentumXIndex), 2.4,
              kTolerance, "Euler 3D x-momentum conversion mismatch.");
  requireNear(state(dgsem::EulerEquation3D::kMomentumYIndex), -0.6,
              kTolerance, "Euler 3D y-momentum conversion mismatch.");
  requireNear(state(dgsem::EulerEquation3D::kMomentumZIndex), 0.9,
              kTolerance, "Euler 3D z-momentum conversion mismatch.");
  requireNear(state(dgsem::EulerEquation3D::kEnergyIndex), 5.3875,
              kTolerance, "Euler 3D energy conversion mismatch.");

  const dgsem::EulerState3D primitive =
      equation.conservativeToPrimitive(state);
  const dgsem::EulerState3D expectedPrimitive =
      (dgsem::EulerState3D() << 1.2, 2.0, -0.5, 0.75, 1.0).finished();
  requireVectorNear(primitive, expectedPrimitive, kTolerance,
                    "Euler 3D conservative/primitive round trip failed.");
  requireVectorNear(equation.velocity(state), Eigen::Vector3d(2.0, -0.5, 0.75),
                    kTolerance, "Euler 3D velocity mismatch.");
  requireNear(equation.pressure(state), 1.0, kTolerance,
              "Euler 3D pressure mismatch.");
  requireNear(equation.soundSpeed(state), std::sqrt(gamma / 1.2),
              kTolerance, "Euler 3D sound-speed mismatch.");
  requireNear(equation.totalEnthalpy(state), 6.3875 / 1.2,
              kTolerance, "Euler 3D total-enthalpy mismatch.");

  const dgsem::EulerState3D expectedFluxX =
      (dgsem::EulerState3D() << 2.4, 5.8, -1.2, 1.8, 12.775).finished();
  const dgsem::EulerState3D expectedFluxY =
      (dgsem::EulerState3D() << -0.6, -1.2, 1.3, -0.45, -3.19375).finished();
  const dgsem::EulerState3D expectedFluxZ =
      (dgsem::EulerState3D() << 0.9, 1.8, -0.45, 1.675, 4.790625).finished();
  requireVectorNear(equation.fluxX(state), expectedFluxX, kTolerance,
                    "Euler 3D x-flux mismatch.");
  requireVectorNear(equation.fluxY(state), expectedFluxY, kTolerance,
                    "Euler 3D y-flux mismatch.");
  requireVectorNear(equation.fluxZ(state), expectedFluxZ, kTolerance,
                    "Euler 3D z-flux mismatch.");

  const Eigen::Vector3d normal(2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0);
  const Eigen::VectorXd projectedFlux =
      normal.x() * equation.fluxX(state) +
      normal.y() * equation.fluxY(state) +
      normal.z() * equation.fluxZ(state);
  requireVectorNear(equation.normalFlux(state, normal), projectedFlux,
                    5.0e-13,
                    "Euler 3D normal flux must equal coordinate projection.");
  requireNear(equation.normalVelocity(state, normal), 2.0, kTolerance,
              "Euler 3D normal velocity mismatch.");

  const double soundSpeed = std::sqrt(gamma / 1.2);
  const auto [speedLeft, speedRight] =
      equation.waveSpeedBounds(state, state, normal);
  requireNear(speedLeft, 2.0 - soundSpeed, kTolerance,
              "Euler 3D left wave-speed bound mismatch.");
  requireNear(speedRight, 2.0 + soundSpeed, kTolerance,
              "Euler 3D right wave-speed bound mismatch.");
  requireNear(equation.maxWaveSpeed(state, state, normal),
              2.0 + soundSpeed, kTolerance,
              "Euler 3D maximum wave speed mismatch.");
  const auto [zeroLeft, zeroRight] = equation.waveSpeedBounds(
      state, state, Eigen::Vector3d::Zero());
  requireNear(zeroLeft, 0.0, 0.0,
              "Euler 3D zero-normal left speed should vanish.");
  requireNear(zeroRight, 0.0, 0.0,
              "Euler 3D zero-normal right speed should vanish.");

  const dgsem::EulerState3D leftState =
      equation.primitiveToConservative(0.9, -0.3, 0.7, 0.2, 1.1);
  const dgsem::EulerState3D rightState =
      equation.primitiveToConservative(1.4, 0.2, -0.1, -0.4, 0.8);
  const Eigen::Vector3d obliqueNormal(1.2, -0.5, 0.7);
  const dgsem::RusanovFlux3D rusanov;
  const Eigen::VectorXd numericalFlux =
      rusanov.evaluate(equation, leftState, rightState, obliqueNormal);
  const auto [lambdaLeft, lambdaRight] =
      equation.waveSpeedBounds(leftState, rightState, obliqueNormal);
  const double lambda = std::max(std::abs(lambdaLeft), std::abs(lambdaRight));
  const Eigen::VectorXd expectedNumericalFlux =
      0.5 * (equation.normalFlux(leftState, obliqueNormal) +
             equation.normalFlux(rightState, obliqueNormal)) -
      0.5 * lambda * (rightState - leftState);
  requireVectorNear(numericalFlux, expectedNumericalFlux, 8.0e-13,
                    "Euler 3D Rusanov formula mismatch.");
  requireVectorNear(rusanov.evaluate(equation, state, state, obliqueNormal),
                    equation.normalFlux(state, obliqueNormal), 8.0e-13,
                    "Euler 3D Rusanov flux must be consistent.");
  requireVectorNear(
      numericalFlux,
      -rusanov.evaluate(equation, rightState, leftState, -obliqueNormal),
      8.0e-13,
      "Euler 3D Rusanov flux must conserve under state/normal reversal.");

  const dgsem::RusanovFlux3D naiveRusanov(
      dgsem::RusanovWaveSpeedEstimate3D::kEulerNaive);
  const double naiveLambda =
      std::max(std::abs(equation.normalVelocity(leftState, obliqueNormal)),
               std::abs(equation.normalVelocity(rightState, obliqueNormal))) +
      obliqueNormal.norm() *
          std::max(equation.soundSpeed(leftState),
                   equation.soundSpeed(rightState));
  const Eigen::VectorXd expectedNaiveFlux =
      0.5 * (equation.normalFlux(leftState, obliqueNormal) +
             equation.normalFlux(rightState, obliqueNormal)) -
      0.5 * naiveLambda * (rightState - leftState);
  require(naiveRusanov.name() == "RusanovEulerNaive",
          "Euler 3D naive Rusanov name mismatch.");
  requireVectorNear(
      naiveRusanov.evaluate(equation, leftState, rightState, obliqueNormal),
      expectedNaiveFlux, 8.0e-13,
      "Euler 3D naive Rusanov wave-speed estimate mismatch.");

  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0,
              1.0, 0.0, 0.0,
              0.0, 1.0, 0.0;
  const dgsem::EulerState3D rotatedLeft = rotateState(leftState, rotation);
  const dgsem::EulerState3D rotatedRight = rotateState(rightState, rotation);
  const Eigen::Vector3d rotatedNormal = rotation * obliqueNormal;
  requireVectorNear(
      equation.normalFlux(rotatedLeft, rotatedNormal),
      rotateNormalFlux(equation.normalFlux(leftState, obliqueNormal), rotation),
      8.0e-13, "Euler 3D physical flux must be rotationally covariant.");
  requireVectorNear(
      rusanov.evaluate(equation, rotatedLeft, rotatedRight, rotatedNormal),
      rotateNormalFlux(numericalFlux, rotation), 1.0e-12,
      "Euler 3D Rusanov flux must be rotationally covariant.");

  const std::vector<std::shared_ptr<dgsem::HyperbolicNumericalFlux3D>>
      additionalFluxes = {
          std::make_shared<dgsem::HLLFlux3D>(),
          std::make_shared<dgsem::HLLCFlux3D>(),
          std::make_shared<dgsem::EulerRanochaRusanovFlux3D>()};
  for (const auto& flux : additionalFluxes) {
    const Eigen::VectorXd value =
        flux->evaluate(equation, leftState, rightState, obliqueNormal);
    require(value.allFinite(),
            "Euler 3D surface flux must return a finite value.");
    requireVectorNear(
        flux->evaluate(equation, state, state, obliqueNormal),
        equation.normalFlux(state, obliqueNormal), 2.0e-12,
        "Euler 3D surface flux must be consistent.");
    requireVectorNear(
        value,
        -flux->evaluate(equation, rightState, leftState, -obliqueNormal),
        2.0e-12,
        "Euler 3D surface flux must conserve under state/normal reversal.");
    requireVectorNear(
        flux->evaluate(equation, rotatedLeft, rotatedRight,
                       rotatedNormal),
        rotateNormalFlux(value, rotation), 3.0e-12,
        "Euler 3D surface flux must be rotationally covariant.");
  }

  const dgsem::HLLCFlux3D hllc;
  const Eigen::Vector3d contactNormal = Eigen::Vector3d(1.0, 2.0, -1.0).normalized();
  const Eigen::Vector3d contactVelocity(0.2, -0.1, 0.0);
  const double contactNormalSpeed = contactVelocity.dot(contactNormal);
  const dgsem::EulerState3D contactLeft = equation.primitiveToConservative(
      0.7, contactVelocity.x(), contactVelocity.y(), contactVelocity.z(),
      1.3);
  const dgsem::EulerState3D contactRight = equation.primitiveToConservative(
      1.6, contactVelocity.x(), contactVelocity.y(), contactVelocity.z(),
      1.3);
  const Eigen::VectorXd contactFlux =
      hllc.evaluate(equation, contactLeft, contactRight, contactNormal);
  const Eigen::VectorXd expectedContactFlux =
      contactNormalSpeed >= 0.0
          ? equation.normalFlux(contactLeft, contactNormal)
          : equation.normalFlux(contactRight, contactNormal);
  requireVectorNear(contactFlux, expectedContactFlux, 2.0e-12,
                    "Euler 3D HLLC flux must exactly resolve a contact.");

  const dgsem::EulerState3D lowPressureLeft =
      equation.primitiveToConservative(1.0, -2.0, 0.3, -0.1, 1.0e-10);
  const dgsem::EulerState3D lowPressureRight =
      equation.primitiveToConservative(0.8, 2.0, -0.2, 0.4, 2.0e-10);
  require(hllc.evaluate(equation, lowPressureLeft, lowPressureRight,
                        Eigen::Vector3d::UnitX()).allFinite(),
          "Euler 3D HLLC low-pressure fallback must remain finite.");
  require(throws<std::logic_error>([&] {
            Eigen::VectorXd scalarLeft(1);
            Eigen::VectorXd scalarRight(1);
            scalarLeft << 1.0;
            scalarRight << 0.5;
            const dgsem::LinearAdvectionEquation3D scalarEquation(
                Eigen::Vector3d::UnitX());
            (void)hllc.evaluate(scalarEquation, scalarLeft, scalarRight,
                                Eigen::Vector3d::UnitX());
          }),
          "HLLCFlux3D must reject non-Euler equations.");

  require(throws<std::invalid_argument>([] {
            const dgsem::EulerEquation3D invalid(1.0);
            (void)invalid;
          }),
          "EulerEquation3D should reject gamma <= 1.");
  require(throws<std::invalid_argument>([] {
            const dgsem::EulerEquation3D invalid(
                std::numeric_limits<double>::infinity());
            (void)invalid;
          }),
          "EulerEquation3D should reject non-finite gamma.");
  require(throws<std::invalid_argument>([&] {
            (void)equation.primitiveToConservative(
                0.0, 0.0, 0.0, 0.0, 1.0);
          }),
          "EulerEquation3D should reject non-positive density.");
  require(throws<std::invalid_argument>([&] {
            dgsem::EulerState3D invalid = state;
            invalid(dgsem::EulerEquation3D::kEnergyIndex) = 0.1;
            (void)equation.pressure(invalid);
          }),
          "EulerEquation3D should reject non-positive pressure.");
  require(throws<std::invalid_argument>([&] {
            (void)equation.fluxX(Eigen::VectorXd::Zero(4));
          }),
          "EulerEquation3D should reject incorrect state sizes.");
}

}  // namespace

int main() {
  testLinearAdvection();
  testEulerEquationAndFlux();
  return 0;
}
