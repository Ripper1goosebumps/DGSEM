#include "tests/common/test_utils_2d.hpp"

#include "dgsem/boundaries/2d/multicomponent_euler_boundary_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"

#include <Eigen/Dense>

#include <cmath>

namespace {

dgsem::HyperbolicFaceGeometry2D leftFace() {
  dgsem::HyperbolicFaceGeometry2D face;
  face.boundaryName = "left";
  face.outwardNormal = Eigen::Vector2d(-1.0, 0.0);
  return face;
}

double normalVelocity(const dgsem::MulticomponentEulerEquation2D& equation,
                      const Eigen::VectorXd& state) {
  return equation.normalVelocity(state, Eigen::Vector2d(-1.0, 0.0));
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  Eigen::Vector2d gammas;
  gammas << 1.4, 1.648;
  Eigen::Vector2d gasConstants;
  gasConstants << 287.0, 1578.0;
  const dgsem::MulticomponentEulerEquation2D equation(gammas,
                                                       gasConstants);

  Eigen::Vector2d referencePartialDensities;
  referencePartialDensities << 1.29 - 1.0e-10, 1.0e-10;
  const Eigen::VectorXd referenceState = equation.primitiveToConservative(
      0.0, 0.0, 100000.0, referencePartialDensities);
  const dgsem::MulticomponentCharacteristicFarfieldBoundary2D boundary(
      referenceState);
  boundary.validateForEquation(equation);

  const Eigen::VectorXd uniformExterior =
      boundary.exteriorState(equation, leftFace(), referenceState);
  requireNear((uniformExterior - referenceState).norm(), 0.0, 1.0e-9,
              "Multicomponent characteristic boundary must preserve the "
              "uniform reference state.");

  Eigen::Vector2d postShockPartialDensities;
  postShockPartialDensities << 1.7756 - 1.0e-10, 1.0e-10;
  const Eigen::VectorXd postShockState = equation.primitiveToConservative(
      -110.62, 7.0, 156980.0, postShockPartialDensities);
  const Eigen::VectorXd exterior =
      boundary.exteriorState(equation, leftFace(), postShockState);
  require(equation.isAdmissible(exterior, 1.0e-12, 1.0e-8),
          "Multicomponent characteristic boundary state must be admissible.");

  const double gamma = equation.totalGamma(postShockState);
  const double outgoingInterior =
      normalVelocity(equation, postShockState) +
      2.0 * equation.soundSpeed(postShockState) / (gamma - 1.0);
  const double outgoingExterior =
      normalVelocity(equation, exterior) +
      2.0 * equation.soundSpeed(exterior) / (gamma - 1.0);
  const double incomingReference =
      normalVelocity(equation, referenceState) -
      2.0 * std::sqrt(gamma * equation.pressure(referenceState) /
                      equation.density(referenceState)) /
          (gamma - 1.0);
  const double incomingExterior =
      normalVelocity(equation, exterior) -
      2.0 * equation.soundSpeed(exterior) / (gamma - 1.0);
  requireNear(outgoingExterior, outgoingInterior, 1.0e-9,
              "Characteristic outflow must preserve the outgoing acoustic "
              "invariant.");
  requireNear(incomingExterior, incomingReference, 1.0e-9,
              "Characteristic outflow must take the incoming acoustic "
              "invariant from the reference state.");
  requireNear(equation.velocityY(exterior), 7.0, 1.0e-12,
              "Characteristic outflow must preserve tangential velocity.");

  const Eigen::VectorXd exteriorMassFractions =
      equation.partialDensities(exterior) / equation.density(exterior);
  const Eigen::VectorXd interiorMassFractions =
      equation.partialDensities(postShockState) /
      equation.density(postShockState);
  requireNear((exteriorMassFractions - interiorMassFractions).norm(), 0.0,
              1.0e-14,
              "Characteristic outflow must preserve interior composition.");

  const Eigen::VectorXd supersonicOutflow =
      equation.primitiveToConservative(-500.0, 0.0, 100000.0,
                                       referencePartialDensities);
  const Eigen::VectorXd supersonicExterior =
      boundary.exteriorState(equation, leftFace(), supersonicOutflow);
  requireNear((supersonicExterior - supersonicOutflow).norm(), 0.0, 1.0e-12,
              "Supersonic multicomponent outflow must be extrapolated.");

  return 0;
}
