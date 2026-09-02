#include "tests/common/test_utils_2d.hpp"

#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/fluxes/2d/pressure_equilibrium_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/pressure_equilibrium_volume_integral_2d.hpp"

#include <Eigen/Dense>

#include <cmath>

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;
  using Equation =
      dgsem::PressureEquilibriumMulticomponentEulerEquation2D;

  Eigen::Vector2d gammas;
  gammas << 1.4, 5.0 / 3.0;
  Eigen::Vector2d gasConstants;
  gasConstants << 287.0, 2077.0;
  const Equation equation(gammas, gasConstants);

  require(equation.numVars() == 6 && equation.thetaIndex() == 5,
          "Two-species pressure-equilibrium Euler must have six variables.");

  Eigen::Vector2d pureAir;
  pureAir << 1.29, 0.0;
  const Eigen::VectorXd air = equation.primitiveToConservative(
      25.0, -3.0, 100000.0, pureAir);
  requireNear(equation.theta(air), 2.5, 1.0e-14,
              "Pure-air theta mismatch.");
  requireNear(equation.pressure(air), 100000.0, 1.0e-9,
              "Pressure closure mismatch for pure air.");
  requireNear(equation.equationOfStatePressure(air), 100000.0, 1.0e-9,
              "EOS pressure mismatch for pure air.");
  require(equation.partialDensity(air, 1) == 0.0,
          "Pure air must retain an exact zero helium density.");
  require(equation.isAdmissible(air, 0.0, 1.0e-8),
          "Pure air with an exact absent species must be admissible.");

  Eigen::Vector2d nearVacuumPartialDensities;
  nearVacuumPartialDensities << 5.0e-13, 0.0;
  const Eigen::VectorXd nearVacuum = equation.primitiveToConservative(
      0.0, 0.0, 1.0e-8, nearVacuumPartialDensities);
  require(equation.isAdmissible(
              nearVacuum, 0.0, 1.0e-12, 1.0e-12, 0.0),
          "A positive near-vacuum state must pass without a density floor.");
  require(!equation.isAdmissible(
              nearVacuum, 0.0, 1.0e-12, 1.0e-12, 1.0e-12),
          "The total-density floor must reject a near-vacuum state.");

  const double temperature =
      100000.0 / (1.29 * gasConstants(0));
  const double heliumDensity =
      100000.0 / (gasConstants(1) * temperature);
  Eigen::Vector2d pureHelium;
  pureHelium << 0.0, heliumDensity;
  const Eigen::VectorXd helium = equation.primitiveToConservative(
      25.0, -3.0, 100000.0, pureHelium);
  requireNear(equation.theta(helium), 1.5, 1.0e-14,
              "Pure-helium theta mismatch.");
  requireNear(equation.temperature(helium), temperature, 1.0e-12,
              "Air and helium must begin at equal temperature.");
  require(equation.partialDensity(helium, 0) == 0.0,
          "Pure helium must retain an exact zero air density.");

  require(equation.fluxX(air)(equation.thetaIndex()) == 0.0 &&
              equation.fluxY(air)(equation.thetaIndex()) == 0.0,
          "Theta must not be placed in the conservative flux block.");
  const dgsem::PressureEquilibriumRusanovFlux2D surfaceFlux;
  const Eigen::VectorXd numerical = surfaceFlux.evaluate(
      equation, air, helium, Eigen::Vector2d::UnitX());
  require(numerical(equation.thetaIndex()) == 0.0,
          "The pressure-equilibrium Rusanov theta flux must be zero.");

  const Eigen::VectorXd stationaryAir =
      equation.primitiveToConservative(0.0, 0.0, 100000.0, pureAir);
  const Eigen::VectorXd stationaryHelium =
      equation.primitiveToConservative(
          0.0, 0.0, 100000.0, pureHelium);
  const dgsem::PressureEquilibriumHLLCFlux2D hllcFlux;
  const Eigen::VectorXd contactFlux = hllcFlux.evaluate(
      equation, stationaryAir, stationaryHelium,
      Eigen::Vector2d::UnitX());
  requireNear(contactFlux(Equation::kMomentumXIndex),
              100000.0, 1.0e-9,
              "HLLC must preserve the material-contact pressure flux.");
  requireNear(contactFlux(Equation::kEnergyIndex), 0.0, 1.0e-14,
              "A stationary material contact must have zero energy flux.");
  requireNear(contactFlux(equation.partialDensityIndex(0)),
              0.0, 1.0e-14,
              "A stationary material contact must have zero air flux.");
  requireNear(contactFlux(equation.partialDensityIndex(1)),
              0.0, 1.0e-14,
              "A stationary material contact must have zero helium flux.");

  const dgsem::PressureEquilibriumSplitVolumeFlux2D splitFlux;
  const Eigen::VectorXd consistentX = splitFlux.fluxX(equation, air, air);
  const Eigen::VectorXd consistentY = splitFlux.fluxY(equation, air, air);
  require((consistentX - equation.fluxX(air)).cwiseAbs().maxCoeff() <
              1.0e-9,
          "Pressure-equilibrium split x flux must be consistent.");
  require((consistentY - equation.fluxY(air)).cwiseAbs().maxCoeff() <
              1.0e-9,
          "Pressure-equilibrium split y flux must be consistent.");
  const Eigen::VectorXd airHeliumX =
      splitFlux.fluxX(equation, air, helium);
  const Eigen::VectorXd heliumAirX =
      splitFlux.fluxX(equation, helium, air);
  const Eigen::VectorXd airHeliumY =
      splitFlux.fluxY(equation, air, helium);
  const Eigen::VectorXd heliumAirY =
      splitFlux.fluxY(equation, helium, air);
  require(airHeliumX.allFinite() && airHeliumY.allFinite(),
          "Split volume flux must accept exact zero absent species.");
  require((airHeliumX - heliumAirX).cwiseAbs().maxCoeff() < 1.0e-9 &&
              (airHeliumY - heliumAirY).cwiseAbs().maxCoeff() < 1.0e-9,
          "Pressure-equilibrium split volume flux must be symmetric.");
  require(airHeliumX(equation.thetaIndex()) == 0.0 &&
              airHeliumY(equation.thetaIndex()) == 0.0,
          "Split conservative volume flux must leave theta to the "
          "nonconservative volume operator.");

  const Eigen::VectorXd airFluctuation =
      equation.nonconservativeInterfaceFluctuation(
          air, helium, Eigen::Vector2d::UnitX());
  requireNear(airFluctuation(equation.thetaIndex()), 0.0, 1.0e-14,
              "The upwind theta state must give zero outgoing fluctuation.");
  const Eigen::VectorXd heliumFluctuation =
      equation.nonconservativeInterfaceFluctuation(
          helium, air, -Eigen::Vector2d::UnitX());
  requireNear(heliumFluctuation(equation.thetaIndex()), -25.0, 1.0e-12,
              "Incoming helium-side theta fluctuation mismatch.");

  const Eigen::VectorXd fasterAir = equation.primitiveToConservative(
      -10.0, 2.0, 120000.0, pureAir);
  const Eigen::VectorXd constantThetaFluctuation =
      equation.nonconservativeInterfaceFluctuation(
          air, fasterAir, Eigen::Vector2d::UnitX());
  requireNear(constantThetaFluctuation(equation.thetaIndex()),
              0.0, 1.0e-14,
              "A constant theta must remain constant across a velocity jump.");

  const Equation hllcThetaEquation(
      gammas, gasConstants,
      dgsem::PressureEquilibriumThetaInterfaceSpeed2D::kHLLCContact);
  require(hllcThetaEquation.thetaInterfaceSpeed() ==
              dgsem::PressureEquilibriumThetaInterfaceSpeed2D::kHLLCContact,
          "The theta interface-speed selector must retain HLLC contact mode.");
  double contactSpeed = 0.0;
  require(hllcThetaEquation.tryHLLCContactWaveSpeed(
              fasterAir, helium, Eigen::Vector2d::UnitX(), contactSpeed),
          "The HLLC theta path must obtain a finite contact speed.");
  const double arithmeticSpeed =
      0.5 * (equation.velocityX(fasterAir) +
             equation.velocityX(helium));
  require(std::abs(contactSpeed - arithmeticSpeed) > 1.0e-3,
          "The path test states must distinguish arithmetic and HLLC speeds.");
  const Eigen::VectorXd arithmeticIncoming =
      equation.nonconservativeInterfaceFluctuation(
          helium, fasterAir, -Eigen::Vector2d::UnitX());
  const Eigen::VectorXd hllcIncoming =
      hllcThetaEquation.nonconservativeInterfaceFluctuation(
          helium, fasterAir, -Eigen::Vector2d::UnitX());
  requireNear(arithmeticIncoming(equation.thetaIndex()),
              -arithmeticSpeed *
                  (equation.theta(fasterAir) - equation.theta(helium)),
              1.0e-12,
              "Arithmetic-mean theta fluctuation mismatch.");
  requireNear(hllcIncoming(equation.thetaIndex()),
              -contactSpeed *
                  (equation.theta(fasterAir) - equation.theta(helium)),
              1.0e-12,
              "HLLC-contact theta fluctuation mismatch.");

  return 0;
}
