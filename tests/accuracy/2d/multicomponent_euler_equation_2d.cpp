#include "tests/common/test_utils_2d.hpp"

#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"
#include "dgsem/limiters/2d/multicomponent_euler_positivity_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <stdexcept>

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  Eigen::Vector2d gammas;
  gammas << 1.4, 1.648;
  Eigen::Vector2d gasConstants;
  gasConstants << 287.0, 1578.0;
  const dgsem::MulticomponentEulerEquation2D equation(gammas, gasConstants);

  require(equation.numVars() == 5,
          "Two-species Euler must have five conservative variables.");
  require(equation.partialDensityIndex(0) == 3 &&
              equation.partialDensityIndex(1) == 4,
          "Multicomponent state ordering must match Trixi.");

  Eigen::Vector2d air;
  air << 1.29 - 1.0e-10, 1.0e-10;
  const Eigen::VectorXd state = equation.primitiveToConservative(
      -12.0, 3.0, 100000.0, air);
  requireNear(equation.density(state), 1.29, 1.0e-13,
              "Mixture density mismatch.");
  requireNear(equation.velocityX(state), -12.0, 1.0e-13,
              "Mixture x velocity mismatch.");
  requireNear(equation.velocityY(state), 3.0, 1.0e-13,
              "Mixture y velocity mismatch.");
  requireNear(equation.pressure(state), 100000.0, 1.0e-9,
              "Mixture pressure mismatch.");
  requireNear(equation.temperature(state),
              100000.0 / air.dot(gasConstants), 1.0e-12,
              "Mixture temperature mismatch.");
  require(equation.isAdmissible(state, 1.0e-12, 1.0e-8),
          "Published air state must be admissible.");

  const dgsem::MulticomponentEulerRanochaFlux2D volumeFlux;
  const Eigen::VectorXd physicalFluxX = equation.fluxX(state);
  const Eigen::VectorXd physicalFluxY = equation.fluxY(state);
  const Eigen::VectorXd consistentFluxX =
      volumeFlux.fluxX(equation, state, state);
  const Eigen::VectorXd consistentFluxY =
      volumeFlux.fluxY(equation, state, state);
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    requireNear(consistentFluxX(variable), physicalFluxX(variable), 1.0e-8,
                "Multicomponent Ranocha x flux must be consistent.");
    requireNear(consistentFluxY(variable), physicalFluxY(variable), 1.0e-8,
                "Multicomponent Ranocha y flux must be consistent.");
  }

  Eigen::Vector2d helium;
  helium << 1.0e-10, 0.2347 - 1.0e-10;
  const Eigen::VectorXd heliumState = equation.primitiveToConservative(
      4.0, -2.0, 100000.0, helium);
  const Eigen::VectorXd leftRight =
      volumeFlux.fluxX(equation, state, heliumState);
  const Eigen::VectorXd rightLeft =
      volumeFlux.fluxX(equation, heliumState, state);
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    requireNear(leftRight(variable), rightLeft(variable), 1.0e-9,
                "Multicomponent Ranocha flux must be symmetric.");
  }

  // Positive face nodes can interpolate a negative trace on a fine mortar.
  // The multicomponent projection must repair all species with one theta.
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  Eigen::MatrixXd coarseFace(reference.numFaceNodes(), equation.numVars());
  for (int node = 0; node < reference.numFaceNodes(); ++node) {
    Eigen::Vector2d partial;
    partial << (node == 2 ? 1.0 : 0.01), 0.02;
    coarseFace.row(node) =
        equation.primitiveToConservative(0.0, 0.0, 1.0, partial)
            .transpose();
  }
  const Eigen::MatrixXd raw = transfer.forwardLower() * coarseFace;
  require(raw.col(equation.partialDensityIndex(0)).minCoeff() < 0.0,
          "Mortar fixture must contain a negative partial density.");
  Eigen::Vector2d meanPartial;
  meanPartial << 0.5, 0.02;
  const Eigen::VectorXd mean = equation.primitiveToConservative(
      0.0, 0.0, 1.0, meanPartial);
  dgsem::EulerMortarDiagnosticContext2D context;
  context.coarseCell = dgsem::CellId2D(0, 0, 0);
  context.coarseFace = 1;
  context.mortarHalf = 0;
  const dgsem::EulerMortarProjectionResult2D limited =
      dgsem::projectAdmissibleMulticomponentEulerMortarState2D(
          equation, transfer.forwardLower(), coarseFace, mean, context,
          1.0e-12, 1.0e-12);
  require(limited.limited && limited.theta < 1.0,
          "Negative multicomponent mortar trace must activate limiting.");
  for (int node = 0; node < limited.stateOnMortar.rows(); ++node) {
    require(equation.isAdmissible(
                limited.stateOnMortar.row(node).transpose(),
                1.0e-12, 1.0e-12),
            "Limited mortar trace must satisfy species and pressure floors.");
  }

  return 0;
}
