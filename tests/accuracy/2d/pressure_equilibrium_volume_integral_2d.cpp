#include "tests/common/test_utils_2d.hpp"

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/operators/2d/pressure_equilibrium_volume_integral_2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using Equation =
    dgsem::PressureEquilibriumMulticomponentEulerEquation2D;

double maxAbs(const dgsem::Field2D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

dgsem::Field2D makeConstantState(const Equation& equation,
                                 const dgsem::Mesh2D& mesh) {
  Eigen::Vector2d partialDensities;
  partialDensities << 1.1, 0.0;
  const Eigen::VectorXd value = equation.primitiveToConservative(
      0.31, -0.17, 1.2, partialDensities);
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    state.var(variable).setConstant(value(variable));
  }
  return state;
}

dgsem::Field2D makePressureEquilibriumState(
    const Equation& equation, const dgsem::Mesh2D& mesh,
    bool sharpPureContact) {
  constexpr double velocityX = 0.37;
  constexpr double velocityY = -0.19;
  constexpr double pressure = 1.3;
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      Eigen::Vector2d partialDensities;
      double theta = 0.0;
      if (sharpPureContact) {
        if (x < 0.47) {
          partialDensities << 1.0, 0.0;
          theta = 2.5;
        } else {
          partialDensities << 0.0, 0.2;
          theta = 1.5;
        }
      } else {
        const double wave =
            std::sin(1.7 * x - 0.4 * y) *
            std::cos(0.3 * x + 1.1 * y);
        partialDensities << 0.9 + 0.08 * wave,
            0.16 - 0.03 * wave;
        theta = 1.9 + 0.12 * std::cos(0.6 * x - 0.8 * y);
      }
      const Eigen::VectorXd value =
          equation.primitiveToConservativeWithTheta(
              velocityX, velocityY, pressure, partialDensities, theta);
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        state.var(variable)(node, element) = value(variable);
      }
    }
  }
  return state;
}

void requirePressureEquilibriumRhs(
    const Equation& equation, const dgsem::Field2D& rhs,
    double tolerance) {
  constexpr double velocityX = 0.37;
  constexpr double velocityY = -0.19;
  constexpr double pressure = 1.3;
  const Eigen::MatrixXd densityRhs =
      rhs.var(equation.partialDensityIndex(0)) +
      rhs.var(equation.partialDensityIndex(1));
  const Eigen::MatrixXd momentumXResidual =
      rhs.var(Equation::kMomentumXIndex) - velocityX * densityRhs;
  const Eigen::MatrixXd momentumYResidual =
      rhs.var(Equation::kMomentumYIndex) - velocityY * densityRhs;
  const Eigen::MatrixXd energyResidual =
      rhs.var(Equation::kEnergyIndex) -
      pressure * rhs.var(equation.thetaIndex()) -
      0.5 * (velocityX * velocityX + velocityY * velocityY) * densityRhs;
  dgsem::test::require(
      momentumXResidual.cwiseAbs().maxCoeff() < tolerance,
      "Split volume RHS must preserve constant x velocity.");
  dgsem::test::require(
      momentumYResidual.cwiseAbs().maxCoeff() < tolerance,
      "Split volume RHS must preserve constant y velocity.");
  dgsem::test::require(
      energyResidual.cwiseAbs().maxCoeff() < tolerance,
      "Split volume RHS must preserve constant pressure.");
}

dgsem::Field2D makeSmoothTransportState(
    const Equation& equation, const dgsem::Mesh2D& mesh) {
  constexpr double pi = 3.14159265358979323846;
  constexpr double velocityX = 0.37;
  constexpr double velocityY = -0.19;
  constexpr double pressure = 1.3;
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double wave = std::sin(2.0 * pi * x) *
                          std::cos(2.0 * pi * y);
      Eigen::Vector2d partialDensities;
      partialDensities << 0.9 + 0.04 * wave,
          0.16 - 0.015 * wave;
      const double theta = 1.9 + 0.12 * wave;
      const Eigen::VectorXd value =
          equation.primitiveToConservativeWithTheta(
              velocityX, velocityY, pressure, partialDensities, theta);
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        state.var(variable)(node, element) = value(variable);
      }
    }
  }
  return state;
}

double thetaTransportError(
    const Equation& equation,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::Mesh2D& mesh,
    const dgsem::PressureEquilibriumVolumeIntegral2D& volume) {
  constexpr double pi = 3.14159265358979323846;
  constexpr double velocityX = 0.37;
  constexpr double velocityY = -0.19;
  const dgsem::Field2D state = makeSmoothTransportState(equation, mesh);
  const dgsem::Field2D rhs =
      volume.computeVolumeRHS(reference, mesh, equation, state);
  double error = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double thetaX =
          0.24 * pi * std::cos(2.0 * pi * x) *
          std::cos(2.0 * pi * y);
      const double thetaY =
          -0.24 * pi * std::sin(2.0 * pi * x) *
          std::sin(2.0 * pi * y);
      const double exact = -velocityX * thetaX - velocityY * thetaY;
      error = std::max(
          error,
          std::abs(rhs.var(equation.thetaIndex())(node, element) - exact));
    }
  }
  return error;
}

}  // namespace

int main() {
  using dgsem::test::require;

  Eigen::Vector2d gammas;
  gammas << 1.4, 5.0 / 3.0;
  Eigen::Vector2d gasConstants;
  gasConstants << 287.0, 2077.0;
  const Equation equation(gammas, gasConstants);
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D mesh(
      0.0, 1.0, -0.2, 0.8, 3, 2, reference);

  auto standardConservative =
      std::make_shared<dgsem::StandardVolumeIntegral2D>();
  const dgsem::PressureEquilibriumVolumeIntegral2D standard(
      standardConservative);
  require(standard.thetaVolumeForm() ==
              dgsem::PressureEquilibriumThetaVolumeForm2D::
                  kStandardAdvective,
          "Default pressure-equilibrium volume form must remain standard.");

  auto splitConservative =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<
              dgsem::PressureEquilibriumSplitVolumeFlux2D>());
  const dgsem::PressureEquilibriumVolumeIntegral2D split(
      splitConservative,
      dgsem::PressureEquilibriumThetaVolumeForm2D::
          kFluxDifferencingSplit);

  const dgsem::Field2D constant = makeConstantState(equation, mesh);
  require(maxAbs(standard.computeVolumeRHS(
                     reference, mesh, equation, constant)) < 1.0e-12,
          "Standard pressure-equilibrium volume form must preserve a "
          "constant state.");
  require(maxAbs(split.computeVolumeRHS(
                     reference, mesh, equation, constant)) < 1.0e-12,
          "Split pressure-equilibrium volume form must preserve a constant "
          "state.");

  const dgsem::Field2D smooth =
      makePressureEquilibriumState(equation, mesh, false);
  const dgsem::Field2D smoothRhs =
      split.computeVolumeRHS(reference, mesh, equation, smooth);
  requirePressureEquilibriumRhs(equation, smoothRhs, 2.0e-12);
  const dgsem::Field2D smoothStandardRhs =
      standard.computeVolumeRHS(reference, mesh, equation, smooth);
  require(maxAbs(smoothRhs - smoothStandardRhs) < 3.0e-12,
          "Standard and split forms must agree for constant-pressure, "
          "constant-velocity advection on affine elements.");

  const dgsem::Field2D sharp =
      makePressureEquilibriumState(equation, mesh, true);
  const dgsem::Field2D sharpRhs =
      split.computeVolumeRHS(reference, mesh, equation, sharp);
  requirePressureEquilibriumRhs(equation, sharpRhs, 2.0e-12);
  const dgsem::Field2D sharpStandardRhs =
      standard.computeVolumeRHS(reference, mesh, equation, sharp);
  require(maxAbs(sharpRhs - sharpStandardRhs) < 3.0e-12,
          "Split form must retain the standard material-contact balance.");
  require(std::isfinite(maxAbs(sharpRhs)),
          "Split volume form must remain finite for an exact pure-material "
          "contact.");

  std::array<double, 3> transportErrors{};
  for (int refinement = 0; refinement < 3; ++refinement) {
    const int cells = 2 << refinement;
    const dgsem::CartesianQuadMesh2D convergenceMesh(
        0.0, 1.0, 0.0, 1.0, cells, cells, reference);
    transportErrors[refinement] = thetaTransportError(
        equation, reference, convergenceMesh, split);
  }
  const double finalRate =
      std::log2(transportErrors[1] / transportErrors[2]);
  // This is the pointwise error of the local degree-p derivative itself.
  // Boundary LGL nodes converge at order p; a p+1 solution-convergence claim
  // requires the surface term and time integration and belongs in an end-to-
  // end periodic transport test.
  if (!(finalRate > 2.6)) {
    throw std::runtime_error(
        "Degree-three split theta volume derivative must retain third-order "
        "pointwise convergence; errors=" +
        std::to_string(transportErrors[0]) + "," +
        std::to_string(transportErrors[1]) + "," +
        std::to_string(transportErrors[2]) + ", rate=" +
        std::to_string(finalRate) + ".");
  }

  return 0;
}
