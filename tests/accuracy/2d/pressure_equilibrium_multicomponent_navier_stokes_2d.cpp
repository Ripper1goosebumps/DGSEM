#include "tests/common/test_utils_2d.hpp"

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/equations/2d/multicomponent_transport_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_navier_stokes_2d.hpp"
#include "dgsem/operators/2d/br1_parabolic_operator_2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;
  using Euler =
      dgsem::PressureEquilibriumMulticomponentEulerEquation2D;
  using Diffusion =
      dgsem::PressureEquilibriumMulticomponentNavierStokesDiffusion2D;

  Eigen::Vector2d gammas;
  gammas << 1.4, 5.0 / 3.0;
  Eigen::Vector2d gasConstants;
  gasConstants << 287.0, 2077.0;
  const Euler equation(gammas, gasConstants);
  constexpr double kMu = 0.2;
  constexpr double kPr = 0.72;
  auto transport =
      std::make_shared<dgsem::ConstantMuPrNoSpeciesDiffusion2D>(
          2, kMu, kPr);
  const Diffusion diffusion(equation, transport);

  require(diffusion.numVars() == 6 && diffusion.numGradientVars() == 4,
          "Air/helium stage-one NS must use six state and four gradient "
          "variables.");
  require(!diffusion.transport().includesSpeciesDiffusion(),
          "Stage-one transport must disable species diffusion.");
  diffusion.validateForEquation(equation);

  Eigen::Vector2d pureAir;
  pureAir << 1.29, 0.0;
  const Eigen::VectorXd air = equation.primitiveToConservative(
      12.0, -4.0, 100000.0, pureAir);
  const Eigen::VectorXd airVariables = diffusion.gradientVariables(air);
  requireNear(airVariables(Diffusion::kVelocityXGradientIndex), 12.0,
              1.0e-14, "Air gradient-variable velocity-x mismatch.");
  requireNear(airVariables(Diffusion::kVelocityYGradientIndex), -4.0,
              1.0e-14, "Air gradient-variable velocity-y mismatch.");
  requireNear(airVariables(
                  diffusion.independentMassFractionGradientIndex(1)),
              0.0, 0.0,
              "Pure air must retain exact zero helium mass fraction.");

  const double airTemperature = equation.temperature(air);
  const double heliumDensity =
      100000.0 / (gasConstants(1) * airTemperature);
  Eigen::Vector2d pureHelium;
  pureHelium << 0.0, heliumDensity;
  const Eigen::VectorXd helium = equation.primitiveToConservative(
      12.0, -4.0, 100000.0, pureHelium);
  const Eigen::VectorXd heliumVariables =
      diffusion.gradientVariables(helium);
  requireNear(heliumVariables(
                  diffusion.independentMassFractionGradientIndex(1)),
              1.0, 0.0,
              "Pure helium must retain exact unit helium mass fraction.");
  requireNear(heliumVariables(Diffusion::kTemperatureGradientIndex),
              airTemperature, 1.0e-12,
              "Pure-air and pure-helium temperatures must agree.");

  Eigen::Vector2d mixedPartialDensities;
  mixedPartialDensities << 0.75, 0.25;
  const Eigen::VectorXd mixed = equation.primitiveToConservative(
      2.0, -1.0, 120000.0, mixedPartialDensities);
  const Eigen::VectorXd variables = diffusion.gradientVariables(mixed);
  requireNear(variables(
                  diffusion.independentMassFractionGradientIndex(1)),
              0.25, 1.0e-14,
              "Mixed-state helium mass fraction mismatch.");

  Eigen::Vector4d gradientX;
  gradientX << 0.3, -0.4, 5.0, 0.1;
  Eigen::Vector4d gradientY;
  gradientY << 0.6, -0.2, -3.0, -0.2;
  const Eigen::VectorXd fluxX =
      diffusion.viscousFluxX(variables, gradientX, gradientY);
  const Eigen::VectorXd fluxY =
      diffusion.viscousFluxY(variables, gradientX, gradientY);

  const double tau11 = kMu * (4.0 * 0.3 - 2.0 * (-0.2)) / 3.0;
  const double tau12 = kMu * (0.6 - 0.4);
  const double tau22 = kMu * (4.0 * (-0.2) - 2.0 * 0.3) / 3.0;
  const Eigen::Vector2d fractions(0.75, 0.25);
  const double cpMixture =
      fractions.dot(equation.heatCapacitiesCp());
  const double kappa = kMu * cpMixture / kPr;
  requireNear(diffusion.dynamicViscosity(variables), kMu, 1.0e-14,
              "Stage-one dynamic viscosity mismatch.");
  requireNear(diffusion.thermalConductivity(variables), kappa, 1.0e-10,
              "Stage-one thermal conductivity mismatch.");
  requireNear(fluxX(Euler::kMomentumXIndex), tau11, 1.0e-14,
              "Stage-one tau_xx mismatch.");
  requireNear(fluxX(Euler::kMomentumYIndex), tau12, 1.0e-14,
              "Stage-one tau_xy mismatch in x flux.");
  requireNear(fluxY(Euler::kMomentumXIndex), tau12, 1.0e-14,
              "Stage-one tau_xy mismatch in y flux.");
  requireNear(fluxY(Euler::kMomentumYIndex), tau22, 1.0e-14,
              "Stage-one tau_yy mismatch.");
  requireNear(fluxX(Euler::kEnergyIndex),
              2.0 * tau11 - tau12 + kappa * 5.0, 1.0e-9,
              "Stage-one x energy diffusion mismatch.");
  requireNear(fluxY(Euler::kEnergyIndex),
              2.0 * tau12 - tau22 - kappa * 3.0, 1.0e-9,
              "Stage-one y energy diffusion mismatch.");

  for (int component = 0; component < equation.numComponents(); ++component) {
    require(fluxX(equation.partialDensityIndex(component)) == 0.0 &&
                fluxY(equation.partialDensityIndex(component)) == 0.0,
            "Stage-one partial-density viscous flux must be exactly zero.");
  }
  require(fluxX(equation.thetaIndex()) == 0.0 &&
              fluxY(equation.thetaIndex()) == 0.0,
          "Stage-one theta viscous flux must be exactly zero.");

  const Eigen::Vector2d normal(0.6, 0.8);
  const Eigen::VectorXd normalFlux = diffusion.normalViscousFlux(
      variables, gradientX, gradientY, normal);
  require((normalFlux - (0.6 * fluxX + 0.8 * fluxY))
              .cwiseAbs()
              .maxCoeff() < 1.0e-10,
          "Stage-one normal viscous flux mismatch.");

  const Eigen::Vector4d zeroGradient = Eigen::Vector4d::Zero();
  require(diffusion.viscousFluxX(variables, zeroGradient, zeroGradient)
                  .cwiseAbs()
                  .maxCoeff() == 0.0 &&
              diffusion.viscousFluxY(variables, zeroGradient, zeroGradient)
                  .cwiseAbs()
                  .maxCoeff() == 0.0,
          "A constant state must have exactly zero viscous flux.");

  const double expectedDiffusivity =
      std::max(4.0 * kMu / (3.0 * equation.density(mixed)),
               kMu / (equation.density(mixed) * kPr));
  requireNear(diffusion.maxDiffusivity(mixed), expectedDiffusivity,
              1.0e-14, "Stage-one maximum diffusivity mismatch.");

  const dgsem::FreeSlipAdiabaticWallNavierStokesBoundary2D slipWall;
  dgsem::ParabolicFaceGeometry2D face;
  face.outwardNormal = Eigen::Vector2d::UnitY();
  const Eigen::VectorXd slipVariables = slipWall.boundaryGradientVariables(
      diffusion, face, variables, 0.0);
  requireNear(slipVariables(Diffusion::kVelocityXGradientIndex), 2.0,
              1.0e-14, "Free-slip wall must preserve tangential velocity.");
  requireNear(slipVariables(Diffusion::kVelocityYGradientIndex), 0.0,
              1.0e-14, "Free-slip wall must remove normal velocity.");
  require(slipWall
              .normalViscousFlux(diffusion, face, variables, gradientX,
                                 gradientY, 0.0)
              .cwiseAbs()
              .maxCoeff() == 0.0,
          "Free-slip adiabatic wall must impose zero normal viscous flux.");

  bool mismatchRejected = false;
  try {
    Eigen::Vector2d otherGasConstants = gasConstants;
    otherGasConstants(1) *= 1.01;
    const Euler incompatible(gammas, otherGasConstants);
    diffusion.validateForEquation(incompatible);
  } catch (const std::invalid_argument&) {
    mismatchRejected = true;
  }
  require(mismatchRejected,
          "Pressure-equilibrium NS must reject incompatible thermodynamics.");

  const std::array<dgsem::ChapmanEnskogSpeciesTransportData2D, 2>
      molecularData{{
          {28.97, 78.6, 3.711, 0.71},
          {4.002602, 10.2, 2.551, 2.0 / 3.0},
      }};
  auto molecularTransport =
      std::make_shared<dgsem::BinaryChapmanEnskogTransport2D>(
          molecularData);
  const Diffusion molecularDiffusion(equation, molecularTransport);
  require(molecularDiffusion.numGradientVars() == 5 &&
              molecularDiffusion.pressureGradientIndex() == 4,
          "Stage-two binary transport must append pressure to the four "
          "physical BR1 gradient variables.");
  require(molecularDiffusion.transport().includesSpeciesDiffusion() &&
              molecularDiffusion.transport().requiresPressure(),
          "Stage-two transport must enable pressure-dependent species "
          "diffusion.");

  constexpr double kReferenceTemperature = 300.0;
  constexpr double kReferencePressure = 101325.0;
  const Eigen::Vector2d pureViscosities =
      molecularTransport->pureSpeciesViscosities(kReferenceTemperature);
  requireNear(pureViscosities(0), 1.8451815226874545e-5, 1.0e-16,
              "Chapman-Enskog air viscosity regression mismatch.");
  requireNear(pureViscosities(1), 2.02365096358718e-5, 1.0e-16,
              "Chapman-Enskog helium viscosity regression mismatch.");
  const double binaryDiffusivity = molecularTransport->binaryDiffusivity(
      kReferenceTemperature, kReferencePressure);
  requireNear(binaryDiffusivity, 7.140510865603165e-5, 1.0e-15,
              "Chapman-Enskog air-helium diffusivity regression mismatch.");
  requireNear(molecularTransport->binaryDiffusivity(
                  kReferenceTemperature, 2.0 * kReferencePressure),
              0.5 * binaryDiffusivity, 1.0e-15,
              "Binary diffusivity must scale inversely with pressure.");

  const Eigen::Vector2d molecularFractions(0.75, 0.25);
  const double molecularDensity =
      kReferencePressure /
      (kReferenceTemperature * molecularFractions.dot(gasConstants));
  const Eigen::Vector2d molecularPartialDensities =
      molecularDensity * molecularFractions;
  const Eigen::VectorXd molecularState = equation.primitiveToConservative(
      2.0, -1.0, kReferencePressure, molecularPartialDensities);
  const Eigen::VectorXd molecularVariables =
      molecularDiffusion.gradientVariables(molecularState);
  requireNear(molecularVariables(Diffusion::kTemperatureGradientIndex),
              kReferenceTemperature, 1.0e-12,
              "Stage-two gradient-variable temperature mismatch.");
  requireNear(
      molecularVariables(molecularDiffusion.pressureGradientIndex()),
      kReferencePressure, 1.0e-10,
      "Stage-two constitutive pressure mismatch.");

  Eigen::VectorXd molecularGradientX(5);
  molecularGradientX << 0.3, -0.4, 5.0, 0.1, 1234.0;
  Eigen::VectorXd molecularGradientY(5);
  molecularGradientY << 0.6, -0.2, -3.0, -0.2, -4321.0;
  const Eigen::VectorXd molecularFluxX = molecularDiffusion.viscousFluxX(
      molecularVariables, molecularGradientX, molecularGradientY);
  const Eigen::VectorXd molecularFluxY = molecularDiffusion.viscousFluxY(
      molecularVariables, molecularGradientX, molecularGradientY);
  const int airIndex = equation.partialDensityIndex(0);
  const int heliumIndex = equation.partialDensityIndex(1);
  const double expectedHeliumFluxX =
      molecularDensity * binaryDiffusivity * 0.1;
  const double expectedHeliumFluxY =
      molecularDensity * binaryDiffusivity * (-0.2);
  requireNear(molecularFluxX(heliumIndex), expectedHeliumFluxX, 1.0e-15,
              "Stage-two helium x diffusion flux mismatch.");
  requireNear(molecularFluxY(heliumIndex), expectedHeliumFluxY, 1.0e-15,
              "Stage-two helium y diffusion flux mismatch.");
  requireNear(molecularFluxX(airIndex), -expectedHeliumFluxX, 1.0e-15,
              "Stage-two air x diffusion flux mismatch.");
  requireNear(molecularFluxY(airIndex), -expectedHeliumFluxY, 1.0e-15,
              "Stage-two air y diffusion flux mismatch.");
  require(molecularFluxX(airIndex) + molecularFluxX(heliumIndex) == 0.0 &&
              molecularFluxY(airIndex) + molecularFluxY(heliumIndex) == 0.0,
          "Binary species diffusion must have exactly zero total-mass "
          "flux.");

  const Eigen::VectorXd stageTwoProperties =
      molecularDiffusion.speciesDiffusivities(molecularVariables);
  requireNear(stageTwoProperties(0), binaryDiffusivity, 1.0e-15,
              "Stage-two air diffusivity mismatch.");
  requireNear(stageTwoProperties(1), binaryDiffusivity, 1.0e-15,
              "Stage-two helium diffusivity mismatch.");
  const double stageTwoMu =
      molecularDiffusion.dynamicViscosity(molecularVariables);
  const double stageTwoKappa =
      molecularDiffusion.thermalConductivity(molecularVariables);
  const double stageTwoTau11 =
      stageTwoMu * (4.0 * 0.3 - 2.0 * (-0.2)) / 3.0;
  const double stageTwoTau12 = stageTwoMu * (0.6 - 0.4);
  const double enthalpyDifference =
      kReferenceTemperature *
      (equation.heatCapacitiesCp()(1) -
       equation.heatCapacitiesCp()(0));
  requireNear(
      molecularFluxX(Euler::kEnergyIndex),
      2.0 * stageTwoTau11 - stageTwoTau12 + stageTwoKappa * 5.0 +
          enthalpyDifference * expectedHeliumFluxX,
      1.0e-9, "Stage-two x diffusive enthalpy flux mismatch.");
  require(molecularFluxX(equation.thetaIndex()) == 0.0 &&
              molecularFluxY(equation.thetaIndex()) == 0.0,
          "Stage-two theta viscous flux must remain exactly zero.");

  Eigen::VectorXd changedPressureGradientX = molecularGradientX;
  Eigen::VectorXd changedPressureGradientY = molecularGradientY;
  changedPressureGradientX(molecularDiffusion.pressureGradientIndex()) =
      -9.0e8;
  changedPressureGradientY(molecularDiffusion.pressureGradientIndex()) =
      7.0e8;
  require((molecularDiffusion.viscousFluxX(
               molecularVariables, changedPressureGradientX,
               changedPressureGradientY) -
           molecularFluxX)
              .cwiseAbs()
              .maxCoeff() == 0.0,
          "Pressure is a constitutive value; grad(p) must not enter the "
          "stage-two viscous flux.");

  const double molecularCp =
      molecularFractions.dot(equation.heatCapacitiesCp());
  const double expectedStageTwoDiffusivity = std::max(
      {4.0 * stageTwoMu / (3.0 * molecularDensity),
       stageTwoKappa / (molecularDensity * molecularCp),
       binaryDiffusivity});
  requireNear(molecularDiffusion.maxDiffusivity(molecularState),
              expectedStageTwoDiffusivity, 1.0e-14,
              "Stage-two maximum diffusivity must include species D.");

  std::vector<double> heliumRhsErrors;
  std::vector<double> enthalpyRhsErrors;
  constexpr double kPi = 3.141592653589793238462643383279502884;
  constexpr double kSmoothPressure = 100000.0;
  constexpr double kSmoothTemperature = 300.0;
  for (int elementsPerDirection : {4, 8, 16}) {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, elementsPerDirection,
        elementsPerDirection, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto smoothTransport =
        std::make_shared<dgsem::BinaryChapmanEnskogTransport2D>(
            molecularData);
    auto smoothDiffusion = std::make_shared<Diffusion>(
        equation, smoothTransport);
    const dgsem::BR1ParabolicOperator2D parabolic(
        reference, mesh, smoothDiffusion);
    dgsem::Field2D smoothState(
        equation.numVars(), reference.numNodes(), mesh->numElements());
    for (int element = 0; element < mesh->numElements(); ++element) {
      for (int node = 0; node < reference.numNodes(); ++node) {
        const double x = mesh->x()(node, element);
        const double y = mesh->y()(node, element);
        const double heliumFraction =
            0.5 + 0.1 * std::sin(2.0 * kPi * x) *
                      std::sin(2.0 * kPi * y);
        const Eigen::Vector2d fractions(1.0 - heliumFraction,
                                        heliumFraction);
        const double density =
            kSmoothPressure /
            (kSmoothTemperature * fractions.dot(gasConstants));
        const Eigen::Vector2d partialDensities = density * fractions;
        const Eigen::VectorXd conservative =
            equation.primitiveToConservative(
                0.0, 0.0, kSmoothPressure, partialDensities);
        for (int variable = 0; variable < equation.numVars(); ++variable) {
          smoothState.var(variable)(node, element) =
              conservative(variable);
        }
      }
    }
    const dgsem::Field2D rhs = parabolic.computeParabolicRHS(smoothState);
    const double smoothBinaryDiffusivity =
        smoothTransport->binaryDiffusivity(
            kSmoothTemperature, kSmoothPressure);
    const double enthalpyDifferenceSmooth =
        kSmoothTemperature *
        (equation.heatCapacitiesCp()(1) -
         equation.heatCapacitiesCp()(0));
    double heliumErrorSquared = 0.0;
    double enthalpyErrorSquared = 0.0;
    double totalMeasure = 0.0;
    for (int element = 0; element < mesh->numElements(); ++element) {
      for (int node = 0; node < reference.numNodes(); ++node) {
        const double x = mesh->x()(node, element);
        const double y = mesh->y()(node, element);
        const double sineX = std::sin(2.0 * kPi * x);
        const double sineY = std::sin(2.0 * kPi * y);
        const double cosineX = std::cos(2.0 * kPi * x);
        const double cosineY = std::cos(2.0 * kPi * y);
        const double heliumFraction = 0.5 + 0.1 * sineX * sineY;
        const double heliumFractionX =
            0.2 * kPi * cosineX * sineY;
        const double heliumFractionY =
            0.2 * kPi * sineX * cosineY;
        const double heliumFractionLaplacian =
            -0.8 * kPi * kPi * sineX * sineY;
        const double mixtureGasConstant =
            gasConstants(0) +
            (gasConstants(1) - gasConstants(0)) * heliumFraction;
        const double gasConstantDifference =
            gasConstants(1) - gasConstants(0);
        const double coefficient =
            kSmoothPressure * smoothBinaryDiffusivity /
            kSmoothTemperature;
        const double exactHeliumRhs = coefficient *
            (heliumFractionLaplacian / mixtureGasConstant -
             gasConstantDifference *
                 (heliumFractionX * heliumFractionX +
                  heliumFractionY * heliumFractionY) /
                 (mixtureGasConstant * mixtureGasConstant));
        const double weight =
            reference.weights()(node) * mesh->jacobians()(node, element);
        const double heliumError =
            rhs.var(heliumIndex)(node, element) - exactHeliumRhs;
        const double enthalpyError =
            rhs.var(Euler::kEnergyIndex)(node, element) -
            enthalpyDifferenceSmooth * exactHeliumRhs;
        heliumErrorSquared += weight * heliumError * heliumError;
        enthalpyErrorSquared += weight * enthalpyError * enthalpyError;
        totalMeasure += weight;
        requireNear(rhs.var(airIndex)(node, element) +
                        rhs.var(heliumIndex)(node, element),
                    0.0, 2.0e-11,
                    "Smooth binary BR1 RHS must conserve total mass.");
        require(rhs.var(equation.thetaIndex())(node, element) == 0.0,
                "Smooth binary BR1 theta RHS must be exactly zero.");
      }
    }
    heliumRhsErrors.push_back(
        std::sqrt(heliumErrorSquared / totalMeasure));
    enthalpyRhsErrors.push_back(
        std::sqrt(enthalpyErrorSquared / totalMeasure));
  }
  require(heliumRhsErrors[1] < heliumRhsErrors[0] &&
              heliumRhsErrors[2] < heliumRhsErrors[1],
          "Stage-two BR1 species-diffusion error must decrease under "
          "uniform refinement.");
  require(enthalpyRhsErrors[1] < enthalpyRhsErrors[0] &&
              enthalpyRhsErrors[2] < enthalpyRhsErrors[1],
          "Stage-two BR1 diffusive-enthalpy error must decrease under "
          "uniform refinement.");
  const double heliumOrder =
      std::log(heliumRhsErrors[1] / heliumRhsErrors[2]) /
      std::log(2.0);
  const double enthalpyOrder =
      std::log(enthalpyRhsErrors[1] / enthalpyRhsErrors[2]) /
      std::log(2.0);
  require(heliumOrder > 2.5 && enthalpyOrder > 2.5,
          "Stage-two periodic BR1 smooth RHS convergence order is too "
          "small.");

  return 0;
}
