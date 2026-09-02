#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_navier_stokes_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

bool vectorsNearlyEqual(const Eigen::VectorXd& left,
                        const Eigen::VectorXd& right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (int index = 0; index < left.size(); ++index) {
    const double scale =
        std::max({1.0, std::abs(left(index)), std::abs(right(index))});
    if (std::abs(left(index) - right(index)) >
        32.0 * std::numeric_limits<double>::epsilon() * scale) {
      return false;
    }
  }
  return true;
}

}  // namespace

PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    PressureEquilibriumMulticomponentNavierStokesDiffusion2D(
        PressureEquilibriumMulticomponentEulerEquation2D eulerEquation,
        std::shared_ptr<MulticomponentTransportClosure2D> transport)
    : eulerEquation_(std::move(eulerEquation)),
      transport_(std::move(transport)) {
  if (!transport_) {
    throw std::invalid_argument(
        "Pressure-equilibrium Navier-Stokes requires a transport closure.");
  }
  if (transport_->numComponents() != eulerEquation_.numComponents()) {
    throw std::invalid_argument(
        "Pressure-equilibrium Navier-Stokes transport component mismatch.");
  }
}

int PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    independentMassFractionGradientIndex(int component) const {
  if (component <= 0 || component >= eulerEquation_.numComponents()) {
    throw std::out_of_range(
        "Independent mass-fraction component must be in [1,N-1].");
  }
  return kFirstIndependentMassFractionGradientIndex + component - 1;
}

int PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    pressureGradientIndex() const noexcept {
  if (!transport_->requiresPressure()) {
    return -1;
  }
  return kFirstIndependentMassFractionGradientIndex +
         eulerEquation_.numComponents() - 1;
}

Eigen::VectorXd
PressureEquilibriumMulticomponentNavierStokesDiffusion2D::massFractions(
    const Eigen::VectorXd& conservativeState) const {
  return eulerEquation_.partialDensities(conservativeState) /
         eulerEquation_.density(conservativeState);
}

void PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    validateGradientVector(const Eigen::VectorXd& values,
                           const char* context) const {
  if (values.size() != numGradientVars() || !values.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": gradient-vector mismatch.");
  }
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    massFractionsFromGradientVariables(
        const Eigen::VectorXd& gradientVariableValues) const {
  validateGradientVector(gradientVariableValues,
                         "massFractionsFromGradientVariables");
  Eigen::VectorXd result =
      Eigen::VectorXd::Zero(eulerEquation_.numComponents());
  double independentSum = 0.0;
  for (int component = 1; component < eulerEquation_.numComponents();
       ++component) {
    const double value = gradientVariableValues(
        independentMassFractionGradientIndex(component));
    result(component) = value;
    independentSum += value;
  }
  result(0) = 1.0 - independentSum;
  return result;
}

double PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    mixtureHeatCapacityCp(const Eigen::VectorXd& massFractionValues) const {
  if (massFractionValues.size() != eulerEquation_.numComponents()) {
    throw std::invalid_argument(
        "mixtureHeatCapacityCp mass-fraction size mismatch.");
  }
  return massFractionValues.dot(eulerEquation_.heatCapacitiesCp());
}

MulticomponentTransportProperties2D
PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    transportProperties(const Eigen::VectorXd& gradientVariableValues) const {
  validateGradientVector(gradientVariableValues, "transportProperties");
  const Eigen::VectorXd fractions =
      massFractionsFromGradientVariables(gradientVariableValues);
  const double pressure = transport_->requiresPressure()
                              ? gradientVariableValues(
                                    pressureGradientIndex())
                              : 1.0;
  return transport_->evaluate(
      gradientVariableValues(kTemperatureGradientIndex), pressure, fractions,
      eulerEquation_.heatCapacitiesCp());
}

double PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    dynamicViscosity(const Eigen::VectorXd& gradientVariableValues) const {
  return transportProperties(gradientVariableValues).dynamicViscosity;
}

double PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    thermalConductivity(const Eigen::VectorXd& gradientVariableValues) const {
  return transportProperties(gradientVariableValues).thermalConductivity;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    speciesDiffusivities(
        const Eigen::VectorXd& gradientVariableValues) const {
  return transportProperties(gradientVariableValues).speciesDiffusivities;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    gradientVariables(const Eigen::VectorXd& conservativeState) const {
  Eigen::VectorXd variables = Eigen::VectorXd::Zero(numGradientVars());
  variables(kVelocityXGradientIndex) =
      eulerEquation_.velocityX(conservativeState);
  variables(kVelocityYGradientIndex) =
      eulerEquation_.velocityY(conservativeState);
  variables(kTemperatureGradientIndex) =
      eulerEquation_.temperature(conservativeState);
  const Eigen::VectorXd fractions = massFractions(conservativeState);
  for (int component = 1; component < eulerEquation_.numComponents();
       ++component) {
    variables(independentMassFractionGradientIndex(component)) =
        fractions(component);
  }
  if (transport_->requiresPressure()) {
    variables(pressureGradientIndex()) =
        eulerEquation_.pressure(conservativeState);
  }
  return variables;
}

double PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    densityFromGradientVariables(
        const Eigen::VectorXd& gradientVariableValues) const {
  validateGradientVector(gradientVariableValues,
                         "densityFromGradientVariables");
  if (!transport_->requiresPressure()) {
    throw std::logic_error(
        "Density reconstruction requires a pressure-dependent transport "
        "closure.");
  }
  const Eigen::VectorXd fractions =
      massFractionsFromGradientVariables(gradientVariableValues);
  const double mixtureGasConstant =
      fractions.dot(eulerEquation_.gasConstants());
  const double temperature =
      gradientVariableValues(kTemperatureGradientIndex);
  const double pressure = gradientVariableValues(pressureGradientIndex());
  const double density = pressure / (mixtureGasConstant * temperature);
  if (!std::isfinite(density) || !(density > 0.0)) {
    throw std::runtime_error(
        "Pressure-equilibrium Navier-Stokes produced invalid mixture "
        "density from p/(R_mix*T).");
  }
  return density;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    massFractionGradient(
        const Eigen::VectorXd& gradientVariablesGradient) const {
  validateGradientVector(gradientVariablesGradient,
                         "massFractionGradient");
  Eigen::VectorXd result =
      Eigen::VectorXd::Zero(eulerEquation_.numComponents());
  double independentSum = 0.0;
  for (int component = 1; component < eulerEquation_.numComponents();
       ++component) {
    result(component) = gradientVariablesGradient(
        independentMassFractionGradientIndex(component));
    independentSum += result(component);
  }
  result(0) = -independentSum;
  return result;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    speciesDiffusiveFlux(
        const Eigen::VectorXd& gradientVariableValues,
        const Eigen::VectorXd& gradientVariablesGradient,
        const MulticomponentTransportProperties2D& properties) const {
  Eigen::VectorXd result =
      Eigen::VectorXd::Zero(eulerEquation_.numComponents());
  if (!transport_->includesSpeciesDiffusion()) {
    return result;
  }
  if (properties.speciesDiffusivities.size() !=
          eulerEquation_.numComponents() ||
      !properties.speciesDiffusivities.allFinite() ||
      (properties.speciesDiffusivities.array() < 0.0).any()) {
    throw std::runtime_error(
        "Pressure-equilibrium Navier-Stokes received invalid species "
        "diffusivities.");
  }
  const Eigen::VectorXd fractions =
      massFractionsFromGradientVariables(gradientVariableValues);
  const Eigen::VectorXd fractionGradient =
      massFractionGradient(gradientVariablesGradient);
  const double density =
      densityFromGradientVariables(gradientVariableValues);

  // Mixture correction from Eq. (2-36): J_k = rho*(D_k grad(Y_k)
  // - Y_k sum_j D_j grad(Y_j)). This makes the diffusive total-mass flux
  // vanish. For the binary closure D_0=D_1 and grad(Y_0)+grad(Y_1)=0.
  result = density *
           properties.speciesDiffusivities.cwiseProduct(fractionGradient);
  result -= fractions * result.sum();
  if (result.size() == 2) {
    result(0) = -result(1);
  } else if (result.size() > 0) {
    result(0) -= result.sum();
  }
  return result;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    viscousFlux(int direction,
                const Eigen::VectorXd& gradientVariableValues,
                const Eigen::VectorXd& gradientVariablesX,
                const Eigen::VectorXd& gradientVariablesY) const {
  validateGradientVector(gradientVariableValues, "viscousFlux");
  validateGradientVector(gradientVariablesX, "viscousFlux");
  validateGradientVector(gradientVariablesY, "viscousFlux");
  if (direction != 0 && direction != 1) {
    throw std::invalid_argument("viscousFlux direction must be 0 or 1.");
  }

  const MulticomponentTransportProperties2D properties =
      transportProperties(gradientVariableValues);
  const double velocityX =
      gradientVariableValues(kVelocityXGradientIndex);
  const double velocityY =
      gradientVariableValues(kVelocityYGradientIndex);
  const double velocityXx =
      gradientVariablesX(kVelocityXGradientIndex);
  const double velocityYx =
      gradientVariablesX(kVelocityYGradientIndex);
  const double velocityXy =
      gradientVariablesY(kVelocityXGradientIndex);
  const double velocityYy =
      gradientVariablesY(kVelocityYGradientIndex);
  const double tau11 = properties.dynamicViscosity *
                       (4.0 * velocityXx - 2.0 * velocityYy) / 3.0;
  const double tau12 =
      properties.dynamicViscosity * (velocityXy + velocityYx);
  const double tau22 = properties.dynamicViscosity *
                       (4.0 * velocityYy - 2.0 * velocityXx) / 3.0;
  const Eigen::VectorXd& directionalGradient =
      direction == 0 ? gradientVariablesX : gradientVariablesY;
  const Eigen::VectorXd speciesFlux = speciesDiffusiveFlux(
      gradientVariableValues, directionalGradient, properties);

  Eigen::VectorXd flux = Eigen::VectorXd::Zero(numVars());
  flux(PressureEquilibriumMulticomponentEulerEquation2D::kMomentumXIndex) =
      direction == 0 ? tau11 : tau12;
  flux(PressureEquilibriumMulticomponentEulerEquation2D::kMomentumYIndex) =
      direction == 0 ? tau12 : tau22;
  double energyFlux =
      direction == 0 ? velocityX * tau11 + velocityY * tau12
                     : velocityX * tau12 + velocityY * tau22;
  energyFlux += properties.thermalConductivity *
                directionalGradient(kTemperatureGradientIndex);
  const double temperature =
      gradientVariableValues(kTemperatureGradientIndex);
  for (int component = 0; component < eulerEquation_.numComponents();
       ++component) {
    flux(eulerEquation_.partialDensityIndex(component)) =
        speciesFlux(component);
    energyFlux += eulerEquation_.heatCapacitiesCp()(component) *
                  temperature * speciesFlux(component);
  }
  flux(PressureEquilibriumMulticomponentEulerEquation2D::kEnergyIndex) =
      energyFlux;
  // flux(theta) intentionally remains exactly zero, as in Eq. (2-34).
  return flux;
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    viscousFluxX(const Eigen::VectorXd& gradientVariableValues,
                 const Eigen::VectorXd& gradientVariablesX,
                 const Eigen::VectorXd& gradientVariablesY) const {
  return viscousFlux(0, gradientVariableValues, gradientVariablesX,
                     gradientVariablesY);
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    viscousFluxY(const Eigen::VectorXd& gradientVariableValues,
                 const Eigen::VectorXd& gradientVariablesX,
                 const Eigen::VectorXd& gradientVariablesY) const {
  return viscousFlux(1, gradientVariableValues, gradientVariablesX,
                     gradientVariablesY);
}

Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    normalViscousFlux(const Eigen::VectorXd& gradientVariableValues,
                      const Eigen::VectorXd& gradientVariablesX,
                      const Eigen::VectorXd& gradientVariablesY,
                      const Eigen::Vector2d& normal) const {
  if (!normal.allFinite()) {
    throw std::invalid_argument("normalViscousFlux requires finite normal.");
  }
  return normal(0) *
             viscousFluxX(gradientVariableValues, gradientVariablesX,
                          gradientVariablesY) +
         normal(1) *
             viscousFluxY(gradientVariableValues, gradientVariablesX,
                          gradientVariablesY);
}

double PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    maxDiffusivity(const Eigen::VectorXd& conservativeState) const {
  const double density = eulerEquation_.density(conservativeState);
  const double temperature = eulerEquation_.temperature(conservativeState);
  const double pressure = eulerEquation_.pressure(conservativeState);
  const Eigen::VectorXd fractions = massFractions(conservativeState);
  const MulticomponentTransportProperties2D properties =
      transport_->evaluate(temperature, pressure, fractions,
                           eulerEquation_.heatCapacitiesCp());
  const double cpMixture = mixtureHeatCapacityCp(fractions);
  const double momentumDiffusivity =
      4.0 * properties.dynamicViscosity / (3.0 * density);
  const double thermalDiffusivity =
      properties.thermalConductivity / (density * cpMixture);
  double speciesDiffusivity = 0.0;
  if (properties.speciesDiffusivities.size() != 0) {
    speciesDiffusivity =
        properties.speciesDiffusivities.cwiseAbs().maxCoeff();
  }
  const double result = std::max(
      {momentumDiffusivity, thermalDiffusivity, speciesDiffusivity});
  if (!std::isfinite(result) || result < 0.0) {
    throw std::runtime_error(
        "Pressure-equilibrium Navier-Stokes produced invalid diffusivity.");
  }
  return result;
}

void PressureEquilibriumMulticomponentNavierStokesDiffusion2D::
    validateForEquation(const HyperbolicEquation2D& equation) const {
  const auto* pressureEquilibrium =
      dynamic_cast<
          const PressureEquilibriumMulticomponentEulerEquation2D*>(&equation);
  if (pressureEquilibrium == nullptr ||
      pressureEquilibrium->numVars() != numVars() ||
      pressureEquilibrium->numComponents() !=
          eulerEquation_.numComponents() ||
      !vectorsNearlyEqual(pressureEquilibrium->gammas(),
                          eulerEquation_.gammas()) ||
      !vectorsNearlyEqual(pressureEquilibrium->gasConstants(),
                          eulerEquation_.gasConstants())) {
    throw std::invalid_argument(
        "Pressure-equilibrium Navier-Stokes requires matching pressure-"
        "equilibrium multicomponent Euler thermodynamics.");
  }
}

}  // namespace dgsem
