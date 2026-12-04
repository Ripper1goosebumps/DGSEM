#include "dgsem/equations/multicomponent_transport.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {

ConstantMulticomponentTransport::ConstantMulticomponentTransport(double mu,double conductivity,Eigen::VectorXd diffusivities)
    :mu_(mu),conductivity_(conductivity),diffusivities_(std::move(diffusivities)) {
  if(!std::isfinite(mu_) || !std::isfinite(conductivity_) || mu_<0 || conductivity_<0 ||
      diffusivities_.size()<1 || !diffusivities_.allFinite() || (diffusivities_.array()<0).any())
    throw std::invalid_argument("Constant transport requires nonnegative finite mu, kappa, and component diffusivities.");
}
MulticomponentTransportProperties ConstantMulticomponentTransport::evaluate(double temperature,double pressure,
    const Eigen::VectorXd& fractions,const Eigen::VectorXd& cp) const {
  if(!std::isfinite(temperature) || !std::isfinite(pressure) || temperature<=0 || pressure<=0 ||
      fractions.size()!=numComponents() || cp.size()!=numComponents() || !fractions.allFinite() || !cp.allFinite() ||
      (cp.array()<=0).any() || (fractions.array()<-1e-10).any() || std::abs(fractions.sum()-1)>1e-10)
    throw std::invalid_argument("Invalid constant transport state/composition.");
  return {mu_,conductivity_,diffusivities_};
}

ConstantMuPrNoSpeciesDiffusion::ConstantMuPrNoSpeciesDiffusion(
    int numComponents, double dynamicViscosity, double prandtlNumber)
    : numComponents_(numComponents),
      dynamicViscosity_(dynamicViscosity),
      prandtlNumber_(prandtlNumber) {
  if (numComponents_ < 1) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion requires at least one component.");
  }
  if (!std::isfinite(dynamicViscosity_) || dynamicViscosity_ < 0.0) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion requires finite mu >= 0.");
  }
  if (!std::isfinite(prandtlNumber_) || prandtlNumber_ <= 0.0) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion requires finite Pr > 0.");
  }
}

MulticomponentTransportProperties
ConstantMuPrNoSpeciesDiffusion::evaluate(
    double temperature, double pressure,
    const Eigen::VectorXd& massFractions,
    const Eigen::VectorXd& componentHeatCapacitiesCp) const {
  if (!std::isfinite(temperature) || temperature <= 0.0 ||
      !std::isfinite(pressure) || pressure <= 0.0) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion requires T,p > 0.");
  }
  if (massFractions.size() != numComponents_ ||
      componentHeatCapacitiesCp.size() != numComponents_ ||
      !massFractions.allFinite() ||
      !componentHeatCapacitiesCp.allFinite() ||
      (componentHeatCapacitiesCp.array() <= 0.0).any()) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion component-vector mismatch.");
  }
  constexpr double kTolerance = 1.0e-10;
  if ((massFractions.array() < -kTolerance).any() ||
      std::abs(massFractions.sum() - 1.0) > kTolerance) {
    throw std::invalid_argument(
        "ConstantMuPrNoSpeciesDiffusion requires mass fractions summing "
        "to one.");
  }

  const double cpMixture =
      massFractions.dot(componentHeatCapacitiesCp);
  if (!std::isfinite(cpMixture) || cpMixture <= 0.0) {
    throw std::runtime_error(
        "ConstantMuPrNoSpeciesDiffusion produced invalid mixture cp.");
  }

  MulticomponentTransportProperties properties;
  properties.dynamicViscosity = dynamicViscosity_;
  properties.thermalConductivity =
      dynamicViscosity_ * cpMixture / prandtlNumber_;
  properties.speciesDiffusivities =
      Eigen::VectorXd::Zero(numComponents_);
  return properties;
}

BinaryChapmanEnskogTransport::BinaryChapmanEnskogTransport(
    std::array<ChapmanEnskogSpeciesTransportData, 2> species)
    : species_(std::move(species)) {
  for (const ChapmanEnskogSpeciesTransportData& component : species_) {
    if (!std::isfinite(component.molecularWeightGramPerMole) ||
        !std::isfinite(
            component.lennardJonesEnergyOverBoltzmannKelvin) ||
        !std::isfinite(component.collisionDiameterAngstrom) ||
        !std::isfinite(component.prandtlNumber) ||
        !(component.molecularWeightGramPerMole > 0.0) ||
        !(component.lennardJonesEnergyOverBoltzmannKelvin > 0.0) ||
        !(component.collisionDiameterAngstrom > 0.0) ||
        !(component.prandtlNumber > 0.0)) {
      throw std::invalid_argument(
          "BinaryChapmanEnskogTransport requires positive finite "
          "molecular weights, Lennard-Jones data, and Prandtl numbers.");
    }
  }
}

double BinaryChapmanEnskogTransport::viscosityCollisionIntegral(
    double reducedTemperature) {
  if (!std::isfinite(reducedTemperature) ||
      !(reducedTemperature > 0.0)) {
    throw std::invalid_argument(
        "Viscosity collision integral requires T* > 0.");
  }
  constexpr double kA = 1.16145;
  constexpr double kB = -0.14874;
  constexpr double kC = 0.52487;
  constexpr double kD = -0.7732;
  constexpr double kE = 2.16178;
  constexpr double kF = -2.43787;
  return kA * std::pow(reducedTemperature, kB) +
         kC * std::exp(kD * reducedTemperature) +
         kE * std::exp(kF * reducedTemperature);
}

double BinaryChapmanEnskogTransport::diffusionCollisionIntegral(
    double reducedTemperature) {
  if (!std::isfinite(reducedTemperature) ||
      !(reducedTemperature > 0.0)) {
    throw std::invalid_argument(
        "Diffusion collision integral requires T* > 0.");
  }
  constexpr double kA = 1.06036;
  constexpr double kB = -0.1561;
  constexpr double kC = 0.19300;
  constexpr double kD = -0.47635;
  constexpr double kE = 1.03587;
  constexpr double kF = -1.52996;
  constexpr double kG = 1.76474;
  constexpr double kH = -3.89411;
  return kA * std::pow(reducedTemperature, kB) +
         kC * std::exp(kD * reducedTemperature) +
         kE * std::exp(kF * reducedTemperature) +
         kG * std::exp(kH * reducedTemperature);
}

Eigen::Vector2d BinaryChapmanEnskogTransport::normalizedMassFractions(
    const Eigen::VectorXd& massFractions) const {
  if (massFractions.size() != numComponents() ||
      !massFractions.allFinite()) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport mass-fraction size mismatch.");
  }
  constexpr double kTolerance = 1.0e-10;
  if ((massFractions.array() < -kTolerance).any() ||
      std::abs(massFractions.sum() - 1.0) > kTolerance) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport requires mass fractions summing "
        "to one.");
  }
  Eigen::Vector2d result;
  result(0) = std::max(0.0, massFractions(0));
  result(1) = std::max(0.0, massFractions(1));
  const double sum = result.sum();
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport requires a nonempty mixture.");
  }
  result /= sum;
  return result;
}

Eigen::Vector2d BinaryChapmanEnskogTransport::pureSpeciesViscosities(
    double temperature) const {
  if (!std::isfinite(temperature) || !(temperature > 0.0)) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport requires T > 0.");
  }
  Eigen::Vector2d result;
  for (int component = 0; component < numComponents(); ++component) {
    const ChapmanEnskogSpeciesTransportData& data =
        species_[static_cast<std::size_t>(component)];
    const double reducedTemperature =
        temperature / data.lennardJonesEnergyOverBoltzmannKelvin;
    const double collisionIntegral =
        viscosityCollisionIntegral(reducedTemperature);
    result(component) =
        2.6693e-6 *
        std::sqrt(data.molecularWeightGramPerMole * temperature) /
        (collisionIntegral * data.collisionDiameterAngstrom *
         data.collisionDiameterAngstrom);
  }
  if (!result.allFinite() || (result.array() <= 0.0).any()) {
    throw std::runtime_error(
        "BinaryChapmanEnskogTransport produced invalid viscosities.");
  }
  return result;
}

double BinaryChapmanEnskogTransport::binaryDiffusivity(
    double temperature, double pressure) const {
  if (!std::isfinite(temperature) || !(temperature > 0.0) ||
      !std::isfinite(pressure) || !(pressure > 0.0)) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport requires T,p > 0.");
  }
  const double molecularWeight0 = species_[0].molecularWeightGramPerMole;
  const double molecularWeight1 = species_[1].molecularWeightGramPerMole;
  const double reducedMolecularWeight =
      2.0 / (1.0 / molecularWeight0 + 1.0 / molecularWeight1);
  const double collisionDiameter =
      0.5 * (species_[0].collisionDiameterAngstrom +
             species_[1].collisionDiameterAngstrom);
  const double effectiveEnergy = std::sqrt(
      species_[0].lennardJonesEnergyOverBoltzmannKelvin *
      species_[1].lennardJonesEnergyOverBoltzmannKelvin);
  const double collisionIntegral = diffusionCollisionIntegral(
      temperature / effectiveEnergy);

  // Eq. (2-17): p [Pa], M [g/mol], sigma [Angstrom] produce D [m^2/s].
  const double result =
      0.0266 * std::pow(temperature, 1.5) /
      (collisionIntegral * pressure *
       std::sqrt(reducedMolecularWeight) *
       collisionDiameter * collisionDiameter);
  if (!std::isfinite(result) || !(result > 0.0)) {
    throw std::runtime_error(
        "BinaryChapmanEnskogTransport produced invalid diffusivity.");
  }
  return result;
}

MulticomponentTransportProperties
BinaryChapmanEnskogTransport::evaluate(
    double temperature, double pressure,
    const Eigen::VectorXd& massFractions,
    const Eigen::VectorXd& componentHeatCapacitiesCp) const {
  if (!std::isfinite(temperature) || !(temperature > 0.0) ||
      !std::isfinite(pressure) || !(pressure > 0.0)) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport requires T,p > 0.");
  }
  if (componentHeatCapacitiesCp.size() != numComponents() ||
      !componentHeatCapacitiesCp.allFinite() ||
      (componentHeatCapacitiesCp.array() <= 0.0).any()) {
    throw std::invalid_argument(
        "BinaryChapmanEnskogTransport heat-capacity size mismatch.");
  }
  const Eigen::Vector2d fractions =
      normalizedMassFractions(massFractions);
  const Eigen::Vector2d pureViscosities =
      pureSpeciesViscosities(temperature);
  Eigen::Vector2d pureConductivities;
  Eigen::Vector2d weights;
  for (int component = 0; component < numComponents(); ++component) {
    const ChapmanEnskogSpeciesTransportData& data =
        species_[static_cast<std::size_t>(component)];
    pureConductivities(component) =
        componentHeatCapacitiesCp(component) *
        pureViscosities(component) / data.prandtlNumber;
    weights(component) =
        fractions(component) /
        std::sqrt(data.molecularWeightGramPerMole);
  }
  const double weightSum = weights.sum();
  if (!std::isfinite(weightSum) || !(weightSum > 0.0)) {
    throw std::runtime_error(
        "BinaryChapmanEnskogTransport produced invalid mixture weights.");
  }

  MulticomponentTransportProperties properties;
  properties.dynamicViscosity =
      weights.dot(pureViscosities) / weightSum;
  properties.thermalConductivity =
      weights.dot(pureConductivities) / weightSum;
  properties.speciesDiffusivities = Eigen::Vector2d::Constant(
      binaryDiffusivity(temperature, pressure));
  if (!std::isfinite(properties.dynamicViscosity) ||
      !std::isfinite(properties.thermalConductivity) ||
      !(properties.dynamicViscosity > 0.0) ||
      !(properties.thermalConductivity > 0.0)) {
    throw std::runtime_error(
        "BinaryChapmanEnskogTransport produced invalid mixture "
        "transport properties.");
  }
  return properties;
}

}  // namespace dgsem
