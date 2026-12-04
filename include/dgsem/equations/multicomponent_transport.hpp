#pragma once

#include <Eigen/Dense>

#include <array>
#include <string>

namespace dgsem {

struct MulticomponentTransportProperties {
  double dynamicViscosity = 0.0;
  double thermalConductivity = 0.0;
  Eigen::VectorXd speciesDiffusivities;
};

// Constitutive closure separated from the pressure-equilibrium Navier-Stokes
// flux assembly. Stage one supplies constant mu/Pr and exactly zero species
// diffusivities; stage two supplies pressure-dependent binary molecular
// transport through the same BR1, AMR, and MPI data paths.
class MulticomponentTransportClosure {
 public:
  virtual ~MulticomponentTransportClosure() = default;

  virtual int numComponents() const noexcept = 0;
  virtual std::string name() const = 0;
  virtual bool includesSpeciesDiffusion() const noexcept = 0;
  // Pressure is carried as an additional BR1 constitutive variable only for
  // closures that need it. Its gradient is not used in a viscous flux.
  virtual bool requiresPressure() const noexcept { return false; }

  virtual MulticomponentTransportProperties evaluate(
      double temperature, double pressure,
      const Eigen::VectorXd& massFractions,
      const Eigen::VectorXd& componentHeatCapacitiesCp) const = 0;
};

class ConstantMuPrNoSpeciesDiffusion
    : public MulticomponentTransportClosure {
 public:
  ConstantMuPrNoSpeciesDiffusion(int numComponents,
                                   double dynamicViscosity,
                                   double prandtlNumber);

  int numComponents() const noexcept override { return numComponents_; }
  std::string name() const override {
    return "ConstantMuPrNoSpeciesDiffusion";
  }
  bool includesSpeciesDiffusion() const noexcept override { return false; }

  double dynamicViscosity() const noexcept { return dynamicViscosity_; }
  double prandtlNumber() const noexcept { return prandtlNumber_; }

  MulticomponentTransportProperties evaluate(
      double temperature, double pressure,
      const Eigen::VectorXd& massFractions,
      const Eigen::VectorXd& componentHeatCapacitiesCp) const override;

 private:
  int numComponents_ = 0;
  double dynamicViscosity_ = 0.0;
  double prandtlNumber_ = 0.0;
};

// Constant coefficients for isolating viscosity, heat, and species transport
// in verification problems. Diffusivities use the same correction as the
// molecular closure; no switch is allowed to drop the diffusion enthalpy.
class ConstantMulticomponentTransport final:public MulticomponentTransportClosure {
 public:
  ConstantMulticomponentTransport(double mu,double conductivity,Eigen::VectorXd diffusivities);
  int numComponents() const noexcept override {return static_cast<int>(diffusivities_.size());}
  std::string name() const override {return "ConstantMulticomponentTransport";}
  bool includesSpeciesDiffusion() const noexcept override {return diffusivities_.maxCoeff()>0;}
  MulticomponentTransportProperties evaluate(double temperature,double pressure,
      const Eigen::VectorXd& massFractions,const Eigen::VectorXd& cp) const override;
 private:
  double mu_,conductivity_;
  Eigen::VectorXd diffusivities_;
};

// Species data used by the low-density Chapman--Enskog closure. Molecular
// weight is in g/mol, Lennard--Jones energy epsilon/k_B in K, and collision
// diameter sigma in Angstrom. These are the units paired with the empirical
// constants used in Eqs. (2-12)--(2-19) of the reference thesis.
struct ChapmanEnskogSpeciesTransportData {
  double molecularWeightGramPerMole = 0.0;
  double lennardJonesEnergyOverBoltzmannKelvin = 0.0;
  double collisionDiameterAngstrom = 0.0;
  double prandtlNumber = 0.0;
};

// Binary low-density gas transport closure. Pure-species viscosity,
// conductivity, mixture rules, and binary mass diffusivity follow the
// Chapman--Enskog formulas used by the reference thesis. With two species,
// the mixture-averaged diffusivities are identically D_01 for both species,
// including at either pure-species limit.
class BinaryChapmanEnskogTransport
    : public MulticomponentTransportClosure {
 public:
  explicit BinaryChapmanEnskogTransport(
      std::array<ChapmanEnskogSpeciesTransportData, 2> species);

  int numComponents() const noexcept override { return 2; }
  std::string name() const override {
    return "BinaryChapmanEnskogTransport";
  }
  bool includesSpeciesDiffusion() const noexcept override { return true; }
  bool requiresPressure() const noexcept override { return true; }

  const std::array<ChapmanEnskogSpeciesTransportData, 2>& species()
      const noexcept {
    return species_;
  }

  Eigen::Vector2d pureSpeciesViscosities(double temperature) const;
  double binaryDiffusivity(double temperature, double pressure) const;

  MulticomponentTransportProperties evaluate(
      double temperature, double pressure,
      const Eigen::VectorXd& massFractions,
      const Eigen::VectorXd& componentHeatCapacitiesCp) const override;

 private:
  static double viscosityCollisionIntegral(double reducedTemperature);
  static double diffusionCollisionIntegral(double reducedTemperature);
  Eigen::Vector2d normalizedMassFractions(
      const Eigen::VectorXd& massFractions) const;

  std::array<ChapmanEnskogSpeciesTransportData, 2> species_;
};

}  // namespace dgsem
