#pragma once

#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/equations/2d/multicomponent_transport_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"

#include <memory>
#include <string>

namespace dgsem {

// Viscous extension of PressureEquilibriumMulticomponentEuler2D. The
// transport closure selects either the stage-one Newton/Fourier baseline or
// the stage-two molecular-transport model without changing the equation,
// BR1, AMR, or MPI interfaces.
//
// Conservative state (unchanged from Euler):
//   (rho*u, rho*v, rho*E, rho_1, ..., rho_N, theta).
//
// BR1 gradient variables:
//   (u, v, T, Y_1, ..., Y_{N-1}),
// where component zero is the dependent mass fraction. For air/helium this is
// exactly (u,v,T,Y_He).
//
// A pressure-dependent closure appends p as one constitutive BR1 variable:
//   (u, v, T, Y_1, ..., Y_{N-1}, p).
// Its gradient is deliberately unused; its nodal/trace value lets the same
// closure evaluate D(T,p) at volume nodes, boundaries, mortars, and MPI faces.
// The theta viscous flux is exactly zero for every closure.
class PressureEquilibriumMulticomponentNavierStokesDiffusion2D final
    : public CompressibleViscousDiffusionModel2D {
 public:
  static constexpr int kVelocityXGradientIndex = 0;
  static constexpr int kVelocityYGradientIndex = 1;
  static constexpr int kTemperatureGradientIndex = 2;
  static constexpr int kFirstIndependentMassFractionGradientIndex = 3;

  PressureEquilibriumMulticomponentNavierStokesDiffusion2D(
      PressureEquilibriumMulticomponentEulerEquation2D eulerEquation,
      std::shared_ptr<MulticomponentTransportClosure2D> transport);

  int numVars() const noexcept override { return eulerEquation_.numVars(); }
  int numGradientVars() const noexcept override {
    return eulerEquation_.numComponents() + 2 +
           (transport_->requiresPressure() ? 1 : 0);
  }
  std::string name() const override {
    return "PressureEquilibriumMulticomponentNavierStokesDiffusion2D";
  }
  int velocityXGradientIndex() const noexcept override {
    return kVelocityXGradientIndex;
  }
  int velocityYGradientIndex() const noexcept override {
    return kVelocityYGradientIndex;
  }
  int temperatureGradientIndex() const noexcept override {
    return kTemperatureGradientIndex;
  }

  const PressureEquilibriumMulticomponentEulerEquation2D& eulerEquation()
      const noexcept {
    return eulerEquation_;
  }
  const MulticomponentTransportClosure2D& transport() const noexcept {
    return *transport_;
  }

  int independentMassFractionGradientIndex(int component) const;
  int pressureGradientIndex() const noexcept;
  Eigen::VectorXd massFractions(
      const Eigen::VectorXd& conservativeState) const;
  Eigen::VectorXd massFractionsFromGradientVariables(
      const Eigen::VectorXd& gradientVariables) const;
  double mixtureHeatCapacityCp(
      const Eigen::VectorXd& massFractions) const;
  double dynamicViscosity(
      const Eigen::VectorXd& gradientVariables) const;
  double thermalConductivity(
      const Eigen::VectorXd& gradientVariables) const;
  Eigen::VectorXd speciesDiffusivities(
      const Eigen::VectorXd& gradientVariables) const;

  Eigen::VectorXd gradientVariables(
      const Eigen::VectorXd& conservativeState) const override;
  Eigen::VectorXd viscousFluxX(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY) const override;
  Eigen::VectorXd viscousFluxY(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY) const override;
  Eigen::VectorXd normalViscousFlux(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY,
      const Eigen::Vector2d& normal) const override;
  double maxDiffusivity(
      const Eigen::VectorXd& conservativeState) const override;
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;

 private:
  void validateGradientVector(
      const Eigen::VectorXd& values, const char* context) const;
  MulticomponentTransportProperties2D transportProperties(
      const Eigen::VectorXd& gradientVariables) const;
  double densityFromGradientVariables(
      const Eigen::VectorXd& gradientVariables) const;
  Eigen::VectorXd massFractionGradient(
      const Eigen::VectorXd& gradientVariablesGradient) const;
  Eigen::VectorXd speciesDiffusiveFlux(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesGradient,
      const MulticomponentTransportProperties2D& properties) const;
  Eigen::VectorXd viscousFlux(
      int direction, const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY) const;

  PressureEquilibriumMulticomponentEulerEquation2D eulerEquation_;
  std::shared_ptr<MulticomponentTransportClosure2D> transport_;
};

}  // namespace dgsem
