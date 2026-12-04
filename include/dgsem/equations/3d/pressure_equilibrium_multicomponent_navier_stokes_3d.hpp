#pragma once

#include "dgsem/equations/3d/compressible_viscous_diffusion_model_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/equations/3d/multicomponent_transport_3d.hpp"
#include <memory>

namespace dgsem {
// Q=(rho*u,rho*v,rho*w,rho*E,rho_0,...,rho_{N-1},theta).
// W=(rho,u,v,w,T,Y_1,...,Y_{N-1},[p_theta]). rho is carried explicitly:
// independently transported theta need not satisfy p_theta=rho*R_mix*T.
// Gradients of rho and optional constitutive p_theta are not used in Fv.
class PressureEquilibriumMulticomponentNavierStokesDiffusion3D final
    :public CompressibleViscousDiffusionModel3D {
 public:
  PressureEquilibriumMulticomponentNavierStokesDiffusion3D(
      PressureEquilibriumMulticomponentEulerEquation3D equation,
      std::shared_ptr<MulticomponentTransportClosure3D> transport);
  int numVars() const noexcept override {return equation_.numVars();}
  int numGradientVars() const noexcept override {return equation_.numComponents()+4+(transport_->requiresPressure()?1:0);}
  std::string name() const override {return "PressureEquilibriumMulticomponentNavierStokesDiffusion3D";}
  int densityGradientIndex() const noexcept override {return 0;}
  int velocityXGradientIndex() const noexcept override {return 1;}
  int velocityYGradientIndex() const noexcept override {return 2;}
  int velocityZGradientIndex() const noexcept override {return 3;}
  int temperatureGradientIndex() const noexcept override {return 4;}
  int independentMassFractionGradientIndex(int component) const;
  int pressureGradientIndex() const noexcept {return transport_->requiresPressure()?numGradientVars()-1:-1;}
  const PressureEquilibriumMulticomponentEulerEquation3D& eulerEquation() const noexcept {return equation_;}
  const MulticomponentTransportClosure3D& transport() const noexcept {return *transport_;}
  Eigen::VectorXd massFractionsFromGradientVariables(const Eigen::VectorXd& w) const;
  MulticomponentTransportProperties3D transportProperties(const Eigen::VectorXd& w) const;
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
  Eigen::VectorXd normalViscousFlux(const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::Vector3d&) const override;
  double maxDiffusivity(const Eigen::VectorXd&) const override;
  void validateForEquation(const HyperbolicEquation3D&) const override;
 private:
  void validateVector(const Eigen::VectorXd&) const;
  Eigen::MatrixXd fluxes(const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&) const;
  PressureEquilibriumMulticomponentEulerEquation3D equation_;
  std::shared_ptr<MulticomponentTransportClosure3D> transport_;
};
}  // namespace dgsem
