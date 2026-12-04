#pragma once

#include "dgsem/equations/3d/compressible_viscous_diffusion_model_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"

namespace dgsem {

// Single-component ideal gas, R=1, constant dynamic viscosity, Stokes hypothesis.
// U_t + div(F_inviscid) = div(F_viscous), so the energy flux contains +kappa grad(T).
class CompressibleNavierStokesDiffusion3D final
    : public CompressibleViscousDiffusionModel3D {
 public:
  CompressibleNavierStokesDiffusion3D(EulerEquation3D equation,
                                     double dynamicViscosity, double prandtl);
  int numVars() const noexcept override { return 5; }
  int numGradientVars() const noexcept override { return 5; }
  std::string name() const override { return "CompressibleNavierStokesDiffusion3D"; }
  int densityGradientIndex() const noexcept override { return 0; }
  int velocityXGradientIndex() const noexcept override { return 1; }
  int velocityYGradientIndex() const noexcept override { return 2; }
  int velocityZGradientIndex() const noexcept override { return 3; }
  int temperatureGradientIndex() const noexcept override { return 4; }
  const EulerEquation3D& equation() const noexcept { return equation_; }
  double dynamicViscosity() const noexcept { return mu_; }
  double prandtl() const noexcept { return prandtl_; }
  double thermalConductivity() const noexcept { return kappa_; }
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const override;
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const override;
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const override;
  Eigen::VectorXd normalViscousFlux(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, const Eigen::Vector3d& normal) const override;
  double maxDiffusivity(const Eigen::VectorXd& state) const override;
  void validateForEquation(const HyperbolicEquation3D& equation) const override;

 private:
  Eigen::Matrix<double, 5, 3> fluxes(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const;
  EulerEquation3D equation_;
  double mu_;
  double prandtl_;
  double kappa_;
};

}  // namespace dgsem
