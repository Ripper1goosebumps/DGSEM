#pragma once

#include <Eigen/Dense>

#include <string>

#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"

namespace dgsem {

class CompressibleNavierStokesDiffusion2D final
    : public CompressibleViscousDiffusionModel2D {
 public:
  static constexpr int kDensityIndex = EulerEquation2D::kDensityIndex;
  static constexpr int kVelocityXIndex = EulerEquation2D::kMomentumXIndex;
  static constexpr int kVelocityYIndex = EulerEquation2D::kMomentumYIndex;
  static constexpr int kTemperatureIndex = EulerEquation2D::kEnergyIndex;

  CompressibleNavierStokesDiffusion2D(EulerEquation2D eulerEquation,
                                      double dynamicViscosity,
                                      double prandtlNumber);

  int numVars() const noexcept override { return eulerEquation_.numVars(); }
  int numGradientVars() const noexcept override { return 4; }
  std::string name() const override {
    return "CompressibleNavierStokesDiffusion2D";
  }
  int densityGradientIndex() const noexcept override {
    return kDensityIndex;
  }
  int velocityXGradientIndex() const noexcept override {
    return kVelocityXIndex;
  }
  int velocityYGradientIndex() const noexcept override {
    return kVelocityYIndex;
  }
  int temperatureGradientIndex() const noexcept override {
    return kTemperatureIndex;
  }

  const EulerEquation2D& eulerEquation() const noexcept { return eulerEquation_; }
  double gamma() const noexcept { return eulerEquation_.gamma(); }
  double dynamicViscosity() const noexcept { return dynamicViscosity_; }
  double prandtlNumber() const noexcept { return prandtlNumber_; }
  double thermalConductivity() const noexcept { return thermalConductivity_; }

  Eigen::VectorXd gradientVariables(
      const Eigen::VectorXd& conservativeState) const override;
  double temperature(const Eigen::VectorXd& conservativeState) const;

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
  void validateGradientVectorSize(const Eigen::VectorXd& values,
                                  const char* context) const;

  EulerEquation2D eulerEquation_;
  double dynamicViscosity_ = 0.0;
  double prandtlNumber_ = 0.0;
  double thermalConductivity_ = 0.0;
  double maxDiffusivityFactor_ = 0.0;
};

}  // namespace dgsem
