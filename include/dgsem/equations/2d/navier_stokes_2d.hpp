#pragma once

#include <Eigen/Dense>

#include <string>

#include "dgsem/equations/2d/euler_2d.hpp"

namespace dgsem {

class CompressibleNavierStokesDiffusion2D final {
 public:
  static constexpr int kDensityIndex = EulerEquation2D::kDensityIndex;
  static constexpr int kVelocityXIndex = EulerEquation2D::kMomentumXIndex;
  static constexpr int kVelocityYIndex = EulerEquation2D::kMomentumYIndex;
  static constexpr int kTemperatureIndex = EulerEquation2D::kEnergyIndex;

  CompressibleNavierStokesDiffusion2D(EulerEquation2D eulerEquation,
                                      double dynamicViscosity,
                                      double prandtlNumber);

  int numVars() const noexcept { return eulerEquation_.numVars(); }
  int numGradientVars() const noexcept { return 4; }
  std::string name() const { return "CompressibleNavierStokesDiffusion2D"; }

  const EulerEquation2D& eulerEquation() const noexcept { return eulerEquation_; }
  double gamma() const noexcept { return eulerEquation_.gamma(); }
  double dynamicViscosity() const noexcept { return dynamicViscosity_; }
  double prandtlNumber() const noexcept { return prandtlNumber_; }
  double thermalConductivity() const noexcept { return thermalConductivity_; }

  Eigen::Vector4d gradientVariables(const Eigen::VectorXd& conservativeState) const;
  double temperature(const Eigen::VectorXd& conservativeState) const;

  Eigen::Vector4d viscousFluxX(const Eigen::VectorXd& gradientVariables,
                               const Eigen::VectorXd& gradientVariablesX,
                               const Eigen::VectorXd& gradientVariablesY) const;
  Eigen::Vector4d viscousFluxY(const Eigen::VectorXd& gradientVariables,
                               const Eigen::VectorXd& gradientVariablesX,
                               const Eigen::VectorXd& gradientVariablesY) const;
  Eigen::Vector4d normalViscousFlux(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY,
      const Eigen::Vector2d& normal) const;

  double maxDiffusivity(const Eigen::VectorXd& conservativeState) const;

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
