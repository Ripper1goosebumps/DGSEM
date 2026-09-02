#include "dgsem/equations/2d/navier_stokes_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {

CompressibleNavierStokesDiffusion2D::CompressibleNavierStokesDiffusion2D(
    EulerEquation2D eulerEquation, double dynamicViscosity,
    double prandtlNumber)
    : eulerEquation_(std::move(eulerEquation)),
      dynamicViscosity_(dynamicViscosity),
      prandtlNumber_(prandtlNumber) {
  if (dynamicViscosity_ < 0.0) {
    throw std::invalid_argument(
        "CompressibleNavierStokesDiffusion2D: dynamic viscosity must be >= 0.");
  }
  if (prandtlNumber_ <= 0.0) {
    throw std::invalid_argument(
        "CompressibleNavierStokesDiffusion2D: Prandtl number must be > 0.");
  }

  const double thermalConductivityOverViscosity =
      gamma() / ((gamma() - 1.0) * prandtlNumber_);
  thermalConductivity_ =
      dynamicViscosity_ * thermalConductivityOverViscosity;
  maxDiffusivityFactor_ =
      dynamicViscosity_ *
      std::max(4.0 / 3.0, thermalConductivityOverViscosity);
}

void CompressibleNavierStokesDiffusion2D::validateGradientVectorSize(
    const Eigen::VectorXd& values, const char* context) const {
  if (values.size() != numGradientVars()) {
    throw std::invalid_argument(std::string(context) + ": vector size mismatch.");
  }
}

double CompressibleNavierStokesDiffusion2D::temperature(
    const Eigen::VectorXd& conservativeState) const {
  return eulerEquation_.pressure(conservativeState) /
         eulerEquation_.density(conservativeState);
}

Eigen::VectorXd CompressibleNavierStokesDiffusion2D::gradientVariables(
    const Eigen::VectorXd& conservativeState) const {
  Eigen::Vector4d variables = Eigen::Vector4d::Zero();
  variables(kDensityIndex) = eulerEquation_.density(conservativeState);
  variables(kVelocityXIndex) = eulerEquation_.velocityX(conservativeState);
  variables(kVelocityYIndex) = eulerEquation_.velocityY(conservativeState);
  variables(kTemperatureIndex) = temperature(conservativeState);
  return variables;
}

Eigen::VectorXd CompressibleNavierStokesDiffusion2D::viscousFluxX(
    const Eigen::VectorXd& gradientVariables,
    const Eigen::VectorXd& gradientVariablesX,
    const Eigen::VectorXd& gradientVariablesY) const {
  validateGradientVectorSize(gradientVariables,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxX");
  validateGradientVectorSize(gradientVariablesX,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxX");
  validateGradientVectorSize(gradientVariablesY,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxX");

  const double velocityX = gradientVariables(kVelocityXIndex);
  const double velocityY = gradientVariables(kVelocityYIndex);
  const double velocityXx = gradientVariablesX(kVelocityXIndex);
  const double velocityYx = gradientVariablesX(kVelocityYIndex);
  const double temperatureX = gradientVariablesX(kTemperatureIndex);
  const double velocityXy = gradientVariablesY(kVelocityXIndex);
  const double velocityYy = gradientVariablesY(kVelocityYIndex);

  const double tau11 =
      dynamicViscosity_ * (4.0 * velocityXx - 2.0 * velocityYy) / 3.0;
  const double tau12 = dynamicViscosity_ * (velocityXy + velocityYx);

  Eigen::Vector4d flux = Eigen::Vector4d::Zero();
  flux(EulerEquation2D::kDensityIndex) = 0.0;
  flux(EulerEquation2D::kMomentumXIndex) = tau11;
  flux(EulerEquation2D::kMomentumYIndex) = tau12;
  flux(EulerEquation2D::kEnergyIndex) =
      velocityX * tau11 + velocityY * tau12 +
      thermalConductivity_ * temperatureX;
  return flux;
}

Eigen::VectorXd CompressibleNavierStokesDiffusion2D::viscousFluxY(
    const Eigen::VectorXd& gradientVariables,
    const Eigen::VectorXd& gradientVariablesX,
    const Eigen::VectorXd& gradientVariablesY) const {
  validateGradientVectorSize(gradientVariables,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxY");
  validateGradientVectorSize(gradientVariablesX,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxY");
  validateGradientVectorSize(gradientVariablesY,
                             "CompressibleNavierStokesDiffusion2D::viscousFluxY");

  const double velocityX = gradientVariables(kVelocityXIndex);
  const double velocityY = gradientVariables(kVelocityYIndex);
  const double velocityXx = gradientVariablesX(kVelocityXIndex);
  const double velocityYx = gradientVariablesX(kVelocityYIndex);
  const double velocityXy = gradientVariablesY(kVelocityXIndex);
  const double velocityYy = gradientVariablesY(kVelocityYIndex);
  const double temperatureY = gradientVariablesY(kTemperatureIndex);

  const double tau12 = dynamicViscosity_ * (velocityXy + velocityYx);
  const double tau22 =
      dynamicViscosity_ * (4.0 * velocityYy - 2.0 * velocityXx) / 3.0;

  Eigen::Vector4d flux = Eigen::Vector4d::Zero();
  flux(EulerEquation2D::kDensityIndex) = 0.0;
  flux(EulerEquation2D::kMomentumXIndex) = tau12;
  flux(EulerEquation2D::kMomentumYIndex) = tau22;
  flux(EulerEquation2D::kEnergyIndex) =
      velocityX * tau12 + velocityY * tau22 +
      thermalConductivity_ * temperatureY;
  return flux;
}

Eigen::VectorXd CompressibleNavierStokesDiffusion2D::normalViscousFlux(
    const Eigen::VectorXd& gradientVariables,
    const Eigen::VectorXd& gradientVariablesX,
    const Eigen::VectorXd& gradientVariablesY,
    const Eigen::Vector2d& normal) const {
  return normal(0) *
             viscousFluxX(gradientVariables, gradientVariablesX,
                          gradientVariablesY) +
         normal(1) *
             viscousFluxY(gradientVariables, gradientVariablesX,
                          gradientVariablesY);
}

double CompressibleNavierStokesDiffusion2D::maxDiffusivity(
    const Eigen::VectorXd& conservativeState) const {
  return maxDiffusivityFactor_ / eulerEquation_.density(conservativeState);
}

void CompressibleNavierStokesDiffusion2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  const auto* euler = dynamic_cast<const EulerEquation2D*>(&equation);
  if (euler == nullptr || euler->numVars() != numVars()) {
    throw std::invalid_argument(
        "CompressibleNavierStokesDiffusion2D requires EulerEquation2D.");
  }
  const double scale = std::max(1.0, std::abs(gamma()));
  if (std::abs(euler->gamma() - gamma()) >
      16.0 * std::numeric_limits<double>::epsilon() * scale) {
    throw std::invalid_argument(
        "CompressibleNavierStokesDiffusion2D gamma mismatch.");
  }
}

}  // namespace dgsem
