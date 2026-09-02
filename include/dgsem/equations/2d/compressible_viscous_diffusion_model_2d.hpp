#pragma once

#include "dgsem/equations/2d/equation_2d.hpp"

#include <Eigen/Dense>

#include <string>

namespace dgsem {

// Common constitutive interface used by the fixed-grid and adaptive
// parabolic operators. Gradient variables are model-defined primitive
// variables. Their velocity and temperature indices are exposed so generic
// viscous boundary conditions do not depend on a concrete equation layout.
class CompressibleViscousDiffusionModel2D {
 public:
  virtual ~CompressibleViscousDiffusionModel2D() = default;

  virtual int numVars() const noexcept = 0;
  virtual int numGradientVars() const noexcept = 0;
  virtual std::string name() const = 0;

  // Returns -1 when density is not one of the gradient variables.
  virtual int densityGradientIndex() const noexcept { return -1; }
  virtual int velocityXGradientIndex() const noexcept = 0;
  virtual int velocityYGradientIndex() const noexcept = 0;
  virtual int temperatureGradientIndex() const noexcept = 0;

  virtual Eigen::VectorXd gradientVariables(
      const Eigen::VectorXd& conservativeState) const = 0;

  virtual Eigen::VectorXd viscousFluxX(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY) const = 0;
  virtual Eigen::VectorXd viscousFluxY(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY) const = 0;
  virtual Eigen::VectorXd normalViscousFlux(
      const Eigen::VectorXd& gradientVariables,
      const Eigen::VectorXd& gradientVariablesX,
      const Eigen::VectorXd& gradientVariablesY,
      const Eigen::Vector2d& normal) const = 0;

  virtual double maxDiffusivity(
      const Eigen::VectorXd& conservativeState) const = 0;

  // Throws when this constitutive model and the supplied hyperbolic equation
  // do not describe the same state layout and thermodynamic parameters.
  virtual void validateForEquation(
      const HyperbolicEquation2D& equation) const = 0;
};

}  // namespace dgsem
