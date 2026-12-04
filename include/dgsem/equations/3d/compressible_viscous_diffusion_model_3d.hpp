#pragma once

#include "dgsem/equations/3d/equation_3d.hpp"

namespace dgsem {

// Constitutive physics only; mesh differentiation and numerical traces belong
// to the parabolic operator. The density gradient may be unused by a model.
class CompressibleViscousDiffusionModel3D {
 public:
  virtual ~CompressibleViscousDiffusionModel3D() = default;
  virtual int numVars() const noexcept = 0;
  virtual int numGradientVars() const noexcept = 0;
  virtual std::string name() const = 0;
  virtual int densityGradientIndex() const noexcept { return -1; }
  virtual int velocityXGradientIndex() const noexcept = 0;
  virtual int velocityYGradientIndex() const noexcept = 0;
  virtual int velocityZGradientIndex() const noexcept = 0;
  virtual int temperatureGradientIndex() const noexcept = 0;
  virtual Eigen::VectorXd gradientVariables(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd viscousFluxX(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const = 0;
  virtual Eigen::VectorXd viscousFluxY(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const = 0;
  virtual Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz) const = 0;
  // Linear in normal, which need not have unit length (supports scaled normals).
  virtual Eigen::VectorXd normalViscousFlux(const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, const Eigen::Vector3d& normal) const;
  virtual double maxDiffusivity(const Eigen::VectorXd& state) const = 0;
  virtual void validateForEquation(const HyperbolicEquation3D& equation) const = 0;
};

}  // namespace dgsem
