#pragma once

#include <Eigen/Dense>

#include "dgsem/equations/2d/equation_2d.hpp"

namespace dgsem {

class EulerEquation2D final : public HyperbolicEquation2D {
 public:
  static constexpr int kDensityIndex = 0;
  static constexpr int kMomentumXIndex = 1;
  static constexpr int kMomentumYIndex = 2;
  static constexpr int kEnergyIndex = 3;

  explicit EulerEquation2D(double gamma);

  int numVars() const noexcept override { return 4; }
  std::string name() const override { return "Euler2D"; }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector2d& normal) const override;
  std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override;

  double gamma() const noexcept { return gamma_; }

  Eigen::Vector4d primitiveToConservative(double density, double velocityX,
                                          double velocityY,
                                          double pressure) const;
  Eigen::Vector4d conservativeToPrimitive(const Eigen::VectorXd& state) const;

  double density(const Eigen::VectorXd& state) const;
  double momentumX(const Eigen::VectorXd& state) const;
  double momentumY(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double velocityX(const Eigen::VectorXd& state) const;
  double velocityY(const Eigen::VectorXd& state) const;
  Eigen::Vector2d velocity(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double soundSpeed(const Eigen::VectorXd& state) const;
  double totalEnthalpy(const Eigen::VectorXd& state) const;
  double normalVelocity(const Eigen::VectorXd& state,
                        const Eigen::Vector2d& normal) const;

 private:
  void validateStateSize(const Eigen::VectorXd& state, const char* context) const;

  double gamma_ = 0.0;
};

}  // namespace dgsem
