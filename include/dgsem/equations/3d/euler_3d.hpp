#pragma once

#include "dgsem/equations/3d/equation_3d.hpp"

#include <Eigen/Dense>

namespace dgsem {

using EulerState3D = Eigen::Matrix<double, 5, 1>;

class EulerEquation3D final : public HyperbolicEquation3D {
 public:
  static constexpr int kDensityIndex = 0;
  static constexpr int kMomentumXIndex = 1;
  static constexpr int kMomentumYIndex = 2;
  static constexpr int kMomentumZIndex = 3;
  static constexpr int kEnergyIndex = 4;

  explicit EulerEquation3D(double gamma);

  int numVars() const noexcept override { return 5; }
  std::string name() const override { return "Euler3D"; }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxZ(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector3d& normal) const override;
  std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector3d& normal) const override;

  double gamma() const noexcept { return gamma_; }

  EulerState3D primitiveToConservative(double density, double velocityX,
                                       double velocityY, double velocityZ,
                                       double pressure) const;
  EulerState3D conservativeToPrimitive(const Eigen::VectorXd& state) const;

  double density(const Eigen::VectorXd& state) const;
  double momentumX(const Eigen::VectorXd& state) const;
  double momentumY(const Eigen::VectorXd& state) const;
  double momentumZ(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double velocityX(const Eigen::VectorXd& state) const;
  double velocityY(const Eigen::VectorXd& state) const;
  double velocityZ(const Eigen::VectorXd& state) const;
  Eigen::Vector3d velocity(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double soundSpeed(const Eigen::VectorXd& state) const;
  double totalEnthalpy(const Eigen::VectorXd& state) const;
  double normalVelocity(const Eigen::VectorXd& state,
                        const Eigen::Vector3d& normal) const;

 private:
  void validateStateSize(const Eigen::VectorXd& state,
                         const char* context) const;

  double gamma_ = 0.0;
};

}  // namespace dgsem
