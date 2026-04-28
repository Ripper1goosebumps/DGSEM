#pragma once

#include <Eigen/Dense>

#include "dgsem/equations/1d/equation_1d.hpp"

namespace dgsem {

class EulerEquation1D final : public HyperbolicEquation1D {
 public:
  static constexpr int kDensityIndex = 0;
  static constexpr int kMomentumIndex = 1;
  static constexpr int kEnergyIndex = 2;

  explicit EulerEquation1D(double gamma);

  int numVars() const noexcept override { return 3; }
  std::string name() const override { return "Euler1D"; }

  Eigen::VectorXd flux(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& left,
                      const Eigen::VectorXd& right) const override;
  std::pair<double, double> waveSpeedBounds(const Eigen::VectorXd& minusState,
                                            const Eigen::VectorXd& plusState,
                                            double normal) const override;

  double gamma() const noexcept { return gamma_; }

  Eigen::Vector3d primitiveToConservative(double density, double velocity,
                                          double pressure) const;
  Eigen::Vector3d conservativeToPrimitive(const Eigen::VectorXd& state) const;

  double density(const Eigen::VectorXd& state) const;
  double momentum(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double velocity(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double soundSpeed(const Eigen::VectorXd& state) const;
  double totalEnthalpy(const Eigen::VectorXd& state) const;

 private:
  void validateStateSize(const Eigen::VectorXd& state, const char* context) const;
  double gamma_ = 0.0;
};

}  // namespace dgsem
