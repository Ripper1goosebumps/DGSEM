#pragma once

#include "dgsem/equations/2d/equation_2d.hpp"

#include <Eigen/Dense>

#include <string>
#include <utility>

namespace dgsem {

// Calorically-perfect multicomponent Euler equations using the same state
// ordering as Trixi.jl:
//   (rho*u, rho*v, rho*E, rho_1, ..., rho_N).
// The mixture temperature follows rho*e = T sum_k rho_k c_v,k and
// p = T sum_k rho_k R_k.
class MulticomponentEulerEquation2D final : public HyperbolicEquation2D {
 public:
  static constexpr int kMomentumXIndex = 0;
  static constexpr int kMomentumYIndex = 1;
  static constexpr int kEnergyIndex = 2;
  static constexpr int kFirstPartialDensityIndex = 3;

  MulticomponentEulerEquation2D(Eigen::VectorXd gammas,
                                Eigen::VectorXd gasConstants);

  int numVars() const noexcept override { return numComponents() + 3; }
  int numComponents() const noexcept {
    return static_cast<int>(gammas_.size());
  }
  std::string name() const override {
    return "MulticomponentEuler2D";
  }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector2d& normal) const override;
  std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override;

  const Eigen::VectorXd& gammas() const noexcept { return gammas_; }
  const Eigen::VectorXd& gasConstants() const noexcept {
    return gasConstants_;
  }
  const Eigen::VectorXd& heatCapacitiesCv() const noexcept { return cv_; }
  const Eigen::VectorXd& heatCapacitiesCp() const noexcept { return cp_; }

  int partialDensityIndex(int component) const;
  Eigen::VectorXd primitiveToConservative(
      double velocityX, double velocityY, double pressure,
      const Eigen::VectorXd& partialDensities) const;
  // Returns (u, v, p, rho_1, ..., rho_N).
  Eigen::VectorXd conservativeToPrimitive(
      const Eigen::VectorXd& state) const;

  double partialDensity(const Eigen::VectorXd& state,
                        int component) const;
  Eigen::VectorXd partialDensities(const Eigen::VectorXd& state) const;
  double density(const Eigen::VectorXd& state) const;
  double momentumX(const Eigen::VectorXd& state) const;
  double momentumY(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double velocityX(const Eigen::VectorXd& state) const;
  double velocityY(const Eigen::VectorXd& state) const;
  Eigen::Vector2d velocity(const Eigen::VectorXd& state) const;
  double internalEnergyDensity(const Eigen::VectorXd& state) const;
  double temperature(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double totalGamma(const Eigen::VectorXd& state) const;
  double soundSpeed(const Eigen::VectorXd& state) const;
  double normalVelocity(const Eigen::VectorXd& state,
                        const Eigen::Vector2d& normal) const;

  bool isAdmissible(const Eigen::VectorXd& state,
                    double partialDensityFloor,
                    double pressureFloor) const noexcept;

 private:
  void validateStateSize(const Eigen::VectorXd& state,
                         const char* context) const;
  void validatePartialDensities(
      const Eigen::VectorXd& partialDensities,
      const char* context) const;

  Eigen::VectorXd gammas_;
  Eigen::VectorXd gasConstants_;
  Eigen::VectorXd cv_;
  Eigen::VectorXd cp_;
};

}  // namespace dgsem
