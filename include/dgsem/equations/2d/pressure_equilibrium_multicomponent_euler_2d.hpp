#pragma once

#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/equations/2d/nonconservative_equation_2d.hpp"

#include <Eigen/Dense>

#include <string>
#include <utility>

namespace dgsem {

enum class PressureEquilibriumThetaInterfaceSpeed2D {
  kArithmeticMean,
  kHLLCContact,
};

// Fixed-grid, inviscid pressure-equilibrium multicomponent Euler model.
//
// State ordering:
//   (rho*u, rho*v, rho*E, rho_1, ..., rho_N, theta),
//   theta = 1 / (gamma - 1).
//
// The first N+3 equations are conservative. The final equation is
//
//   partial_t theta + u dot grad(theta) = 0.
//
// Consequently the theta entries of fluxX/fluxY are deliberately zero. The
// equation-specific volume integral and nonconservative interface
// fluctuations discretize the advective theta equation directly. This keeps
// a constant theta exactly constant even across a velocity discontinuity.
class PressureEquilibriumMulticomponentEulerEquation2D final
    : public HyperbolicEquation2D,
      public NonconservativeEquation2D {
 public:
  static constexpr int kMomentumXIndex = 0;
  static constexpr int kMomentumYIndex = 1;
  static constexpr int kEnergyIndex = 2;
  static constexpr int kFirstPartialDensityIndex = 3;

  PressureEquilibriumMulticomponentEulerEquation2D(
      Eigen::VectorXd gammas, Eigen::VectorXd gasConstants,
      PressureEquilibriumThetaInterfaceSpeed2D thetaInterfaceSpeed =
          PressureEquilibriumThetaInterfaceSpeed2D::kArithmeticMean);

  int numVars() const noexcept override { return numComponents() + 4; }
  int numComponents() const noexcept {
    return static_cast<int>(gammas_.size());
  }
  int thetaIndex() const noexcept { return numComponents() + 3; }
  std::string name() const override {
    return "PressureEquilibriumMulticomponentEuler2D";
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

  Eigen::VectorXd nonconservativeInterfaceFluctuation(
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& minusOutwardNormal) const override;

  PressureEquilibriumThetaInterfaceSpeed2D thetaInterfaceSpeed() const
      noexcept {
    return thetaInterfaceSpeed_;
  }
  bool tryHLLCContactWaveSpeed(
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal,
      double& contactSpeed) const;

  const Eigen::VectorXd& gammas() const noexcept { return gammas_; }
  const Eigen::VectorXd& gasConstants() const noexcept {
    return gasConstants_;
  }
  const Eigen::VectorXd& heatCapacitiesCv() const noexcept { return cv_; }
  const Eigen::VectorXd& heatCapacitiesCp() const noexcept { return cp_; }

  int partialDensityIndex(int component) const;
  double thermodynamicTheta(
      const Eigen::VectorXd& partialDensities) const;
  Eigen::VectorXd primitiveToConservative(
      double velocityX, double velocityY, double pressure,
      const Eigen::VectorXd& partialDensities) const;
  Eigen::VectorXd primitiveToConservativeWithTheta(
      double velocityX, double velocityY, double pressure,
      const Eigen::VectorXd& partialDensities, double theta) const;
  // Returns (u, v, p_theta, rho_1, ..., rho_N, theta).
  Eigen::VectorXd conservativeToPrimitive(
      const Eigen::VectorXd& state) const;

  double partialDensity(const Eigen::VectorXd& state,
                        int component) const;
  Eigen::VectorXd partialDensities(const Eigen::VectorXd& state) const;
  double density(const Eigen::VectorXd& state) const;
  double momentumX(const Eigen::VectorXd& state) const;
  double momentumY(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double theta(const Eigen::VectorXd& state) const;
  double velocityX(const Eigen::VectorXd& state) const;
  double velocityY(const Eigen::VectorXd& state) const;
  Eigen::Vector2d velocity(const Eigen::VectorXd& state) const;
  double internalEnergyDensity(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double temperature(const Eigen::VectorXd& state) const;
  double equationOfStatePressure(const Eigen::VectorXd& state) const;
  double pressureClosureMismatch(const Eigen::VectorXd& state) const;
  double mixtureGamma(const Eigen::VectorXd& state) const;
  double soundSpeed(const Eigen::VectorXd& state) const;
  double normalVelocity(const Eigen::VectorXd& state,
                        const Eigen::Vector2d& normal) const;

  bool isAdmissible(const Eigen::VectorXd& state,
                    double partialDensityFloor,
                    double pressureFloor,
                    double thetaFloor = 1.0e-12,
                    double densityFloor = 0.0) const noexcept;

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
  PressureEquilibriumThetaInterfaceSpeed2D thetaInterfaceSpeed_ =
      PressureEquilibriumThetaInterfaceSpeed2D::kArithmeticMean;
};

}  // namespace dgsem
