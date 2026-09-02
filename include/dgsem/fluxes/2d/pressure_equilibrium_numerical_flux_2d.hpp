#pragma once

#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"

#include <atomic>
#include <cstddef>

namespace dgsem {

// Local Lax--Friedrichs flux for the conservative block of the
// pressure-equilibrium model. The nonconservative theta component is zero;
// theta is coupled across faces by NonconservativeEquation2D fluctuations.
class PressureEquilibriumRusanovFlux2D final
    : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override {
    return "PressureEquilibriumRusanov";
  }

  Eigen::VectorXd evaluate(
      const HyperbolicEquation2D& equation,
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override;
};

// Contact-resolving HLLC flux for the conservative block. Partial densities
// use the material-wave star-state scaling, while theta remains in the
// separate nonconservative fluctuation operator. Invalid star states fall
// back to PressureEquilibriumRusanovFlux2D.
class PressureEquilibriumHLLCFlux2D final
    : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override {
    return "PressureEquilibriumHLLC";
  }

  Eigen::VectorXd evaluate(
      const HyperbolicEquation2D& equation,
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override;

  std::size_t fallbackCount() const noexcept {
    return fallbackCount_.load(std::memory_order_relaxed);
  }
  void resetFallbackCount() noexcept {
    fallbackCount_.store(0, std::memory_order_relaxed);
  }

 private:
  Eigen::VectorXd evaluateFallback(
      const HyperbolicEquation2D& equation,
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const;

  mutable std::atomic<std::size_t> fallbackCount_{0};
};

}  // namespace dgsem
