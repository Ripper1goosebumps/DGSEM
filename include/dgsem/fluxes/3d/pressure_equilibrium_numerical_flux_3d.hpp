#pragma once

#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"

#include <atomic>
#include <cstddef>

namespace dgsem {

// Conservative block only; theta is advanced through its own fluctuations.
class PressureEquilibriumRusanovFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  std::string name() const override { return "PressureEquilibriumRusanov3D"; }
  bool supportsNonconservativeEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd nonconservativeFluctuation(const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::Vector3d&) const override;
  Eigen::VectorXd evaluate(const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::Vector3d&) const override;
};

class PressureEquilibriumHLLCFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  std::string name() const override { return "PressureEquilibriumHLLC3D"; }
  bool supportsNonconservativeEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd nonconservativeFluctuation(const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::Vector3d&) const override;
  Eigen::VectorXd evaluate(const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::Vector3d&) const override;
  std::size_t fallbackCount() const noexcept { return fallbackCount_.load(std::memory_order_relaxed); }
  void resetFallbackCount() const noexcept { fallbackCount_.store(0,std::memory_order_relaxed); }
 private:
  Eigen::VectorXd fallback(const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::Vector3d&) const;
  mutable std::atomic<std::size_t> fallbackCount_{0};
};

}  // namespace dgsem
