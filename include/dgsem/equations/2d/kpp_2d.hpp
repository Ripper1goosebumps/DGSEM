#pragma once

#include "dgsem/equations/2d/equation_2d.hpp"

namespace dgsem {

// Two-dimensional Kurganov--Petrova--Popov scalar conservation law
//
//   u_t + d_x sin(u) + d_y cos(u) = 0.
//
// The square entropy S(u) = u^2 / 2 is used by the entropy-conservative
// two-point flux implemented in KPPEntropyConservativeFlux2D.
class KPPEquation2D final : public HyperbolicEquation2D {
 public:
  int numVars() const noexcept override { return 1; }
  std::string name() const override { return "KPPEquation2D"; }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector2d& normal) const override;
  std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override;

  double entropy(const Eigen::VectorXd& state) const;
};

}  // namespace dgsem
