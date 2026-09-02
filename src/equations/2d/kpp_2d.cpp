#include "dgsem/equations/2d/kpp_2d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

void requireScalarState(const Eigen::VectorXd& state,
                        const char* context) {
  if (state.size() != 1 || !std::isfinite(state(0))) {
    throw std::invalid_argument(std::string(context) +
                                " expects one finite scalar state.");
  }
}

void requireScalarStates(const Eigen::VectorXd& minusState,
                         const Eigen::VectorXd& plusState,
                         const char* context) {
  requireScalarState(minusState, context);
  requireScalarState(plusState, context);
}

}  // namespace

Eigen::VectorXd KPPEquation2D::fluxX(
    const Eigen::VectorXd& state) const {
  requireScalarState(state, "KPPEquation2D::fluxX");
  Eigen::VectorXd flux(1);
  flux(0) = std::sin(state(0));
  return flux;
}

Eigen::VectorXd KPPEquation2D::fluxY(
    const Eigen::VectorXd& state) const {
  requireScalarState(state, "KPPEquation2D::fluxY");
  Eigen::VectorXd flux(1);
  flux(0) = std::cos(state(0));
  return flux;
}

double KPPEquation2D::maxWaveSpeed(
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  requireScalarStates(minusState, plusState,
                      "KPPEquation2D::maxWaveSpeed");
  if (!normal.allFinite()) {
    throw std::invalid_argument(
        "KPPEquation2D::maxWaveSpeed expects a finite normal.");
  }

  // Match the paper's Trixi v0.15.8 setup: the global scalar bound
  // |f'(u)| <= 1 is projected onto the supplied (possibly metric-scaled)
  // normal, yielding ||normal||_2.
  return normal.norm();
}

std::pair<double, double> KPPEquation2D::waveSpeedBounds(
    const Eigen::VectorXd& minusState,
    const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const double speed =
      maxWaveSpeed(minusState, plusState, normal);
  return {-speed, speed};
}

double KPPEquation2D::entropy(const Eigen::VectorXd& state) const {
  requireScalarState(state, "KPPEquation2D::entropy");
  return 0.5 * state(0) * state(0);
}

}  // namespace dgsem
