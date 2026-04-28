#include "dgsem/equations/2d/equation_2d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {

Eigen::VectorXd HyperbolicEquation2D::normalFlux(const Eigen::VectorXd& state,
                                                 const Eigen::Vector2d& normal) const {
  return normal(0) * fluxX(state) + normal(1) * fluxY(state);
}

std::pair<double, double> HyperbolicEquation2D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  const double alpha = maxWaveSpeed(minusState, plusState, normal);
  return {-alpha, alpha};
}

LinearAdvectionEquation2D::LinearAdvectionEquation2D(Eigen::Vector2d velocity)
    : velocity_(std::move(velocity)) {}

Eigen::VectorXd LinearAdvectionEquation2D::fluxX(const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation2D::fluxX expects scalar state.");
  }

  Eigen::VectorXd flux(1);
  flux(0) = velocity_(0) * state(0);
  return flux;
}

Eigen::VectorXd LinearAdvectionEquation2D::fluxY(const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation2D::fluxY expects scalar state.");
  }

  Eigen::VectorXd flux(1);
  flux(0) = velocity_(1) * state(0);
  return flux;
}

double LinearAdvectionEquation2D::maxWaveSpeed(const Eigen::VectorXd& minusState,
                                               const Eigen::VectorXd& plusState,
                                               const Eigen::Vector2d& normal) const {
  if (minusState.size() != 1 || plusState.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation2D::maxWaveSpeed expects scalar states.");
  }

  return std::abs(normal.dot(velocity_));
}

std::pair<double, double> LinearAdvectionEquation2D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector2d& normal) const {
  if (minusState.size() != 1 || plusState.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation2D::waveSpeedBounds expects scalar states.");
  }

  const double lambda = normal.dot(velocity_);
  return {lambda, lambda};
}

}  // namespace dgsem
