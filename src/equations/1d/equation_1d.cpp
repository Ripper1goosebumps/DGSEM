#include "dgsem/equations/1d/equation_1d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {

Eigen::VectorXd HyperbolicEquation1D::normalFlux(const Eigen::VectorXd& state,
                                                 double normal) const {
  return normal * flux(state);
}

double HyperbolicEquation1D::maxWaveSpeed(const Eigen::VectorXd& minusState,
                                          const Eigen::VectorXd& plusState,
                                          double normal) const {
  return std::abs(normal) * maxWaveSpeed(minusState, plusState);
}

std::pair<double, double> HyperbolicEquation1D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    double normal) const {
  const double alpha = maxWaveSpeed(minusState, plusState, normal);
  return {-alpha, alpha};
}

LinearAdvectionEquation::LinearAdvectionEquation(double speed) : speed_(speed) {}

Eigen::VectorXd LinearAdvectionEquation::flux(const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument("LinearAdvectionEquation::flux expects scalar state.");
  }

  Eigen::VectorXd f(1);
  f(0) = speed_ * state(0);
  return f;
}

double LinearAdvectionEquation::maxWaveSpeed(const Eigen::VectorXd& left,
                                              const Eigen::VectorXd& right) const {
  if (left.size() != 1 || right.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation::maxWaveSpeed expects scalar states.");
  }
  return std::abs(speed_);
}

std::pair<double, double> LinearAdvectionEquation::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    double normal) const {
  if (minusState.size() != 1 || plusState.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation::waveSpeedBounds expects scalar states.");
  }

  const double lambda = normal * speed_;
  return {lambda, lambda};
}

HeatConductionEquation1D::HeatConductionEquation1D(double conductivity)
    : conductivity_(conductivity) {
  if (conductivity_ < 0.0) {
    throw std::invalid_argument(
        "HeatConductionEquation1D: conductivity must be non-negative.");
  }
}

Eigen::VectorXd HeatConductionEquation1D::diffusiveFlux(
    const Eigen::VectorXd& state, const Eigen::VectorXd& gradient) const {
  if (state.size() != 1 || gradient.size() != 1) {
    throw std::invalid_argument(
        "HeatConductionEquation1D::diffusiveFlux expects scalar state and gradient.");
  }

  Eigen::VectorXd q(1);
  q(0) = -conductivity_ * gradient(0);
  return q;
}

double HeatConductionEquation1D::maxDiffusivity(
    const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "HeatConductionEquation1D::maxDiffusivity expects scalar state.");
  }
  return conductivity_;
}

}  // namespace dgsem
