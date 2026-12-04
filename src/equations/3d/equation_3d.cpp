#include "dgsem/equations/3d/equation_3d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {

void validateScalarStates(const Eigen::VectorXd& minusState,
                          const Eigen::VectorXd& plusState,
                          const char* context) {
  if (minusState.size() != 1 || plusState.size() != 1) {
    throw std::invalid_argument(std::string(context) +
                                ": expects scalar states.");
  }
}

void validateNormal(const Eigen::Vector3d& normal, const char* context) {
  if (!normal.allFinite()) {
    throw std::invalid_argument(std::string(context) +
                                ": normal must be finite.");
  }
}

}  // namespace

Eigen::VectorXd HyperbolicEquation3D::normalFlux(
    const Eigen::VectorXd& state, const Eigen::Vector3d& normal) const {
  validateNormal(normal, "HyperbolicEquation3D::normalFlux");
  return normal(0) * fluxX(state) + normal(1) * fluxY(state) +
         normal(2) * fluxZ(state);
}

std::pair<double, double> HyperbolicEquation3D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  const double alpha = maxWaveSpeed(minusState, plusState, normal);
  return {-alpha, alpha};
}

LinearAdvectionEquation3D::LinearAdvectionEquation3D(
    Eigen::Vector3d velocity)
    : velocity_(std::move(velocity)) {
  if (!velocity_.allFinite()) {
    throw std::invalid_argument(
        "LinearAdvectionEquation3D: velocity must be finite.");
  }
}

Eigen::VectorXd LinearAdvectionEquation3D::fluxX(
    const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation3D::fluxX expects scalar state.");
  }
  Eigen::VectorXd flux(1);
  flux(0) = velocity_(0) * state(0);
  return flux;
}

Eigen::VectorXd LinearAdvectionEquation3D::fluxY(
    const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation3D::fluxY expects scalar state.");
  }
  Eigen::VectorXd flux(1);
  flux(0) = velocity_(1) * state(0);
  return flux;
}

Eigen::VectorXd LinearAdvectionEquation3D::fluxZ(
    const Eigen::VectorXd& state) const {
  if (state.size() != 1) {
    throw std::invalid_argument(
        "LinearAdvectionEquation3D::fluxZ expects scalar state.");
  }
  Eigen::VectorXd flux(1);
  flux(0) = velocity_(2) * state(0);
  return flux;
}

double LinearAdvectionEquation3D::maxWaveSpeed(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateScalarStates(minusState, plusState,
                       "LinearAdvectionEquation3D::maxWaveSpeed");
  validateNormal(normal, "LinearAdvectionEquation3D::maxWaveSpeed");
  return std::abs(normal.dot(velocity_));
}

std::pair<double, double> LinearAdvectionEquation3D::waveSpeedBounds(
    const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
    const Eigen::Vector3d& normal) const {
  validateScalarStates(minusState, plusState,
                       "LinearAdvectionEquation3D::waveSpeedBounds");
  validateNormal(normal, "LinearAdvectionEquation3D::waveSpeedBounds");
  const double lambda = normal.dot(velocity_);
  return {lambda, lambda};
}

}  // namespace dgsem
