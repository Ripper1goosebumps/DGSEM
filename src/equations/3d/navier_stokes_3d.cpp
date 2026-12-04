#include "dgsem/equations/3d/navier_stokes_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {

Eigen::VectorXd CompressibleViscousDiffusionModel3D::normalViscousFlux(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
    const Eigen::VectorXd& wy, const Eigen::VectorXd& wz,
    const Eigen::Vector3d& normal) const {
  if (!normal.allFinite()) {
    throw std::invalid_argument("normalViscousFlux: normal must be finite.");
  }
  return normal.x() * viscousFluxX(w, wx, wy, wz) +
         normal.y() * viscousFluxY(w, wx, wy, wz) +
         normal.z() * viscousFluxZ(w, wx, wy, wz);
}

CompressibleNavierStokesDiffusion3D::CompressibleNavierStokesDiffusion3D(
    EulerEquation3D equation, double dynamicViscosity, double prandtl)
    : equation_(std::move(equation)), mu_(dynamicViscosity), prandtl_(prandtl),
      kappa_(0.0) {
  if (!std::isfinite(mu_) || mu_ < 0.0 || !std::isfinite(prandtl_) ||
      prandtl_ <= 0.0) {
    throw std::invalid_argument("NavierStokes3D: require finite mu >= 0 and Pr > 0.");
  }
  kappa_ = mu_ * (equation_.gamma() / (equation_.gamma() - 1.0)) / prandtl_;
  if (!std::isfinite(kappa_)) {
    throw std::invalid_argument("NavierStokes3D: thermal conductivity overflow.");
  }
}

Eigen::VectorXd CompressibleNavierStokesDiffusion3D::gradientVariables(
    const Eigen::VectorXd& state) const {
  EulerState3D w = equation_.conservativeToPrimitive(state);
  w(4) /= w(0);  // T = p/rho for R=1, not pressure.
  if (!w.allFinite() || w(4) <= 0.0) {
    throw std::invalid_argument("NavierStokes3D: invalid primitive temperature.");
  }
  return w;
}

Eigen::Matrix<double, 5, 3> CompressibleNavierStokesDiffusion3D::fluxes(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
    const Eigen::VectorXd& wy, const Eigen::VectorXd& wz) const {
  if (w.size() != 5 || wx.size() != 5 || wy.size() != 5 || wz.size() != 5 ||
      !w.allFinite() || !wx.allFinite() || !wy.allFinite() || !wz.allFinite() ||
      w(0) <= 0.0 || w(4) <= 0.0) {
    throw std::invalid_argument("NavierStokes3D: invalid gradient variables/derivatives.");
  }
  Eigen::Matrix3d gradVelocity;
  gradVelocity.col(0) = wx.segment<3>(1);
  gradVelocity.col(1) = wy.segment<3>(1);
  gradVelocity.col(2) = wz.segment<3>(1);
  const Eigen::Matrix3d stress = mu_ *
      (gradVelocity + gradVelocity.transpose() -
       (2.0 / 3.0) * gradVelocity.trace() * Eigen::Matrix3d::Identity());
  Eigen::Matrix<double, 5, 3> flux = Eigen::Matrix<double, 5, 3>::Zero();
  flux.block<3, 3>(1, 0) = stress;
  flux.row(4) = w.segment<3>(1).transpose() * stress;
  flux(4, 0) += kappa_ * wx(4);
  flux(4, 1) += kappa_ * wy(4);
  flux(4, 2) += kappa_ * wz(4);
  if (!flux.allFinite()) {
    throw std::overflow_error("NavierStokes3D: non-finite viscous flux.");
  }
  return flux;
}

Eigen::VectorXd CompressibleNavierStokesDiffusion3D::viscousFluxX(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
    const Eigen::VectorXd& wy, const Eigen::VectorXd& wz) const {
  return fluxes(w, wx, wy, wz).col(0);
}
Eigen::VectorXd CompressibleNavierStokesDiffusion3D::viscousFluxY(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
    const Eigen::VectorXd& wy, const Eigen::VectorXd& wz) const {
  return fluxes(w, wx, wy, wz).col(1);
}
Eigen::VectorXd CompressibleNavierStokesDiffusion3D::viscousFluxZ(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
    const Eigen::VectorXd& wy, const Eigen::VectorXd& wz) const {
  return fluxes(w, wx, wy, wz).col(2);
}

double CompressibleNavierStokesDiffusion3D::maxDiffusivity(
    const Eigen::VectorXd& state) const {
  const double rho = gradientVariables(state)(0);
  if (mu_ == 0.0) return 0.0;
  // Thermal diffusivity kappa/(rho*c_v) = gamma*mu/(rho*Pr), as in Trixi.
  const double value = (mu_ / rho) * std::max(4.0 / 3.0, equation_.gamma() / prandtl_);
  if (!std::isfinite(value)) {
    throw std::overflow_error("NavierStokes3D: non-finite diffusivity.");
  }
  return value;
}

Eigen::VectorXd CompressibleNavierStokesDiffusion3D::normalViscousFlux(
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz, const Eigen::Vector3d& normal) const {
  if (!normal.allFinite()) {
    throw std::invalid_argument("NavierStokes3D: normal must be finite.");
  }
  const EulerState3D value = fluxes(w, wx, wy, wz) * normal;
  if (!value.allFinite()) {
    throw std::overflow_error("NavierStokes3D: non-finite normal viscous flux.");
  }
  return value;
}

void CompressibleNavierStokesDiffusion3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  const auto* euler = dynamic_cast<const EulerEquation3D*>(&equation);
  if (!euler || euler->gamma() != equation_.gamma()) {
    throw std::invalid_argument("NavierStokes3D: requires Euler3D with matching gamma.");
  }
}

}  // namespace dgsem
