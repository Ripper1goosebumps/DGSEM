#include "dgsem/operators/3d/adaptive_hyperbolic_parabolic_operator_3d.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace dgsem {
AdaptiveHyperbolicParabolicOperator3D::AdaptiveHyperbolicParabolicOperator3D(
    std::shared_ptr<AdaptiveBR1ParabolicOperator3D> p)
    : parabolic_(std::move(p)) {
  if (!parabolic_)
    throw std::invalid_argument("Adaptive NS requires a parabolic operator.");
}
AdaptiveHyperbolicParabolicOperator3D::AdaptiveHyperbolicParabolicOperator3D(
    std::shared_ptr<const AdaptiveDGSpatialOperator3D> h,
    std::shared_ptr<AdaptiveBR1ParabolicOperator3D> p)
    : AdaptiveHyperbolicParabolicOperator3D(std::move(p)) {
  if (h.get() != &hyperbolicOperator())
    throw std::invalid_argument(
        "Adaptive NS requires the identical immutable mesh/operator snapshot.");
}
const AdaptiveDGSpatialOperator3D&
AdaptiveHyperbolicParabolicOperator3D::hyperbolicOperator() const noexcept {
  return parabolic_->hyperbolicOperator();
}
const AdaptiveBR1ParabolicOperator3D&
AdaptiveHyperbolicParabolicOperator3D::parabolicOperator() const noexcept {
  return *parabolic_;
}
AdaptiveField3D AdaptiveHyperbolicParabolicOperator3D::computeRHS(
    const AdaptiveField3D& u, double t, AdaptiveRHSStatistics3D* stats) const {
  auto result = hyperbolicOperator().computeRHS(u, t, stats);
  result.values() += parabolic_->computeParabolicRHS(u, t).values();
  return result;
}
AdaptiveField3D AdaptiveHyperbolicParabolicOperator3D::computeHyperbolicRHS(
    const AdaptiveField3D& u, double t) const {
  return hyperbolicOperator().computeRHS(u, t);
}
AdaptiveField3D AdaptiveHyperbolicParabolicOperator3D::computeParabolicRHS(
    const AdaptiveField3D& u, double t,
    AdaptiveParabolicStatistics3D* stats) const {
  return parabolic_->computeParabolicRHS(u, t, stats);
}
double AdaptiveHyperbolicParabolicOperator3D::estimateHyperbolicDt(
    const AdaptiveField3D& u, double cfl) const {
  return hyperbolicOperator().estimateHyperbolicDt(u, cfl);
}
double AdaptiveHyperbolicParabolicOperator3D::estimateParabolicDt(
    const AdaptiveField3D& u, double cfl) const {
  return parabolic_->estimateParabolicDt(u, cfl);
}
double AdaptiveHyperbolicParabolicOperator3D::estimateHyperbolicParabolicDt(
    const AdaptiveField3D& u, double cfl, double cflV) const {
  const double h = estimateHyperbolicDt(u, cfl),
               v = estimateParabolicDt(u, cflV);
  return std::min(h, v);
}
} // namespace dgsem
