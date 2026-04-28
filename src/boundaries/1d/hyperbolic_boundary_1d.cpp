#include "dgsem/boundaries/1d/hyperbolic_boundary_1d.hpp"

#include "dgsem/equations/1d/equation_1d.hpp"

#include <stdexcept>
#include <utility>

namespace dgsem {

void PeriodicHyperbolicBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  (void)equation;
}

Eigen::VectorXd PeriodicHyperbolicBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  (void)equation;
  (void)faceGeometry;
  (void)interiorState;
  throw std::logic_error(
      "PeriodicHyperbolicBoundary1D does not define a standalone exterior state.");
}

DirichletHyperbolicBoundary1D::DirichletHyperbolicBoundary1D(Eigen::VectorXd leftState,
                                                             Eigen::VectorXd rightState)
    : leftState_(std::move(leftState)), rightState_(std::move(rightState)) {}

void DirichletHyperbolicBoundary1D::validateForEquation(
    const HyperbolicEquation1D& equation) const {
  if (leftState_.size() != equation.numVars() || rightState_.size() != equation.numVars()) {
    throw std::invalid_argument(
        "DirichletHyperbolicBoundary1D state size must match equation numVars.");
  }
}

Eigen::VectorXd DirichletHyperbolicBoundary1D::exteriorState(
    const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
    const Eigen::VectorXd& interiorState) const {
  if (interiorState.size() != equation.numVars()) {
    throw std::invalid_argument(
        "DirichletHyperbolicBoundary1D::exteriorState: interior state size mismatch.");
  }

  return faceGeometry.side == HyperbolicBoundarySide1D::Left ? leftState_ : rightState_;
}

}  // namespace dgsem
