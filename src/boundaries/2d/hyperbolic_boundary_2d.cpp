#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"

#include "dgsem/equations/2d/equation_2d.hpp"

#include <array>
#include <stdexcept>

namespace dgsem {

namespace {

void validateNonNullBoundary(const std::shared_ptr<HyperbolicBoundaryCondition2D>& boundary,
                             const char* context) {
  if (!boundary) {
    throw std::invalid_argument(std::string(context) + ": boundary pointer must be non-null.");
  }
  if (boundary->isPeriodic()) {
    throw std::invalid_argument(
        std::string(context) +
        ": periodic delegates are not supported inside TaggedHyperbolicBoundary2D.");
  }
}

}  // namespace

TaggedHyperbolicBoundary2D::TaggedHyperbolicBoundary2D(
    std::shared_ptr<HyperbolicBoundaryCondition2D> leftBoundary,
    std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary,
    std::shared_ptr<HyperbolicBoundaryCondition2D> bottomBoundary,
    std::shared_ptr<HyperbolicBoundaryCondition2D> topBoundary)
    : leftBoundary_(std::move(leftBoundary)),
      rightBoundary_(std::move(rightBoundary)),
      bottomBoundary_(std::move(bottomBoundary)),
      topBoundary_(std::move(topBoundary)) {
  validateNonNullBoundary(leftBoundary_, "TaggedHyperbolicBoundary2D(left)");
  validateNonNullBoundary(rightBoundary_, "TaggedHyperbolicBoundary2D(right)");
  validateNonNullBoundary(bottomBoundary_, "TaggedHyperbolicBoundary2D(bottom)");
  validateNonNullBoundary(topBoundary_, "TaggedHyperbolicBoundary2D(top)");
}

const HyperbolicBoundaryCondition2D& TaggedHyperbolicBoundary2D::boundaryForTag(
    Mesh2D::BoundaryTag boundaryTag) const {
  switch (boundaryTag) {
    case Mesh2D::kLeftBoundary:
      return *leftBoundary_;
    case Mesh2D::kRightBoundary:
      return *rightBoundary_;
    case Mesh2D::kBottomBoundary:
      return *bottomBoundary_;
    case Mesh2D::kTopBoundary:
      return *topBoundary_;
    default:
      throw std::invalid_argument(
          "TaggedHyperbolicBoundary2D requires a physical boundary tag.");
  }
}

void TaggedHyperbolicBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  std::array<const HyperbolicBoundaryCondition2D*, 4> boundaries = {
      leftBoundary_.get(), rightBoundary_.get(), bottomBoundary_.get(), topBoundary_.get()};
  for (const auto* boundary : boundaries) {
    boundary->validateForEquation(equation);
  }
}

Eigen::VectorXd TaggedHyperbolicBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  return boundaryForTag(faceGeometry.boundaryTag)
      .exteriorState(equation, faceGeometry, interiorState, time);
}

void PeriodicHyperbolicBoundary2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  if (equation.numVars() < 1) {
    throw std::invalid_argument(
        "PeriodicHyperbolicBoundary2D requires equation.numVars() >= 1.");
  }
}

Eigen::VectorXd PeriodicHyperbolicBoundary2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  (void)equation;
  (void)faceGeometry;
  (void)time;
  return interiorState;
}

}  // namespace dgsem
