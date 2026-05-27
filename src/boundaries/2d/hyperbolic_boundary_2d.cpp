#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"

#include "dgsem/equations/2d/equation_2d.hpp"

#include <set>
#include <stdexcept>
#include <utility>

namespace dgsem {

namespace {

void validateNonNullBoundary(const std::shared_ptr<HyperbolicBoundaryCondition2D>& boundary,
                             const char* context) {
  if (!boundary) {
    throw std::invalid_argument(std::string(context) + ": boundary pointer must be non-null.");
  }
}

}  // namespace

HyperbolicBoundaryRegistry2D::HyperbolicBoundaryRegistry2D(
    std::initializer_list<Entry> entries) {
  for (const Entry& entry : entries) {
    registerBoundary(entry.boundaryName, entry.boundary);
  }
}

HyperbolicBoundaryRegistry2D& HyperbolicBoundaryRegistry2D::registerBoundary(
    std::string boundaryName,
    std::shared_ptr<HyperbolicBoundaryCondition2D> boundary) {
  if (boundaryName.empty()) {
    throw std::invalid_argument(
        "HyperbolicBoundaryRegistry2D requires a non-empty boundary name.");
  }
  validateNonNullBoundary(boundary, "HyperbolicBoundaryRegistry2D");
  if (hasBoundaryName(boundaryName)) {
    throw std::invalid_argument("Duplicate boundary name in HyperbolicBoundaryRegistry2D.");
  }
  entriesByName_.emplace(std::move(boundaryName), std::move(boundary));
  return *this;
}

bool HyperbolicBoundaryRegistry2D::hasBoundaryName(
    const std::string& boundaryName) const {
  return entriesByName_.find(boundaryName) != entriesByName_.end();
}

const HyperbolicBoundaryCondition2D& HyperbolicBoundaryRegistry2D::boundaryForName(
    const std::string& boundaryName) const {
  const auto it = entriesByName_.find(boundaryName);
  if (it == entriesByName_.end()) {
    throw std::invalid_argument("No boundary registered for name '" + boundaryName + "'.");
  }
  return *it->second;
}

void HyperbolicBoundaryRegistry2D::validateForEquation(
    const HyperbolicEquation2D& equation) const {
  std::set<const HyperbolicBoundaryCondition2D*> validated;
  for (const auto& namedEntry : entriesByName_) {
    const auto* boundary = namedEntry.second.get();
    if (validated.insert(boundary).second) {
      boundary->validateForEquation(equation);
    }
  }
}

Eigen::VectorXd HyperbolicBoundaryRegistry2D::exteriorState(
    const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  if (faceGeometry.boundaryName.empty()) {
    throw std::invalid_argument("Boundary face has no boundary name.");
  }

  return boundaryForName(faceGeometry.boundaryName)
      .exteriorState(equation, faceGeometry, interiorState, time);
}

}  // namespace dgsem
