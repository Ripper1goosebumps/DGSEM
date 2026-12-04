#include "dgsem/boundaries/3d/hyperbolic_boundary_3d.hpp"

#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"

#include <set>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateNonNullBoundary(
    const std::shared_ptr<HyperbolicBoundaryCondition3D>& boundary,
    const char* context) {
  if (!boundary) {
    throw std::invalid_argument(std::string(context) +
                                ": boundary pointer must be non-null.");
  }
}

}  // namespace

Eigen::VectorXd HyperbolicBoundaryCondition3D::numericalFlux(
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& defaultNumericalFlux,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  const Eigen::VectorXd exterior =
      exteriorState(equation, faceGeometry, interiorState, time);
  return defaultNumericalFlux.evaluate(
      equation, interiorState, exterior, faceGeometry.outwardNormal);
}

HyperbolicBoundaryRegistry3D::HyperbolicBoundaryRegistry3D(
    std::initializer_list<Entry> entries) {
  for (const Entry& entry : entries) {
    registerBoundary(entry.boundaryName, entry.boundary);
  }
}

HyperbolicBoundaryRegistry3D& HyperbolicBoundaryRegistry3D::registerBoundary(
    std::string boundaryName,
    std::shared_ptr<HyperbolicBoundaryCondition3D> boundary) {
  if (boundaryName.empty()) {
    throw std::invalid_argument(
        "HyperbolicBoundaryRegistry3D requires a non-empty boundary name.");
  }
  validateNonNullBoundary(boundary, "HyperbolicBoundaryRegistry3D");
  if (hasBoundaryName(boundaryName)) {
    throw std::invalid_argument(
        "Duplicate boundary name in HyperbolicBoundaryRegistry3D.");
  }
  entriesByName_.emplace(std::move(boundaryName), std::move(boundary));
  return *this;
}

bool HyperbolicBoundaryRegistry3D::hasBoundaryName(
    const std::string& boundaryName) const {
  return entriesByName_.find(boundaryName) != entriesByName_.end();
}

const HyperbolicBoundaryCondition3D&
HyperbolicBoundaryRegistry3D::boundaryForName(
    const std::string& boundaryName) const {
  const auto iterator = entriesByName_.find(boundaryName);
  if (iterator == entriesByName_.end()) {
    throw std::invalid_argument("No boundary registered for name '" +
                                boundaryName + "'.");
  }
  return *iterator->second;
}

void HyperbolicBoundaryRegistry3D::validateForEquation(
    const HyperbolicEquation3D& equation) const {
  std::set<const HyperbolicBoundaryCondition3D*> validated;
  for (const auto& namedEntry : entriesByName_) {
    const auto* boundary = namedEntry.second.get();
    if (validated.insert(boundary).second) {
      boundary->validateForEquation(equation);
    }
  }
}

Eigen::VectorXd HyperbolicBoundaryRegistry3D::exteriorState(
    const HyperbolicEquation3D& equation,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  if (faceGeometry.boundaryName.empty()) {
    throw std::invalid_argument("Boundary face has no boundary name.");
  }
  return boundaryForName(faceGeometry.boundaryName)
      .exteriorState(equation, faceGeometry, interiorState, time);
}

Eigen::VectorXd HyperbolicBoundaryRegistry3D::numericalFlux(
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& defaultNumericalFlux,
    const HyperbolicFaceGeometry3D& faceGeometry,
    const Eigen::VectorXd& interiorState, double time) const {
  if (faceGeometry.boundaryName.empty()) {
    throw std::invalid_argument("Boundary face has no boundary name.");
  }
  return boundaryForName(faceGeometry.boundaryName)
      .numericalFlux(equation, defaultNumericalFlux, faceGeometry,
                     interiorState, time);
}

}  // namespace dgsem
