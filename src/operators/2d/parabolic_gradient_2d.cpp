#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {

ParabolicGradient2D::ParabolicGradient2D(int numGradientVars,
                                         int numNodesPerElement,
                                         int numElements)
    : dWdx_(numGradientVars, numNodesPerElement, numElements),
      dWdy_(numGradientVars, numNodesPerElement, numElements) {}

ParabolicGradient2D::ParabolicGradient2D(Field2D dWdx, Field2D dWdy)
    : dWdx_(std::move(dWdx)), dWdy_(std::move(dWdy)) {
  validateInternalShape("ParabolicGradient2D");
}

void ParabolicGradient2D::validateInternalShape(const char* context) const {
  if (dWdx_.empty() && dWdy_.empty()) {
    return;
  }
  if (dWdx_.empty() || dWdy_.empty()) {
    throw std::invalid_argument(
        std::string(context) +
        ": dWdx and dWdy must both be empty or both be initialized.");
  }
  dWdx_.assertCompatible(dWdy_, context);
}

void ParabolicGradient2D::setZero() {
  validateInternalShape("ParabolicGradient2D::setZero");
  if (empty()) {
    return;
  }
  dWdx_.setZero();
  dWdy_.setZero();
}

void ParabolicGradient2D::assertCompatible(
    const ParabolicGradient2D& other, const char* context) const {
  validateInternalShape(context);
  other.validateInternalShape(context);
  dWdx_.assertCompatible(other.dWdx_, context);
  dWdy_.assertCompatible(other.dWdy_, context);
}

ParabolicGradient2D ParabolicGradient2D::zerosLike(
    const Field2D& gradientVariables) {
  return ParabolicGradient2D(gradientVariables.numVars(),
                             gradientVariables.numNodesPerElement(),
                             gradientVariables.numElements());
}

ParabolicGradient2D ParabolicGradient2D::zerosLike(
    const ParabolicGradient2D& other) {
  other.validateInternalShape("ParabolicGradient2D::zerosLike");
  if (other.empty()) {
    return ParabolicGradient2D();
  }
  return ParabolicGradient2D::zerosLike(other.dWdx_);
}

}  // namespace dgsem
