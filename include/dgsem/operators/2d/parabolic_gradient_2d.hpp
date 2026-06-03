#pragma once

#include "dgsem/core/2d/field_2d.hpp"

namespace dgsem {

class ParabolicGradient2D final {
 public:
  ParabolicGradient2D() = default;
  ParabolicGradient2D(int numGradientVars, int numNodesPerElement,
                      int numElements);
  ParabolicGradient2D(Field2D dWdx, Field2D dWdy);

  int numGradientVars() const noexcept { return dWdx_.numVars(); }
  int numNodesPerElement() const noexcept {
    return dWdx_.numNodesPerElement();
  }
  int numElements() const noexcept { return dWdx_.numElements(); }
  bool empty() const noexcept { return dWdx_.empty() && dWdy_.empty(); }

  Field2D& dWdx() noexcept { return dWdx_; }
  const Field2D& dWdx() const noexcept { return dWdx_; }
  Field2D& dWdy() noexcept { return dWdy_; }
  const Field2D& dWdy() const noexcept { return dWdy_; }

  void setZero();
  void assertCompatible(const ParabolicGradient2D& other,
                        const char* context) const;

  static ParabolicGradient2D zerosLike(const Field2D& gradientVariables);
  static ParabolicGradient2D zerosLike(const ParabolicGradient2D& other);

 private:
  void validateInternalShape(const char* context) const;

  Field2D dWdx_;
  Field2D dWdy_;
};

}  // namespace dgsem
