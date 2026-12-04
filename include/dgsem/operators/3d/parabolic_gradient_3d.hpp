#pragma once

#include "dgsem/core/3d/field_3d.hpp"

namespace dgsem {

class ParabolicGradient3D final {
 public:
  ParabolicGradient3D() = default;
  ParabolicGradient3D(int numGradientVars, int numNodesPerElement, int numElements);
  ParabolicGradient3D(Field3D dx, Field3D dy, Field3D dz);
  int numGradientVars() const noexcept { return dx_.numVars(); }
  int numNodesPerElement() const noexcept { return dx_.numNodesPerElement(); }
  int numElements() const noexcept { return dx_.numElements(); }
  bool empty() const noexcept { return dx_.empty() && dy_.empty() && dz_.empty(); }
  Field3D& dWdx() noexcept { return dx_; }
  const Field3D& dWdx() const noexcept { return dx_; }
  Field3D& dWdy() noexcept { return dy_; }
  const Field3D& dWdy() const noexcept { return dy_; }
  Field3D& dWdz() noexcept { return dz_; }
  const Field3D& dWdz() const noexcept { return dz_; }
  void setZero();
  void assertCompatible(const ParabolicGradient3D& other, const char* context) const;
  static ParabolicGradient3D zerosLike(const Field3D& w);
  static ParabolicGradient3D zerosLike(const ParabolicGradient3D& other);

 private:
  Field3D dx_, dy_, dz_;
};

}  // namespace dgsem
