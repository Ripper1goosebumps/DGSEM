#include "dgsem/operators/3d/parabolic_gradient_3d.hpp"

#include <utility>

namespace dgsem {

ParabolicGradient3D::ParabolicGradient3D(int vars, int nodes, int elements)
    : dx_(vars, nodes, elements), dy_(vars, nodes, elements), dz_(vars, nodes, elements) {
  setZero();
}
ParabolicGradient3D::ParabolicGradient3D(Field3D dx, Field3D dy, Field3D dz)
    : dx_(std::move(dx)), dy_(std::move(dy)), dz_(std::move(dz)) {
  dx_.assertCompatible(dy_, "ParabolicGradient3D");
  dx_.assertCompatible(dz_, "ParabolicGradient3D");
}
void ParabolicGradient3D::setZero() {
  dx_.assertCompatible(dy_, "ParabolicGradient3D::setZero");
  dx_.assertCompatible(dz_, "ParabolicGradient3D::setZero");
  dx_.setZero();
  dy_.setZero();
  dz_.setZero();
}
void ParabolicGradient3D::assertCompatible(const ParabolicGradient3D& other,
                                          const char* context) const {
  dx_.assertCompatible(dy_, context);
  dx_.assertCompatible(dz_, context);
  other.dx_.assertCompatible(other.dy_, context);
  other.dx_.assertCompatible(other.dz_, context);
  dx_.assertCompatible(other.dx_, context);
}
ParabolicGradient3D ParabolicGradient3D::zerosLike(const Field3D& w) {
  return {Field3D::zerosLike(w), Field3D::zerosLike(w), Field3D::zerosLike(w)};
}
ParabolicGradient3D ParabolicGradient3D::zerosLike(const ParabolicGradient3D& other) {
  other.assertCompatible(other, "ParabolicGradient3D::zerosLike");
  return zerosLike(other.dx_);
}

}  // namespace dgsem
