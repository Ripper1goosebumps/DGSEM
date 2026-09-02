#include "dgsem/core/2d/field_2d.hpp"

#include <stdexcept>
#include <string>

namespace dgsem {

namespace {

void checkVarIndex(int idx, int n) {
  if (idx < 0 || idx >= n) {
    throw std::out_of_range("Field variable index out of range.");
  }
}

}  // namespace

Field2D::Field2D(int numVars, int numNodesPerElement, int numElements)
    : numVars_(numVars),
      numNodesPerElement_(numNodesPerElement),
      numElements_(numElements),
      vars_(numVars) {
  if (numVars_ < 1) {
    throw std::invalid_argument("numVars must be >= 1.");
  }
  if (numNodesPerElement_ < 1 || numElements_ < 1) {
    throw std::invalid_argument("numNodesPerElement and numElements must be >= 1.");
  }

  for (auto& matrix : vars_) {
    matrix = Eigen::MatrixXd::Zero(numNodesPerElement_, numElements_);
  }
}

Eigen::MatrixXd& Field2D::var(int idx) {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

const Eigen::MatrixXd& Field2D::var(int idx) const {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

void Field2D::setZero() {
  for (auto& matrix : vars_) {
    matrix.setZero();
  }
}

void Field2D::assertCompatible(const Field2D& other, const char* context) const {
  if (numVars_ != other.numVars_ || numNodesPerElement_ != other.numNodesPerElement_ ||
      numElements_ != other.numElements_) {
    throw std::invalid_argument(std::string(context) +
                                ": incompatible field shapes [numVars, Np, K].");
  }
}

Field2D Field2D::zerosLike(const Field2D& other) {
  if (other.empty()) {
    return {};
  }
  return Field2D(other.numVars_, other.numNodesPerElement_, other.numElements_);
}

Field2D operator+(const Field2D& lhs, const Field2D& rhs) {
  lhs.assertCompatible(rhs, "operator+");
  Field2D out = Field2D::zerosLike(lhs);
  for (int var = 0; var < lhs.numVars(); ++var) {
    out.var(var) = lhs.var(var) + rhs.var(var);
  }
  return out;
}

Field2D operator-(const Field2D& lhs, const Field2D& rhs) {
  lhs.assertCompatible(rhs, "operator-");
  Field2D out = Field2D::zerosLike(lhs);
  for (int var = 0; var < lhs.numVars(); ++var) {
    out.var(var) = lhs.var(var) - rhs.var(var);
  }
  return out;
}

Field2D operator*(double alpha, const Field2D& field) {
  Field2D out = Field2D::zerosLike(field);
  for (int var = 0; var < field.numVars(); ++var) {
    out.var(var) = alpha * field.var(var);
  }
  return out;
}

Field2D operator*(const Field2D& field, double alpha) { return alpha * field; }

Field2D& operator+=(Field2D& lhs, const Field2D& rhs) {
  lhs.assertCompatible(rhs, "operator+=");
  for (int var = 0; var < lhs.numVars(); ++var) {
    lhs.var(var) += rhs.var(var);
  }
  return lhs;
}

Field2D& operator-=(Field2D& lhs, const Field2D& rhs) {
  lhs.assertCompatible(rhs, "operator-=");
  for (int var = 0; var < lhs.numVars(); ++var) {
    lhs.var(var) -= rhs.var(var);
  }
  return lhs;
}

}  // namespace dgsem
