#include "dgsem/core/1d/field_1d.hpp"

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

Field1D::Field1D(int numVars, int numNodesPerElement, int numElements)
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

  for (auto& m : vars_) {
    m = Eigen::MatrixXd::Zero(numNodesPerElement_, numElements_);
  }
}

Eigen::MatrixXd& Field1D::var(int idx) {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

const Eigen::MatrixXd& Field1D::var(int idx) const {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

void Field1D::setZero() {
  for (auto& m : vars_) {
    m.setZero();
  }
}

void Field1D::assertCompatible(const Field1D& other, const char* context) const {
  if (numVars_ != other.numVars_ || numNodesPerElement_ != other.numNodesPerElement_ ||
      numElements_ != other.numElements_) {
    throw std::invalid_argument(std::string(context) +
                                ": incompatible field shapes [numVars, Np, K].");
  }
}

Field1D Field1D::zerosLike(const Field1D& other) {
  return Field1D(other.numVars_, other.numNodesPerElement_, other.numElements_);
}

Field1D operator+(const Field1D& lhs, const Field1D& rhs) {
  lhs.assertCompatible(rhs, "operator+");
  Field1D out = Field1D::zerosLike(lhs);
  for (int v = 0; v < lhs.numVars(); ++v) {
    out.var(v) = lhs.var(v) + rhs.var(v);
  }
  return out;
}

Field1D operator-(const Field1D& lhs, const Field1D& rhs) {
  lhs.assertCompatible(rhs, "operator-");
  Field1D out = Field1D::zerosLike(lhs);
  for (int v = 0; v < lhs.numVars(); ++v) {
    out.var(v) = lhs.var(v) - rhs.var(v);
  }
  return out;
}

Field1D operator*(double alpha, const Field1D& field) {
  Field1D out = Field1D::zerosLike(field);
  for (int v = 0; v < field.numVars(); ++v) {
    out.var(v) = alpha * field.var(v);
  }
  return out;
}

Field1D operator*(const Field1D& field, double alpha) { return alpha * field; }

Field1D& operator+=(Field1D& lhs, const Field1D& rhs) {
  lhs.assertCompatible(rhs, "operator+=");
  for (int v = 0; v < lhs.numVars(); ++v) {
    lhs.var(v) += rhs.var(v);
  }
  return lhs;
}

Field1D& operator-=(Field1D& lhs, const Field1D& rhs) {
  lhs.assertCompatible(rhs, "operator-=");
  for (int v = 0; v < lhs.numVars(); ++v) {
    lhs.var(v) -= rhs.var(v);
  }
  return lhs;
}

}  // namespace dgsem

