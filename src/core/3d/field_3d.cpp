#include "dgsem/core/3d/field_3d.hpp"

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

Field3D::Field3D(int numVars, int numNodesPerElement, int numElements)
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

Eigen::MatrixXd& Field3D::var(int idx) {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

const Eigen::MatrixXd& Field3D::var(int idx) const {
  checkVarIndex(idx, numVars_);
  return vars_[idx];
}

void Field3D::setZero() {
  for (auto& matrix : vars_) {
    matrix.setZero();
  }
}

void Field3D::assertCompatible(const Field3D& other, const char* context) const {
  if (numVars_ != other.numVars_ || numNodesPerElement_ != other.numNodesPerElement_ ||
      numElements_ != other.numElements_) {
    throw std::invalid_argument(std::string(context) +
                                ": incompatible field shapes [numVars, Np, K].");
  }
}

Field3D Field3D::zerosLike(const Field3D& other) {
  if (other.numVars_ == 0) {
    return {};
  }
  if (other.numElements_ == 0) {
    return emptyWithShape(other.numVars_, other.numNodesPerElement_);
  }
  return Field3D(other.numVars_, other.numNodesPerElement_, other.numElements_);
}

Field3D Field3D::emptyWithShape(int numVars, int nodes) {
  if (numVars < 1 || nodes < 1)
    throw std::invalid_argument("An empty owner-local field requires positive variable/node counts.");
  Field3D result;
  result.numVars_ = numVars;
  result.numNodesPerElement_ = nodes;
  result.vars_.resize(numVars);
  for (auto& matrix : result.vars_) matrix.resize(nodes, 0);
  return result;
}

Field3D operator+(const Field3D& lhs, const Field3D& rhs) {
  lhs.assertCompatible(rhs, "operator+");
  Field3D out = Field3D::zerosLike(lhs);
  for (int var = 0; var < lhs.numVars(); ++var) {
    out.var(var) = lhs.var(var) + rhs.var(var);
  }
  return out;
}

Field3D operator-(const Field3D& lhs, const Field3D& rhs) {
  lhs.assertCompatible(rhs, "operator-");
  Field3D out = Field3D::zerosLike(lhs);
  for (int var = 0; var < lhs.numVars(); ++var) {
    out.var(var) = lhs.var(var) - rhs.var(var);
  }
  return out;
}

Field3D operator*(double alpha, const Field3D& field) {
  Field3D out = Field3D::zerosLike(field);
  for (int var = 0; var < field.numVars(); ++var) {
    out.var(var) = alpha * field.var(var);
  }
  return out;
}

Field3D operator*(const Field3D& field, double alpha) { return alpha * field; }

Field3D& operator+=(Field3D& lhs, const Field3D& rhs) {
  lhs.assertCompatible(rhs, "operator+=");
  for (int var = 0; var < lhs.numVars(); ++var) {
    lhs.var(var) += rhs.var(var);
  }
  return lhs;
}

Field3D& operator-=(Field3D& lhs, const Field3D& rhs) {
  lhs.assertCompatible(rhs, "operator-=");
  for (int var = 0; var < lhs.numVars(); ++var) {
    lhs.var(var) -= rhs.var(var);
  }
  return lhs;
}

}  // namespace dgsem
