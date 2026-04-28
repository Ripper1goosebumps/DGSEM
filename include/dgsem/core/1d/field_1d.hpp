#pragma once

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

class Field1D {
 public:
  Field1D() = default;
  Field1D(int numVars, int numNodesPerElement, int numElements);

  int numVars() const noexcept { return numVars_; }
  int numNodesPerElement() const noexcept { return numNodesPerElement_; }
  int numElements() const noexcept { return numElements_; }
  bool empty() const noexcept { return vars_.empty(); }

  Eigen::MatrixXd& var(int idx);
  const Eigen::MatrixXd& var(int idx) const;

  void setZero();
  void assertCompatible(const Field1D& other, const char* context) const;

  static Field1D zerosLike(const Field1D& other);

 private:
  int numVars_ = 0;
  int numNodesPerElement_ = 0;
  int numElements_ = 0;
  std::vector<Eigen::MatrixXd> vars_;
};

Field1D operator+(const Field1D& lhs, const Field1D& rhs);
Field1D operator-(const Field1D& lhs, const Field1D& rhs);
Field1D operator*(double alpha, const Field1D& field);
Field1D operator*(const Field1D& field, double alpha);

Field1D& operator+=(Field1D& lhs, const Field1D& rhs);
Field1D& operator-=(Field1D& lhs, const Field1D& rhs);

}  // namespace dgsem

