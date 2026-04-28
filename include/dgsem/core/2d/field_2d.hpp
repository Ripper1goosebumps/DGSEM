#pragma once

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

class Field2D {
 public:
  Field2D() = default;
  Field2D(int numVars, int numNodesPerElement, int numElements);

  int numVars() const noexcept { return numVars_; }
  int numNodesPerElement() const noexcept { return numNodesPerElement_; }
  int numElements() const noexcept { return numElements_; }
  bool empty() const noexcept { return vars_.empty(); }

  Eigen::MatrixXd& var(int idx);
  const Eigen::MatrixXd& var(int idx) const;

  void setZero();
  void assertCompatible(const Field2D& other, const char* context) const;

  static Field2D zerosLike(const Field2D& other);

 private:
  int numVars_ = 0;
  int numNodesPerElement_ = 0;
  int numElements_ = 0;
  std::vector<Eigen::MatrixXd> vars_;
};

Field2D operator+(const Field2D& lhs, const Field2D& rhs);
Field2D operator-(const Field2D& lhs, const Field2D& rhs);
Field2D operator*(double alpha, const Field2D& field);
Field2D operator*(const Field2D& field, double alpha);

Field2D& operator+=(Field2D& lhs, const Field2D& rhs);
Field2D& operator-=(Field2D& lhs, const Field2D& rhs);

}  // namespace dgsem
