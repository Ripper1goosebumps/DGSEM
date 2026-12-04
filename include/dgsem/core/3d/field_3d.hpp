#pragma once

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

class Field3D {
 public:
  Field3D() = default;
  Field3D(int numVars, int numNodesPerElement, int numElements);

  int numVars() const noexcept { return numVars_; }
  int numNodesPerElement() const noexcept { return numNodesPerElement_; }
  int numElements() const noexcept { return numElements_; }
  bool empty() const noexcept { return numElements_ == 0; }

  Eigen::MatrixXd& var(int idx);
  const Eigen::MatrixXd& var(int idx) const;

  void setZero();
  void assertCompatible(const Field3D& other, const char* context) const;

  static Field3D zerosLike(const Field3D& other);
  // Preserve variable/node shape on an MPI rank with no owned leaves.
  // The existing positive-element constructor keeps its original contract.
  static Field3D emptyWithShape(int numVars, int numNodesPerElement);

 private:
  int numVars_ = 0;
  int numNodesPerElement_ = 0;
  int numElements_ = 0;
  std::vector<Eigen::MatrixXd> vars_;
};

Field3D operator+(const Field3D& lhs, const Field3D& rhs);
Field3D operator-(const Field3D& lhs, const Field3D& rhs);
Field3D operator*(double alpha, const Field3D& field);
Field3D operator*(const Field3D& field, double alpha);

Field3D& operator+=(Field3D& lhs, const Field3D& rhs);
Field3D& operator-=(Field3D& lhs, const Field3D& rhs);

}  // namespace dgsem
