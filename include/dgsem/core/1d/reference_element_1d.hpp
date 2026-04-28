#pragma once

#include <Eigen/Dense>

namespace dgsem {

class OrthonormalLegendre1D {
 public:
  explicit OrthonormalLegendre1D(int degree);

  int degree() const noexcept { return degree_; }
  int numNodes() const noexcept { return degree_ + 1; }

  const Eigen::VectorXd& nodes() const noexcept { return nodes_; }
  const Eigen::VectorXd& weights() const noexcept { return weights_; }
  const Eigen::MatrixXd& vandermonde() const noexcept { return V_; }
  const Eigen::MatrixXd& vandermondeDerivative() const noexcept { return Vr_; }
  const Eigen::MatrixXd& differentiationMatrix() const noexcept { return D_; }
  const Eigen::MatrixXd& liftMatrix() const noexcept { return LIFT_; }

  Eigen::VectorXd evalBasis(double x) const;
  Eigen::VectorXd evalBasisDerivative(double x) const;
  double vandermondeConditionNumber() const;

 private:
  static double normalizedScale(int n);
  static void legendreAndDerivative(int n, double x, double& pn, double& dpn);

  void buildGLLNodesWeights();
  void buildReferenceMatrices();

  int degree_ = 0;
  Eigen::VectorXd nodes_;
  Eigen::VectorXd weights_;
  Eigen::MatrixXd V_;
  Eigen::MatrixXd Vr_;
  Eigen::MatrixXd D_;
  Eigen::MatrixXd LIFT_;
};

}  // namespace dgsem
