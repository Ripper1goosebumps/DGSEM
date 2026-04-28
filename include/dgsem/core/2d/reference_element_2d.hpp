#pragma once

#include "dgsem/core/1d/reference_element_1d.hpp"

#include <Eigen/Dense>

namespace dgsem {

class OrthonormalLegendre2D {
 public:
  enum FaceId {
    kLeftFace = 0,
    kRightFace = 1,
    kBottomFace = 2,
    kTopFace = 3,
    kNumFaces = 4,
  };

  explicit OrthonormalLegendre2D(int degree);

  int degree() const noexcept { return degree_; }
  int numNodes1D() const noexcept { return degree_ + 1; }
  int numNodes() const noexcept { return numNodes1D() * numNodes1D(); }
  int numFaceNodes() const noexcept { return numNodes1D(); }

  const OrthonormalLegendre1D& lineReference() const noexcept { return lineReference_; }
  const Eigen::VectorXd& nodes1D() const noexcept { return nodes1D_; }
  const Eigen::VectorXd& weights1D() const noexcept { return weights1D_; }
  const Eigen::VectorXd& rNodes() const noexcept { return rNodes_; }
  const Eigen::VectorXd& sNodes() const noexcept { return sNodes_; }
  const Eigen::VectorXd& weights() const noexcept { return weights_; }
  const Eigen::MatrixXd& vandermonde() const noexcept { return V_; }
  const Eigen::MatrixXd& vandermondeDerivativeR() const noexcept { return Vr_; }
  const Eigen::MatrixXd& vandermondeDerivativeS() const noexcept { return Vs_; }
  const Eigen::MatrixXd& differentiationMatrixR() const noexcept { return Dr_; }
  const Eigen::MatrixXd& differentiationMatrixS() const noexcept { return Ds_; }
  const Eigen::MatrixXd& liftMatrix() const noexcept { return LIFT_; }
  const Eigen::MatrixXi& faceNodeIndices() const noexcept { return faceNodeIndices_; }

  Eigen::VectorXd evalBasis(double r, double s) const;
  Eigen::VectorXd evalBasisDerivativeR(double r, double s) const;
  Eigen::VectorXd evalBasisDerivativeS(double r, double s) const;
  double vandermondeConditionNumber() const;

 private:
  static int flattenIndex(int i, int j, int numNodes1D) {
    return j * numNodes1D + i;
  }

  void buildTensorProductNodesWeights();
  void buildReferenceMatrices();
  void buildFaceData();

  int degree_ = 0;
  OrthonormalLegendre1D lineReference_;
  Eigen::VectorXd nodes1D_;
  Eigen::VectorXd weights1D_;
  Eigen::VectorXd rNodes_;
  Eigen::VectorXd sNodes_;
  Eigen::VectorXd weights_;
  Eigen::MatrixXd V_;
  Eigen::MatrixXd Vr_;
  Eigen::MatrixXd Vs_;
  Eigen::MatrixXd Dr_;
  Eigen::MatrixXd Ds_;
  Eigen::MatrixXd LIFT_;
  Eigen::MatrixXi faceNodeIndices_;
};

}  // namespace dgsem
