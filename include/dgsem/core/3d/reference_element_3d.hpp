#pragma once

#include "dgsem/core/1d/reference_element_1d.hpp"

#include <Eigen/Dense>

namespace dgsem {

// Tensor-product Legendre-Gauss-Lobatto reference hexahedron [-1, 1]^3.
//
// Unlike OrthonormalLegendre2D, this class intentionally does not assemble
// dense Np-by-Np differentiation or lift matrices. Three-dimensional DGSEM
// kernels should apply the one-dimensional differentiation matrix along
// tensor-product node lines and lift face terms directly at the LGL endpoint
// planes. This follows the data flow used by Trixi's three-dimensional DGSEM
// implementation and avoids storing mostly-zero O((N + 1)^6) matrices.
class OrthonormalLegendre3D {
 public:
  enum FaceId {
    kLeftFace = 0,    // r = -1
    kRightFace = 1,   // r = +1
    kBottomFace = 2,  // s = -1
    kTopFace = 3,     // s = +1
    kBackFace = 4,    // t = -1
    kFrontFace = 5,   // t = +1
    kNumFaces = 6,
  };

  explicit OrthonormalLegendre3D(int degree);

  int degree() const noexcept { return degree_; }
  int numNodes1D() const noexcept { return degree_ + 1; }
  int numNodes() const noexcept { return numNodes_; }
  int numFaceNodes() const noexcept { return numFaceNodes_; }

  const OrthonormalLegendre1D& lineReference() const noexcept {
    return lineReference_;
  }
  const Eigen::VectorXd& nodes1D() const noexcept { return nodes1D_; }
  const Eigen::VectorXd& weights1D() const noexcept { return weights1D_; }
  const Eigen::MatrixXd& differentiationMatrix1D() const noexcept {
    return lineReference_.differentiationMatrix();
  }

  const Eigen::VectorXd& rNodes() const noexcept { return rNodes_; }
  const Eigen::VectorXd& sNodes() const noexcept { return sNodes_; }
  const Eigen::VectorXd& tNodes() const noexcept { return tNodes_; }
  const Eigen::VectorXd& weights() const noexcept { return weights_; }
  const Eigen::VectorXd& faceWeights() const noexcept { return faceWeights_; }
  const Eigen::MatrixXi& faceNodeIndices() const noexcept {
    return faceNodeIndices_;
  }

  // The first tensor coordinate is contiguous:
  // node(i, j, k) = i + n * (j + n * k).
  int volumeNodeIndex(int i, int j, int k) const;

  // Face-local nodes use u as the contiguous coordinate:
  // faceNode(u, v) = u + n * v.
  int faceLocalNodeIndex(int u, int v) const;
  int faceNodeIndex(int localFace, int u, int v) const;

  // For an LGL collocation basis, tangential quadrature weights cancel in
  // M^{-1} E. Thus, a face correction is lifted with the inverse endpoint
  // weight in the direction normal to the face.
  double faceLiftScale(int localFace) const;

  Eigen::VectorXd evalBasis(double r, double s, double t) const;
  Eigen::VectorXd evalBasisDerivativeR(double r, double s, double t) const;
  Eigen::VectorXd evalBasisDerivativeS(double r, double s, double t) const;
  Eigen::VectorXd evalBasisDerivativeT(double r, double s, double t) const;

  // cond(V_3D) = cond(V_1D)^3 for the tensor-product Vandermonde matrix.
  double vandermondeConditionNumber() const;

 private:
  static int validatedDegree(int degree);
  static int checkedSquare(int value);
  static int checkedCube(int value);
  static int flattenIndexUnchecked(int i, int j, int k, int numNodes1D) {
    return i + numNodes1D * (j + numNodes1D * k);
  }
  static int flattenFaceIndexUnchecked(int u, int v, int numNodes1D) {
    return u + numNodes1D * v;
  }

  void validateTensorIndex(int index, const char* name) const;
  void validateFace(int localFace) const;
  void buildTensorProductNodesWeights();
  void buildFaceData();

  int degree_ = 1;
  int numNodes_ = 0;
  int numFaceNodes_ = 0;
  OrthonormalLegendre1D lineReference_;
  Eigen::VectorXd nodes1D_;
  Eigen::VectorXd weights1D_;
  Eigen::VectorXd rNodes_;
  Eigen::VectorXd sNodes_;
  Eigen::VectorXd tNodes_;
  Eigen::VectorXd weights_;
  Eigen::VectorXd faceWeights_;
  Eigen::MatrixXi faceNodeIndices_;
};

}  // namespace dgsem
