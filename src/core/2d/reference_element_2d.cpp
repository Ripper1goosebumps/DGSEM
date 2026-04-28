#include "dgsem/core/2d/reference_element_2d.hpp"

#include <Eigen/Dense>

#include <limits>
#include <stdexcept>

namespace dgsem {

OrthonormalLegendre2D::OrthonormalLegendre2D(int degree)
    : degree_(degree), lineReference_(degree) {
  if (degree_ < 0) {
    throw std::invalid_argument("Polynomial degree must be >= 0 for DGSEM.");
  }

  const int np = numNodes();
  nodes1D_ = lineReference_.nodes();
  weights1D_ = lineReference_.weights();

  rNodes_.setZero(np);
  sNodes_.setZero(np);
  weights_.setZero(np);
  V_.setZero(np, np);
  Vr_.setZero(np, np);
  Vs_.setZero(np, np);
  Dr_.setZero(np, np);
  Ds_.setZero(np, np);
  LIFT_.setZero(np, kNumFaces * numFaceNodes());
  faceNodeIndices_.setZero(kNumFaces, numFaceNodes());

  buildTensorProductNodesWeights();
  buildReferenceMatrices();
  buildFaceData();
}

void OrthonormalLegendre2D::buildTensorProductNodesWeights() {
  const int np1d = numNodes1D();
  for (int j = 0; j < np1d; ++j) {
    for (int i = 0; i < np1d; ++i) {
      const int node = flattenIndex(i, j, np1d);
      rNodes_(node) = nodes1D_(i);
      sNodes_(node) = nodes1D_(j);
      weights_(node) = weights1D_(i) * weights1D_(j);
    }
  }
}

void OrthonormalLegendre2D::buildReferenceMatrices() {
  const int np1d = numNodes1D();
  const auto& V1D = lineReference_.vandermonde();
  const auto& Vr1D = lineReference_.vandermondeDerivative();

  for (int j = 0; j < np1d; ++j) {
    for (int i = 0; i < np1d; ++i) {
      const int node = flattenIndex(i, j, np1d);

      for (int b = 0; b < np1d; ++b) {
        for (int a = 0; a < np1d; ++a) {
          const int basis = flattenIndex(a, b, np1d);
          V_(node, basis) = V1D(i, a) * V1D(j, b);
          Vr_(node, basis) = Vr1D(i, a) * V1D(j, b);
          Vs_(node, basis) = V1D(i, a) * Vr1D(j, b);
        }
      }
    }
  }

  Dr_ = V_.transpose().colPivHouseholderQr().solve(Vr_.transpose()).transpose();
  Ds_ = V_.transpose().colPivHouseholderQr().solve(Vs_.transpose()).transpose();
}

void OrthonormalLegendre2D::buildFaceData() {
  const int np1d = numNodes1D();
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(numNodes(), kNumFaces * numFaceNodes());

  for (int j = 0; j < np1d; ++j) {
    const int leftNode = flattenIndex(0, j, np1d);
    const int rightNode = flattenIndex(np1d - 1, j, np1d);

    faceNodeIndices_(kLeftFace, j) = leftNode;
    faceNodeIndices_(kRightFace, j) = rightNode;

    E(leftNode, kLeftFace * np1d + j) = weights1D_(j);
    E(rightNode, kRightFace * np1d + j) = weights1D_(j);
  }

  for (int i = 0; i < np1d; ++i) {
    const int bottomNode = flattenIndex(i, 0, np1d);
    const int topNode = flattenIndex(i, np1d - 1, np1d);

    faceNodeIndices_(kBottomFace, i) = bottomNode;
    faceNodeIndices_(kTopFace, i) = topNode;

    E(bottomNode, kBottomFace * np1d + i) = weights1D_(i);
    E(topNode, kTopFace * np1d + i) = weights1D_(i);
  }

  LIFT_ = weights_.cwiseInverse().asDiagonal() * E;
}

Eigen::VectorXd OrthonormalLegendre2D::evalBasis(double r, double s) const {
  const int np1d = numNodes1D();
  Eigen::VectorXd phi = Eigen::VectorXd::Zero(numNodes());
  const Eigen::VectorXd phiR = lineReference_.evalBasis(r);
  const Eigen::VectorXd phiS = lineReference_.evalBasis(s);

  for (int b = 0; b < np1d; ++b) {
    for (int a = 0; a < np1d; ++a) {
      phi(flattenIndex(a, b, np1d)) = phiR(a) * phiS(b);
    }
  }

  return phi;
}

Eigen::VectorXd OrthonormalLegendre2D::evalBasisDerivativeR(double r, double s) const {
  const int np1d = numNodes1D();
  Eigen::VectorXd dphi = Eigen::VectorXd::Zero(numNodes());
  const Eigen::VectorXd dphiR = lineReference_.evalBasisDerivative(r);
  const Eigen::VectorXd phiS = lineReference_.evalBasis(s);

  for (int b = 0; b < np1d; ++b) {
    for (int a = 0; a < np1d; ++a) {
      dphi(flattenIndex(a, b, np1d)) = dphiR(a) * phiS(b);
    }
  }

  return dphi;
}

Eigen::VectorXd OrthonormalLegendre2D::evalBasisDerivativeS(double r, double s) const {
  const int np1d = numNodes1D();
  Eigen::VectorXd dphi = Eigen::VectorXd::Zero(numNodes());
  const Eigen::VectorXd phiR = lineReference_.evalBasis(r);
  const Eigen::VectorXd dphiS = lineReference_.evalBasisDerivative(s);

  for (int b = 0; b < np1d; ++b) {
    for (int a = 0; a < np1d; ++a) {
      dphi(flattenIndex(a, b, np1d)) = phiR(a) * dphiS(b);
    }
  }

  return dphi;
}

double OrthonormalLegendre2D::vandermondeConditionNumber() const {
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(V_);
  const auto& singularValues = svd.singularValues();
  if (singularValues.size() == 0 || singularValues(singularValues.size() - 1) == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return singularValues(0) / singularValues(singularValues.size() - 1);
}

}  // namespace dgsem
