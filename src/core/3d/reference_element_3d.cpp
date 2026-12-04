#include "dgsem/core/3d/reference_element_3d.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace dgsem {

OrthonormalLegendre3D::OrthonormalLegendre3D(int degree)
    : degree_(validatedDegree(degree)), lineReference_(degree_) {
  const int np1d = numNodes1D();
  numFaceNodes_ = checkedSquare(np1d);
  numNodes_ = checkedCube(np1d);

  nodes1D_ = lineReference_.nodes();
  weights1D_ = lineReference_.weights();
  rNodes_.setZero(numNodes_);
  sNodes_.setZero(numNodes_);
  tNodes_.setZero(numNodes_);
  weights_.setZero(numNodes_);
  faceWeights_.setZero(numFaceNodes_);
  faceNodeIndices_.setZero(kNumFaces, numFaceNodes_);

  buildTensorProductNodesWeights();
  buildFaceData();
}

int OrthonormalLegendre3D::validatedDegree(int degree) {
  if (degree < 1) {
    throw std::invalid_argument(
        "Polynomial degree must be >= 1 for three-dimensional DGSEM.");
  }
  const long long np1d = static_cast<long long>(degree) + 1;
  const long long maxInt = std::numeric_limits<int>::max();
  if (np1d > maxInt / np1d || np1d * np1d > maxInt / np1d) {
    throw std::overflow_error(
        "Three-dimensional DGSEM volume-node count exceeds int range.");
  }
  return degree;
}

int OrthonormalLegendre3D::checkedSquare(int value) {
  if (value > std::numeric_limits<int>::max() / value) {
    throw std::overflow_error("Three-dimensional DGSEM face-node count exceeds int range.");
  }
  return value * value;
}

int OrthonormalLegendre3D::checkedCube(int value) {
  const int square = checkedSquare(value);
  if (square > std::numeric_limits<int>::max() / value) {
    throw std::overflow_error("Three-dimensional DGSEM volume-node count exceeds int range.");
  }
  return square * value;
}

void OrthonormalLegendre3D::validateTensorIndex(int index,
                                                const char* name) const {
  if (index < 0 || index >= numNodes1D()) {
    throw std::out_of_range(std::string(name) +
                            " tensor index is out of range.");
  }
}

void OrthonormalLegendre3D::validateFace(int localFace) const {
  if (localFace < 0 || localFace >= kNumFaces) {
    throw std::out_of_range("Three-dimensional local face is out of range.");
  }
}

int OrthonormalLegendre3D::volumeNodeIndex(int i, int j, int k) const {
  validateTensorIndex(i, "i");
  validateTensorIndex(j, "j");
  validateTensorIndex(k, "k");
  return flattenIndexUnchecked(i, j, k, numNodes1D());
}

int OrthonormalLegendre3D::faceLocalNodeIndex(int u, int v) const {
  validateTensorIndex(u, "u");
  validateTensorIndex(v, "v");
  return flattenFaceIndexUnchecked(u, v, numNodes1D());
}

int OrthonormalLegendre3D::faceNodeIndex(int localFace, int u, int v) const {
  validateFace(localFace);
  return faceNodeIndices_(localFace, faceLocalNodeIndex(u, v));
}

double OrthonormalLegendre3D::faceLiftScale(int localFace) const {
  validateFace(localFace);
  const bool positiveFace = localFace == kRightFace || localFace == kTopFace ||
                            localFace == kFrontFace;
  const int endpoint = positiveFace ? numNodes1D() - 1 : 0;
  return 1.0 / weights1D_(endpoint);
}

void OrthonormalLegendre3D::buildTensorProductNodesWeights() {
  const int np1d = numNodes1D();
  for (int k = 0; k < np1d; ++k) {
    for (int j = 0; j < np1d; ++j) {
      for (int i = 0; i < np1d; ++i) {
        const int node = flattenIndexUnchecked(i, j, k, np1d);
        rNodes_(node) = nodes1D_(i);
        sNodes_(node) = nodes1D_(j);
        tNodes_(node) = nodes1D_(k);
        weights_(node) =
            weights1D_(i) * weights1D_(j) * weights1D_(k);
      }
    }
  }
}

void OrthonormalLegendre3D::buildFaceData() {
  const int np1d = numNodes1D();
  for (int v = 0; v < np1d; ++v) {
    for (int u = 0; u < np1d; ++u) {
      const int faceNode = flattenFaceIndexUnchecked(u, v, np1d);
      faceWeights_(faceNode) = weights1D_(u) * weights1D_(v);

      // On r-normal faces, (u, v) correspond to (s, t).
      faceNodeIndices_(kLeftFace, faceNode) =
          flattenIndexUnchecked(0, u, v, np1d);
      faceNodeIndices_(kRightFace, faceNode) =
          flattenIndexUnchecked(np1d - 1, u, v, np1d);

      // On s-normal faces, (u, v) correspond to (r, t).
      faceNodeIndices_(kBottomFace, faceNode) =
          flattenIndexUnchecked(u, 0, v, np1d);
      faceNodeIndices_(kTopFace, faceNode) =
          flattenIndexUnchecked(u, np1d - 1, v, np1d);

      // On t-normal faces, (u, v) correspond to (r, s).
      faceNodeIndices_(kBackFace, faceNode) =
          flattenIndexUnchecked(u, v, 0, np1d);
      faceNodeIndices_(kFrontFace, faceNode) =
          flattenIndexUnchecked(u, v, np1d - 1, np1d);
    }
  }
}

Eigen::VectorXd OrthonormalLegendre3D::evalBasis(double r, double s,
                                                 double t) const {
  const Eigen::VectorXd phiR = lineReference_.evalBasis(r);
  const Eigen::VectorXd phiS = lineReference_.evalBasis(s);
  const Eigen::VectorXd phiT = lineReference_.evalBasis(t);
  Eigen::VectorXd phi(numNodes_);

  const int np1d = numNodes1D();
  for (int c = 0; c < np1d; ++c) {
    for (int b = 0; b < np1d; ++b) {
      for (int a = 0; a < np1d; ++a) {
        phi(flattenIndexUnchecked(a, b, c, np1d)) =
            phiR(a) * phiS(b) * phiT(c);
      }
    }
  }
  return phi;
}

Eigen::VectorXd OrthonormalLegendre3D::evalBasisDerivativeR(
    double r, double s, double t) const {
  const Eigen::VectorXd dphiR = lineReference_.evalBasisDerivative(r);
  const Eigen::VectorXd phiS = lineReference_.evalBasis(s);
  const Eigen::VectorXd phiT = lineReference_.evalBasis(t);
  Eigen::VectorXd dphi(numNodes_);

  const int np1d = numNodes1D();
  for (int c = 0; c < np1d; ++c) {
    for (int b = 0; b < np1d; ++b) {
      for (int a = 0; a < np1d; ++a) {
        dphi(flattenIndexUnchecked(a, b, c, np1d)) =
            dphiR(a) * phiS(b) * phiT(c);
      }
    }
  }
  return dphi;
}

Eigen::VectorXd OrthonormalLegendre3D::evalBasisDerivativeS(
    double r, double s, double t) const {
  const Eigen::VectorXd phiR = lineReference_.evalBasis(r);
  const Eigen::VectorXd dphiS = lineReference_.evalBasisDerivative(s);
  const Eigen::VectorXd phiT = lineReference_.evalBasis(t);
  Eigen::VectorXd dphi(numNodes_);

  const int np1d = numNodes1D();
  for (int c = 0; c < np1d; ++c) {
    for (int b = 0; b < np1d; ++b) {
      for (int a = 0; a < np1d; ++a) {
        dphi(flattenIndexUnchecked(a, b, c, np1d)) =
            phiR(a) * dphiS(b) * phiT(c);
      }
    }
  }
  return dphi;
}

Eigen::VectorXd OrthonormalLegendre3D::evalBasisDerivativeT(
    double r, double s, double t) const {
  const Eigen::VectorXd phiR = lineReference_.evalBasis(r);
  const Eigen::VectorXd phiS = lineReference_.evalBasis(s);
  const Eigen::VectorXd dphiT = lineReference_.evalBasisDerivative(t);
  Eigen::VectorXd dphi(numNodes_);

  const int np1d = numNodes1D();
  for (int c = 0; c < np1d; ++c) {
    for (int b = 0; b < np1d; ++b) {
      for (int a = 0; a < np1d; ++a) {
        dphi(flattenIndexUnchecked(a, b, c, np1d)) =
            phiR(a) * phiS(b) * dphiT(c);
      }
    }
  }
  return dphi;
}

double OrthonormalLegendre3D::vandermondeConditionNumber() const {
  const double lineCondition = lineReference_.vandermondeConditionNumber();
  return lineCondition * lineCondition * lineCondition;
}

}  // namespace dgsem
